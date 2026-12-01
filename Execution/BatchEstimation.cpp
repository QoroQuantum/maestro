#include "Estimation.h"
#include "SimulatorConfig.h"
#include "TerminalExpectation.h"
#include "Transforms/CausalConeTransform.h"
#include "Utils/Threads/RealizationWorkers.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace MaestroExecution
{
namespace
{
using Circuit = Circuits::Circuit<double>;
using CircuitPtr = std::shared_ptr<Circuit>;
constexpr size_t kDefaultConeQubits = 20;

struct ConeJob
{
    CircuitPtr circuit;
    size_t qubits;
    std::vector<std::string> paulis;
    std::vector<size_t> terms;
};

struct CircuitJobs
{
    std::vector<ConeJob> jobs;
    std::vector<size_t> fallback_terms;
};

size_t Width(const CircuitPtr &circuit, const std::vector<std::string> &terms)
{
    size_t width = circuit->GetMaxQubitIndex() + 1;
    for (const auto &term : terms)
        width = std::max(width, term.size());
    return std::max(size_t{1}, width);
}

struct BatchMemoryBudget
{
    size_t mb;
    const char *limiting_options;
};

BatchMemoryBudget EffectiveBatchBudget(const SimulatorConfig &config, size_t batch_mb)
{
    if (config.trajectory_max_memory_mb || config.native_options.count("trajectory_max_memory_mb"))
    {
        const auto trajectory_mb = RealizationBudgetMB(config);
        if (trajectory_mb < batch_mb)
            return {trajectory_mb, "trajectory_max_memory_mb"};
        if (trajectory_mb == batch_mb)
            return {batch_mb, "memory_budget_mb and trajectory_max_memory_mb"};
    }
    return {batch_mb, "memory_budget_mb"};
}

// A wide source may reduce to small independent registers. Only preflight a
// fallback plan when its unreduced dense register would exceed the budget.
// Terminal channels may plan different registers for folded and sampled rows.
size_t FallbackWidth(const CircuitPtr &circuit, const std::vector<std::string> &terms, const SimulatorConfig &config, const BatchMemoryBudget &budget, size_t row)
{
    using Method = Simulators::SimulationType;
    const auto may_run = [&](Method method) {
        return HasCandidateList(config) ? std::any_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                                                      [&](const auto &candidate) { return candidate.second == method; })
                                        : config.simulation_type == method;
    };
    const size_t budget_bytes = budget.mb << 20;
    size_t width = Width(circuit, terms);
    if (!may_run(Method::kDensityMatrix) && !may_run(Method::kStatevector))
        return width;
    const auto dense = may_run(Method::kDensityMatrix) ? Utils::RealizationState::kDensityMatrix : Utils::RealizationState::kStatevector;
    if (Utils::RealizationStateBytes(dense, width) <= static_cast<long double>(budget_bytes))
        return width;
    if (const auto terminal = PrepareTerminalExpectation(circuit, terms, config))
    {
        width = PrepareEstimation(terminal->prefix, terminal->prefix_observables, config).qubits_after;
        if (!terminal->sampled_observables.empty())
            width = std::max(width, PrepareEstimation(terminal->full_circuit, terminal->sampled_observables, config).qubits_after);
    }
    else
        width = PrepareEstimation(circuit, terms, config).qubits_after;
    const auto required_bytes = Utils::RealizationStateBytes(dense, width);
    if (required_bytes > static_cast<long double>(budget_bytes))
    {
        const char *method = dense == Utils::RealizationState::kDensityMatrix ? "density matrix" : "statevector";
        std::string message = "At batch index " + std::to_string(row) + ": " + std::to_string(width) + "-qubit " + method + " exceeds " + budget.limiting_options +
                              " (effective budget " + std::to_string(budget.mb) + " MiB)";
        if (!std::isfinite(required_bytes))
            throw std::invalid_argument(message + ". The dense register exceeds the addressable size. Choose a tensor-network method");
        message += ". This register requires " + std::to_string(static_cast<size_t>(required_bytes / (1 << 20))) + " MiB";
        throw std::invalid_argument(message + ". Increase " + budget.limiting_options + " or choose a tensor-network method");
    }
    return width;
}

bool IsUnitaryGateCircuit(const Circuit &circuit)
{
    for (const auto &op : circuit.GetOperations())
    {
        if (!op)
            return false;
        const auto type = op->GetType();
        if (type != Circuits::OperationType::kNoOp && type != Circuits::OperationType::kDelay &&
            (type != Circuits::OperationType::kGate || !std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(op)))
            return false;
    }
    return true;
}

// Relative work heuristic for choosing the whole CPU method or dense cones
// (2^qubits per gate). This is not a bond-dimension or accuracy bound.
std::optional<double> FullRunCost(const ConeSource &source, size_t n_terms, const SimulatorConfig &config)
{
    const size_t n = source.width;
    std::vector<std::pair<size_t, size_t>> spans;
    size_t gates = 0;
    for (size_t i = 0; i < source.qubits.size(); ++i)
    {
        const auto &qubits = source.qubits[i];
        if (source.initial_identities[i] || source.circuit->GetOperations()[i]->GetType() != Circuits::OperationType::kGate || qubits.empty())
            continue;
        ++gates;
        if (qubits.size() > 1)
        {
            const auto [low, high] = std::minmax_element(qubits.begin(), qubits.end());
            if (*low != *high)
                spans.emplace_back(*low, *high);
        }
    }
    if (config.simulation_type == Simulators::SimulationType::kStatevector)
        return n <= kDefaultConeQubits ? std::optional<double>(std::ldexp(static_cast<double>(gates + n_terms), static_cast<int>(n))) : std::nullopt;
    if (n < 2)
        return static_cast<double>(gates + n_terms);
    std::vector<size_t> crossings(n - 1, 0);
    for (const auto &[a, b] : spans)
        for (size_t cut = a; cut < b; ++cut)
            ++crossings[cut];
    const auto cap = ConfiguredBondCap(config);
    const double limit = cap ? static_cast<double>(cap) : std::numeric_limits<double>::infinity();
    std::vector<double> bond(n - 1);
    double widest = 1;
    for (size_t cut = 0; cut + 1 < n; ++cut)
    {
        const size_t exponent = std::min({crossings[cut], cut + 1, n - cut - 1, size_t{60}});
        bond[cut] = std::min(std::ldexp(1.0, static_cast<int>(exponent)), limit);
        widest = std::max(widest, bond[cut]);
    }
    double cost = 0;
    for (const auto &[a, b] : spans)
    {
        const double chi = *std::max_element(bond.begin() + static_cast<std::ptrdiff_t>(a), bond.begin() + static_cast<std::ptrdiff_t>(b));
        cost += static_cast<double>(b - a) * 8 * chi * chi * chi;
    }
    // Readout: each term contracts a few sites against cached environments.
    return cost + static_cast<double>(n_terms) * 4 * widest * widest * widest;
}

// Equal signatures are the same gate sequence on the same register, so their observables share one run.
std::string ConeSignature(const ConeSource &source, const PauliCone &cone)
{
    std::string signature;
    const auto append = [&](const auto &value) { signature.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
    append(cone.mapping.size());
    append(cone.operations.size());
    for (const auto i : cone.operations)
    {
        const auto gate = std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(source.circuit->GetOperations()[i]);
        if (!gate)
            continue;
        append(gate->GetGateType());
        append(gate->GetNumQubits());
        const auto params = gate->GetParams();
        append(params.size());
        for (unsigned int q = 0; q < gate->GetNumQubits(); ++q)
            append(cone.mapping.at(gate->GetQubit(q)));
        for (const double p : params)
            append(p);
        if (gate->GetGateType() == Circuits::QuantumGateType::kNone)
        {
            const auto matrix = gate->GetMatrix();
            append(matrix.rows());
            append(matrix.cols());
            signature.append(reinterpret_cast<const char *>(matrix.data()), matrix.size() * sizeof(std::complex<double>));
        }
    }
    return signature;
}

struct WorkerNetwork
{
    unsigned long handle = 0;
    std::shared_ptr<Network::INetwork<double>> network;

    WorkerNetwork() = default;
    WorkerNetwork(const WorkerNetwork &) = delete;
    WorkerNetwork &operator=(const WorkerNetwork &) = delete;

    ~WorkerNetwork()
    {
        network.reset();
        if (handle)
            DestroySimpleSimulator(handle);
    }
};

void RunCpuCones(const std::vector<CircuitJobs> &plans, const SimulatorConfig &config, size_t max_workers, size_t budget_mb,
                 std::vector<std::vector<double>> &values)
{
    std::vector<std::pair<size_t, const ConeJob *>> tasks;
    size_t widest = 1;
    for (size_t c = 0; c < plans.size(); ++c)
    {
        for (const auto &job : plans[c].jobs)
        {
            tasks.emplace_back(c, &job);
            widest = std::max(widest, job.qubits);
        }
    }
    if (tasks.empty())
        return;

    auto cone_config = config;
    cone_config.simulation_type = Simulators::SimulationType::kStatevector;
    cone_config.fixed_backend = true;
    cone_config.enable_causal_cone_reduction = false;

    // Planning bounds every cone by the memory budget, so its state size fits size_t.
    const auto stateBytes = static_cast<size_t>(Utils::RealizationStateBytes(Utils::RealizationState::kStatevector, widest));
    const size_t workers = Utils::LimitRealizationWorkersByMemory(Utils::RealizationWorkerCount(tasks.size(), max_workers), stateBytes, budget_mb, 0, 2);

    GetMaestroObjectWithMute();
    // The jobs and their output slots are already independent. Dispatch each
    // worker once, then have it claim cones directly as its simulator is free.
    std::atomic<size_t> next{0};
    Utils::RunRealizations(
        workers, workers, [](size_t index) { return index; },
        [&](size_t, size_t, size_t) {
            size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= tasks.size())
                return;
            try
            {
                WorkerNetwork worker;
                worker.handle = CreateSimpleSimulator(static_cast<int>(widest));
                if (!worker.handle)
                    throw std::runtime_error("Failed to create simulator handle");
                worker.network = ConfigureNetwork(worker.handle, cone_config);
                if (!worker.network)
                    throw std::runtime_error("Failed to configure network");
                do
                {
                    const auto [circuit, job] = tasks[index];
                    const auto sample = worker.network->ExecuteOnHostExpectations(job->circuit, 0, job->paulis);
                    if (sample.size() != job->terms.size())
                        throw std::runtime_error("Backend returned an invalid expectation vector");
                    for (size_t i = 0; i < sample.size(); ++i)
                        values[circuit][job->terms[i]] = sample[i];
                    index = next.fetch_add(1, std::memory_order_relaxed);
                } while (index < tasks.size());
            }
            catch (...)
            {
                next.store(tasks.size(), std::memory_order_relaxed);
                throw;
            }
        });
}

void PlanCircuitJobs(CircuitJobs &plan, const CircuitPtr &circuit, const std::vector<std::string> &terms, size_t cone_limit, const SimulatorConfig &config,
                     const std::string &mode)
{
    if (plan.fallback_terms.empty())
        return;
    const auto prepared = circuit->RemoveEndMeasurements();
    if (!IsUnitaryGateCircuit(*prepared))
        return;
    auto unresolved = std::exchange(plan.fallback_terms, {});
    const auto source = PrepareConeSource(prepared, 0);
    double cone_cost = 0;
    std::unordered_map<std::string, size_t> signatures;
    for (const auto t : unresolved)
    {
        auto cone = TraceCone(source, {terms[t]}, false);
        if (cone.mapping.size() > cone_limit)
        {
            plan.fallback_terms.push_back(t);
            continue;
        }
        auto pauli = std::move(cone.paulis.front());
        std::transform(pauli.begin(), pauli.end(), pauli.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        const size_t qubits = cone.mapping.size();
        const auto [slot, first] = signatures.try_emplace(ConeSignature(source, cone), plan.jobs.size());
        if (first)
            plan.jobs.push_back({MaterializeCone(source, cone), qubits, {}, {}});
        auto &job = plan.jobs[slot->second];
        job.paulis.push_back(std::move(pauli));
        job.terms.push_back(t);
        // Execution evolves identical remapped cones once per circuit. Account
        // for that reuse in path selection, plus a readout for every term.
        cone_cost += std::ldexp(static_cast<double>((first ? cone.operations.size() : 0) + 1), static_cast<int>(job.qubits));
    }
    if (mode == "auto" && !plan.jobs.empty())
        if (const auto full = FullRunCost(source, unresolved.size(), config); full && (!plan.fallback_terms.empty() || *full < cone_cost))
        {
            plan.fallback_terms = std::move(unresolved);
            plan.jobs.clear();
        }
}
} // namespace

void BatchEstimationOptions::Validate() const
{
    if (execution_mode != "auto" && execution_mode != "whole" && execution_mode != "cones")
        throw std::invalid_argument("execution_mode must be auto, whole, or cones");
    if (max_workers > 1024 || !memory_budget_mb || memory_budget_mb > (std::numeric_limits<size_t>::max() >> 20))
        throw std::invalid_argument("Invalid batch worker count or memory budget");
}

BatchEstimationResult EstimateCircuitBatch(const std::vector<CircuitPtr> &circuits, const std::vector<std::vector<std::string>> &observables,
                                           const SimulatorConfig &config, const BatchEstimationOptions &options)
{
    config.Validate();
    options.Validate();
    if (circuits.size() != observables.size())
        throw std::invalid_argument("Batch estimation needs one observable list per circuit");
    for (size_t c = 0; c < circuits.size(); ++c)
    {
        try
        {
            if (!circuits[c])
                throw std::invalid_argument("Circuit is null.");
            Simulators::ValidatePauliStrings(observables[c]);
        }
        catch (const std::invalid_argument &error)
        {
            throw std::invalid_argument("At batch index " + std::to_string(c) + ": " + error.what());
        }
    }
    const auto start = std::chrono::steady_clock::now();
    BatchEstimationResult result;
    std::vector<CircuitJobs> plans(circuits.size());
    for (size_t c = 0; c < observables.size(); ++c)
    {
        const auto &terms = observables[c];
        auto &values = result.values.emplace_back(terms.size(), 0.);
        for (size_t t = 0; t < terms.size(); ++t)
            if (!Simulators::IsDistributedGpuSimulator(config.simulator_type) && terms[t].find_first_not_of("Ii") == std::string::npos)
                values[t] = 1.;
            else
                plans[c].fallback_terms.push_back(t);
    }
    const bool cpu =
        config.simulator_type == Simulators::SimulatorType::kQCSim &&
        (config.simulation_type == Simulators::SimulationType::kStatevector || config.simulation_type == Simulators::SimulationType::kMatrixProductState) &&
        !config.observable_error_tolerance && !HasCandidateList(config) && !config.native_options.count("gpu_device");
    const bool cones =
        cpu && (options.execution_mode == "cones" || (options.execution_mode == "auto" && config.enable_causal_cone_reduction &&
                                                      (!config.fixed_backend || config.simulation_type == Simulators::SimulationType::kStatevector)));
    const auto configured_workers = EffectiveMaxSimulators(config);
    const size_t max_workers =
        configured_workers && options.max_workers ? std::min(*configured_workers, options.max_workers) : configured_workers.value_or(options.max_workers);
    const auto budget = EffectiveBatchBudget(config, options.memory_budget_mb);
    const auto budget_mb = budget.mb;
    // Reserve room for both the dense cone state and its workspace.
    size_t memory_qubits = 0;
    for (size_t bytes = (budget_mb << 20) / (2 * sizeof(std::complex<double>)); bytes > 1; bytes >>= 1)
        ++memory_qubits;
    const size_t cone_limit = std::min(config.max_cluster_qubits.value_or(kDefaultConeQubits), memory_qubits);
    if (cones)
    {
        Utils::RunRealizations(
            circuits.size(), max_workers, [](size_t i) { return i; },
            [&](size_t, size_t c, size_t) { PlanCircuitJobs(plans[c], circuits[c], observables[c], cone_limit, config, options.execution_mode); });
        RunCpuCones(plans, config, max_workers, budget_mb, result.values);
    }
    std::vector<size_t> whole;
    std::vector<std::vector<std::string>> fallback_terms(circuits.size());
    for (size_t c = 0; c < plans.size(); ++c)
    {
        for (const auto &job : plans[c].jobs)
        {
            ++result.batched_jobs;
            result.batched_terms += job.terms.size();
            result.max_cone_qubits = std::max(result.max_cone_qubits, job.qubits);
        }
        if (!plans[c].fallback_terms.empty())
        {
            whole.push_back(c);
            for (const auto t : plans[c].fallback_terms)
                fallback_terms[c].push_back(observables[c][t]);
        }
    }
    auto fallback_config = config;
    if (options.execution_mode == "whole")
        fallback_config.enable_causal_cone_reduction = false;
    size_t workers = Utils::RealizationWorkerCount(whole.size(), max_workers);
    const size_t retained_copies = NetworkRealizationCopies(config, false);
    long double largest = 0;
    for (const auto c : whole)
    {
        const auto width = FallbackWidth(circuits[c], fallback_terms[c], fallback_config, budget, c);
        const auto bytes = MaxRealizationBytes(config, width, retained_copies);
        if (!(bytes > 0))
        {
            workers = 1;
            continue;
        }
        largest = std::max(largest, bytes);
    }
    if (largest > 0)
        workers = Utils::LimitRealizationWorkersByMemory(workers, static_cast<size_t>(largest), budget_mb);
    if (Simulators::IsDistributedGpuSimulator(config.simulator_type) || (!RunsRealizationWorkerBackends(config) && !options.max_workers))
        workers = 1;
    result.fallback_workers = whole.empty() ? 0 : workers;
    Utils::RunRealizations(
        whole.size(), workers, [](size_t i) { return i; },
        [&](size_t, size_t index, size_t) {
            const size_t c = whole[index];
            const auto &indices = plans[c].fallback_terms;
            const auto estimate = EstimateCircuit(circuits[c], fallback_terms[c], fallback_config);
            for (size_t i = 0; i < indices.size(); ++i)
                result.values[c][indices[i]] = estimate.values[i];
        });
    result.fallback_circuits = whole.size();
    result.backend = result.batched_jobs ? "cpu_batched" : "per_circuit";
    result.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace MaestroExecution
