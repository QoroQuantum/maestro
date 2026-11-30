#include "Estimation.h"
#include "SimulatorConfig.h"
#include "Transforms/CausalConeTransform.h"
#include "Utils/Threads/RealizationWorkers.h"

#include <algorithm>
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
    size_t minimum_fallback_qubits = 0;
};

size_t Width(const CircuitPtr &circuit, const std::vector<std::string> &terms, const std::vector<size_t> &indices)
{
    size_t width = circuit->GetMaxQubitIndex() + 1;
    for (const auto t : indices)
        width = std::max(width, terms[t].size());
    return std::max(size_t{1}, width);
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
        if (source.initial_identities[i] || qubits.empty())
            continue;
        ++gates;
        if (qubits.size() > 1)
            spans.emplace_back(*std::min_element(qubits.begin(), qubits.end()), *std::max_element(qubits.begin(), qubits.end()));
    }
    if (config.simulation_type == Simulators::SimulationType::kStatevector)
        return n <= kDefaultConeQubits ? std::optional<double>(std::ldexp(static_cast<double>(gates + n_terms), static_cast<int>(n))) : std::nullopt;
    if (n < 2)
        return static_cast<double>(gates + n_terms);
    std::vector<size_t> crossings(n - 1, 0);
    for (const auto &[a, b] : spans)
        for (size_t cut = a; cut < b; ++cut)
            ++crossings[cut];
    const double limit = config.max_bond_dimension ? static_cast<double>(*config.max_bond_dimension) : std::numeric_limits<double>::infinity();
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
std::string ConeSignature(const Circuit &circuit, size_t qubits)
{
    std::string signature;
    const auto append = [&](const auto &value) { signature.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
    append(qubits);
    append(circuit.GetOperations().size());
    for (const auto &op : circuit.GetOperations())
    {
        const auto gate = std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(op);
        if (!gate)
            continue;
        append(gate->GetGateType());
        append(gate->GetNumQubits());
        const auto params = gate->GetParams();
        append(params.size());
        for (unsigned int q = 0; q < gate->GetNumQubits(); ++q)
            append(gate->GetQubit(q));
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

void RunCpuCones(const std::vector<CircuitJobs> &plans, const SimulatorConfig &config, const BatchEstimationOptions &options,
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
    const size_t workers =
        Utils::LimitRealizationWorkersByMemory(Utils::RealizationWorkerCount(tasks.size(), options.max_workers), stateBytes,
                                               std::min(options.memory_budget_mb, config.trajectory_max_memory_mb.value_or(options.memory_budget_mb)), 0, 2);

    GetMaestroObjectWithMute();
    std::vector<WorkerNetwork> networks(workers);
    for (auto &worker : networks)
    {
        worker.handle = CreateSimpleSimulator(static_cast<int>(widest));
        if (!worker.handle)
            throw std::runtime_error("Failed to create simulator handle");
        worker.network = ConfigureNetwork(worker.handle, cone_config);
        if (!worker.network)
            throw std::runtime_error("Failed to configure network");
    }
    Utils::RunRealizations(
        tasks.size(), workers, [](size_t index) { return index; },
        [&](size_t worker, size_t index, size_t) {
            const auto [circuit, job] = tasks[index];
            const auto sample = networks[worker].network->ExecuteOnHostExpectations(job->circuit, 0, job->paulis);
            if (sample.size() != job->terms.size())
                throw std::runtime_error("Backend returned an invalid expectation vector");
            for (size_t i = 0; i < sample.size(); ++i)
                values[circuit][job->terms[i]] = sample[i];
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
        auto cone = ReduceToCone(source, {terms[t]}, false);
        if (cone.mapping.size() > cone_limit)
        {
            plan.minimum_fallback_qubits = std::max(plan.minimum_fallback_qubits, cone.mapping.size());
            plan.fallback_terms.push_back(t);
            continue;
        }
        auto pauli = std::move(cone.paulis.front());
        std::transform(pauli.begin(), pauli.end(), pauli.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        const size_t qubits = cone.mapping.size();
        const auto [slot, first] = signatures.try_emplace(ConeSignature(*cone.circuit, qubits), plan.jobs.size());
        if (first)
            plan.jobs.push_back({std::move(cone.circuit), qubits, {}, {}});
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

BatchEstimationResult EstimateCircuitBatch(const std::vector<CircuitPtr> &circuits, const std::vector<std::vector<std::string>> &observables,
                                           const SimulatorConfig &config, const BatchEstimationOptions &options)
{
    config.Validate();
    if (circuits.size() != observables.size())
        throw std::invalid_argument("Batch estimation needs one observable list per circuit");
    if (options.execution_mode != "auto" && options.execution_mode != "whole" && options.execution_mode != "cones")
        throw std::invalid_argument("execution_mode must be auto, whole, or cones");
    if (options.max_workers > 1024 || !options.memory_budget_mb || options.memory_budget_mb > (std::numeric_limits<size_t>::max() >> 20))
        throw std::invalid_argument("Invalid batch worker count or memory budget");
    for (size_t c = 0; c < circuits.size(); ++c)
    {
        if (!circuits[c])
            throw std::invalid_argument("Circuit is null.");
        Simulators::ValidatePauliStrings(observables[c]);
    }
    const auto start = std::chrono::steady_clock::now();
    BatchEstimationResult result;
    std::vector<CircuitJobs> plans(circuits.size());
    for (size_t c = 0; c < observables.size(); ++c)
    {
        const auto &terms = observables[c];
        auto &values = result.values.emplace_back(terms.size(), 0.);
        for (size_t t = 0; t < terms.size(); ++t)
            if (terms[t].find_first_not_of("Ii") == std::string::npos)
                values[t] = 1.;
            else
                plans[c].fallback_terms.push_back(t);
    }
    const bool cpu =
        config.simulator_type == Simulators::SimulatorType::kQCSim &&
        (config.simulation_type == Simulators::SimulationType::kStatevector || config.simulation_type == Simulators::SimulationType::kMatrixProductState) &&
        !config.observable_error_tolerance && !HasEnsembleState(config) && !HasCandidateList(config) && config.native_options.empty();
    const bool cones = cpu && config.enable_causal_cone_reduction && options.execution_mode != "whole" &&
                       (!config.fixed_backend || config.simulation_type == Simulators::SimulationType::kStatevector || options.execution_mode == "cones");
    // A dense cone needs a state and workspace. Keep even one cone within the
    // batch budget, rather than allocating an oversized state at concurrency1.
    size_t memory_qubits = 0;
    for (size_t bytes = (options.memory_budget_mb << 20) / (2 * sizeof(std::complex<double>)); bytes > 1; bytes >>= 1)
        ++memory_qubits;
    const size_t cone_limit = std::min(config.max_cluster_qubits.value_or(kDefaultConeQubits), memory_qubits);
    Utils::RunRealizations(
        circuits.size(), options.max_workers, [](size_t i) { return i; },
        [&](size_t, size_t c, size_t) {
            if (cones)
                PlanCircuitJobs(plans[c], circuits[c], observables[c], cone_limit, config, options.execution_mode);
        });
    if (cones)
        RunCpuCones(plans, config, options, result.values);
    std::vector<size_t> whole;
    for (size_t c = 0; c < plans.size(); ++c)
    {
        for (const auto &job : plans[c].jobs)
        {
            result.batched_jobs += job.terms.size();
            result.max_cone_qubits = std::max(result.max_cone_qubits, job.qubits);
        }
        if (!plans[c].fallback_terms.empty())
            whole.push_back(c);
    }
    size_t workers = Utils::RealizationWorkerCount(whole.size(), options.max_workers);
    long double largest = 0;
    const auto budget_bytes = options.memory_budget_mb << 20;
    for (const auto c : whole)
    {
        const size_t width = Width(circuits[c], observables[c], plans[c].fallback_terms);
        const size_t dense_width = options.execution_mode == "whole" ? width : plans[c].minimum_fallback_qubits;
        if (dense_width && !HasCandidateList(config) && config.simulation_type == Simulators::SimulationType::kStatevector &&
            Utils::RealizationStateBytes(Utils::RealizationState::kStatevector, dense_width) > static_cast<long double>(budget_bytes))
            throw std::invalid_argument("Whole-circuit statevector exceeds memory_budget_mb; use a tensor-network fallback or a larger budget");
        const auto bytes = MaxRealizationBytes(config, width);
        if (!(bytes > 0))
        {
            workers = 1;
            continue;
        }
        largest = std::max(largest, bytes);
    }
    if (largest > 0)
        workers = Utils::LimitRealizationWorkersByMemory(workers, static_cast<size_t>(largest), options.memory_budget_mb, 0, 2);
    if (Simulators::IsDistributedGpuSimulator(config.simulator_type) || (config.simulator_type == Simulators::SimulatorType::kGpuSim && !options.max_workers))
        workers = 1;
    result.fallback_workers = whole.empty() ? 0 : workers;
    auto fallback_config = config;
    if (options.execution_mode == "whole")
        fallback_config.enable_causal_cone_reduction = false;
    Utils::RunRealizations(
        whole.size(), workers, [](size_t i) { return i; },
        [&](size_t, size_t index, size_t) {
            const size_t c = whole[index];
            auto &indices = plans[c].fallback_terms;
            std::vector<std::string> terms;
            for (const auto t : indices)
                terms.push_back(observables[c][t]);
            const auto estimate = EstimateCircuit(circuits[c], terms, fallback_config);
            for (size_t i = 0; i < indices.size(); ++i)
                result.values[c][indices[i]] = estimate.values[i];
        });
    result.fallback_circuits = whole.size();
    result.backend = result.batched_jobs ? "cpu_batched" : "per_circuit";
    result.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace MaestroExecution
