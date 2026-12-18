#include "Estimation.h"
#include "SimulatorConfig.h"
#include "TerminalExpectation.h"
#include "Transforms/CausalConeTransform.h"
#include "Transforms/ObservableClustering.h"
#include "Utils/Threads/RealizationWorkers.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <mutex>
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
size_t FallbackWidth(const CircuitPtr &circuit, const std::vector<std::string> &terms, const SimulatorConfig &config, const BatchMemoryBudget &budget,
                     size_t row)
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
        std::string message = "At batch index " + std::to_string(row) + ": " + std::to_string(width) + "-qubit " + method + " exceeds " +
                              budget.limiting_options + " (effective budget " + std::to_string(budget.mb) + " MiB)";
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

    void Run(const ConeJob &job, std::vector<double> &values, const SimulatorConfig &config, size_t width)
    {
        if (!network)
        {
            handle = CreateSimpleSimulator(static_cast<int>(width));
            if (!handle)
                throw std::runtime_error("Failed to create simulator handle");
            network = ConfigureNetwork(handle, config);
            if (!network)
                throw std::runtime_error("Failed to configure network");
        }
        const auto sample = network->ExecuteOnHostExpectations(job.circuit, 0, job.paulis);
        if (sample.size() != job.terms.size())
            throw std::runtime_error("Backend returned an invalid expectation vector");
        for (size_t i = 0; i < sample.size(); ++i)
            values[job.terms[i]] = sample[i];
    }
};

// The backwards trace depends on gate types, wires and the initial identity
// mask. Equal parameter vectors must also stay equal for two remapped
// circuits to share a simulator run. Assign parameter classes in source order
// so the same structure can be rebound to different values on another row.
std::string ReusableStructure(const ConeSource &source, const std::vector<std::string> &terms)
{
    std::string key;
    const auto append = [&](const auto &value) { key.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
    append(source.width);
    std::unordered_map<std::string, size_t> classes;
    const auto &operations = source.circuit->GetOperations();
    append(operations.size());
    for (size_t i = 0; i < operations.size(); ++i)
    {
        append(operations[i]->GetType());
        append(static_cast<bool>(source.initial_identities[i]));
        if (operations[i]->GetType() != Circuits::OperationType::kGate)
            continue; // Delays and no-ops are discarded by the trace.
        const auto gate = std::static_pointer_cast<Circuits::IQuantumGate<double>>(operations[i]);
        if (gate->GetGateType() == Circuits::QuantumGateType::kNone)
            return {};
        append(gate->GetGateType());
        append(gate->GetNumQubits());
        for (unsigned int q = 0; q < gate->GetNumQubits(); ++q)
            append(gate->GetQubit(q));
        const auto params = gate->GetParams();
        size_t parameter_class = 0;
        if (!params.empty())
        {
            std::string bits(reinterpret_cast<const char *>(params.data()), params.size() * sizeof(double));
            parameter_class = classes.try_emplace(std::move(bits), classes.size() + 1).first->second;
        }
        append(parameter_class);
    }
    for (const auto &term : terms)
    {
        append(term.size());
        key.append(term);
    }
    return key;
}

struct TracedJobs
{
    CircuitJobs row;
    std::vector<PauliCone> shapes;
    std::unordered_map<std::string, size_t> signatures;
    double work = 0;

    void Add(const ConeSource &source, PauliCone cone, const std::vector<size_t> &indices, size_t limit)
    {
        const auto width = cone.mapping.size();
        if (width > limit)
        {
            row.fallback_terms.insert(row.fallback_terms.end(), indices.begin(), indices.end());
            return;
        }
        const auto [slot, first] = signatures.try_emplace(ConeSignature(source, cone), row.jobs.size());
        if (first)
            row.jobs.push_back({nullptr, width, {}, {}});
        auto &job = row.jobs[slot->second];
        for (auto &pauli : cone.paulis)
        {
            std::transform(pauli.begin(), pauli.end(), pauli.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
            job.paulis.push_back(std::move(pauli));
        }
        job.terms.insert(job.terms.end(), indices.begin(), indices.end());
        work += std::ldexp(static_cast<double>((first ? cone.operations.size() : 0) + indices.size()), static_cast<int>(width));
        if (first)
            shapes.push_back(std::move(cone));
    }
};

void PlanCircuitJobs(CircuitJobs &plan, const ConeSource &source, const std::vector<std::string> &terms, size_t cone_limit, const SimulatorConfig &config,
                     const std::string &mode, std::vector<PauliCone> &shapes)
{
    const auto &unresolved = plan.fallback_terms;
    TracedJobs selected;
    const bool automatic = mode == "auto";
    const auto full = automatic ? FullRunCost(source, unresolved.size(), config) : std::nullopt;
    const bool pack = automatic && config.enable_observable_clustering && config.simulation_type == Simulators::SimulationType::kStatevector;
    std::vector<std::vector<size_t>> supports;
    for (const auto t : unresolved)
    {
        auto cone = TraceCone(source, {terms[t]}, false);
        if (pack)
        {
            auto &support = supports.emplace_back();
            support.reserve(cone.mapping.size());
            for (const auto &entry : cone.mapping)
                support.push_back(entry.first);
        }
        selected.Add(source, std::move(cone), {t}, cone_limit);
        // Cone work only grows, so the whole run has already won.
        if (full && (!selected.row.fallback_terms.empty() || *full < selected.work))
            return;
    }
    if (automatic && !selected.row.jobs.empty())
    {
        if (pack && selected.row.jobs.size() > 1 && selected.row.fallback_terms.empty())
        {
            // Pack overlapping supports up to the widest register we already
            // need. Compare the actual remapped circuits with independent
            // cones, including the savings from translated duplicates.
            size_t widest = 0;
            for (const auto &job : selected.row.jobs)
                widest = std::max(widest, job.qubits);
            const auto groups = PackObservableSupports(supports, widest, config.min_cluster_qubits.value_or(0));
            if (groups.size() < unresolved.size())
            {
                TracedJobs clustered;
                for (const auto &group : groups)
                {
                    std::vector<std::string> paulis;
                    std::vector<size_t> indices;
                    for (auto position : group)
                    {
                        paulis.push_back(terms[unresolved[position]]);
                        indices.push_back(unresolved[position]);
                    }
                    clustered.Add(source, TraceCone(source, paulis, false), indices, cone_limit);
                }
                if (clustered.row.fallback_terms.empty() && clustered.work <= selected.work)
                    selected = std::move(clustered);
            }
        }
    }
    plan = std::move(selected.row);
    shapes = std::move(selected.shapes);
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
                                           const SimulatorConfig &config, const BatchEstimationOptions &options,
                                           const std::vector<std::optional<uint64_t>> &seeds)
{
    config.Validate();
    options.Validate();
    if (circuits.size() != observables.size())
        throw std::invalid_argument("Batch estimation needs one observable list per circuit");
    if (!seeds.empty() && seeds.size() != circuits.size())
        throw std::invalid_argument("Batch estimation needs one seed per circuit");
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
    const bool resolve_identity = !Simulators::IsDistributedGpuSimulator(config.simulator_type);
    std::vector<CircuitJobs> plans(circuits.size());
    for (size_t c = 0; c < observables.size(); ++c)
    {
        const auto &terms = observables[c];
        auto &values = result.values.emplace_back(terms.size(), 0.);
        for (size_t t = 0; t < terms.size(); ++t)
            if (resolve_identity && terms[t].find_first_not_of("Ii") == std::string::npos)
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
        // A sweep may interleave several layouts and observable lists. Each
        // distinct key has an independent plan; only equal keys wait for it.
        struct SharedPlan
        {
            std::once_flag ready;
            CircuitJobs plan;
            std::vector<PauliCone> shapes;
        };

        std::mutex cache_mutex;
        std::unordered_map<std::string, SharedPlan> cache;
        Utils::RunBatchRows(circuits.size(), max_workers, [&](size_t, size_t row) {
            if (plans[row].fallback_terms.empty())
                return;
            // Observable support is a lower bound on cone width. Under
            // automatic MPS planning, one oversized term routes the entire
            // row to ordinary estimation.
            if (options.execution_mode == "auto" && config.simulation_type == Simulators::SimulationType::kMatrixProductState)
            {
                for (const auto term : plans[row].fallback_terms)
                {
                    size_t support = 0;
                    for (const char pauli : observables[row][term])
                        if (pauli != 'I' && pauli != 'i' && ++support > cone_limit)
                            return;
                }
            }
            const auto prepared = circuits[row]->RemoveEndMeasurements();
            if (!IsUnitaryGateCircuit(*prepared))
                return;
            const auto source = PrepareConeSource(prepared, 0);
            auto key = plans.size() > 1 ? ReusableStructure(source, observables[row]) : std::string{};
            std::vector<PauliCone> local_shapes;
            const auto *shapes = &local_shapes;
            if (!key.empty())
            {
                SharedPlan *shared;
                {
                    const std::lock_guard lock(cache_mutex);
                    shared = &cache.try_emplace(std::move(key)).first->second;
                }
                std::call_once(shared->ready, [&] {
                    shared->plan.fallback_terms = plans[row].fallback_terms;
                    PlanCircuitJobs(shared->plan, source, observables[row], cone_limit, config, options.execution_mode, shared->shapes);
                });
                plans[row] = shared->plan;
                shapes = &shared->shapes;
            }
            else
                PlanCircuitJobs(plans[row], source, observables[row], cone_limit, config, options.execution_mode, local_shapes);
            for (size_t j = 0; j < shapes->size(); ++j)
                plans[row].jobs[j].circuit = MaterializeCone(source, (*shapes)[j]);
        });
    }

    struct FallbackJob
    {
        size_t row;
        std::vector<std::string> terms;
        size_t width = 0;
    };

    std::vector<FallbackJob> fallbacks;
    std::vector<std::pair<size_t, ConeJob *>> cone_jobs;
    for (size_t c = 0; c < plans.size(); ++c)
    {
        for (auto &job : plans[c].jobs)
        {
            cone_jobs.emplace_back(c, &job);
            result.batched_terms += job.terms.size();
            result.max_cone_qubits = std::max(result.max_cone_qubits, job.qubits);
        }
        if (!plans[c].fallback_terms.empty())
        {
            auto &terms = fallbacks.emplace_back(FallbackJob{c, {}}).terms;
            terms.reserve(plans[c].fallback_terms.size());
            for (const auto t : plans[c].fallback_terms)
                terms.push_back(observables[c][t]);
        }
    }
    auto fallback_config = config;
    if (options.execution_mode == "whole")
        fallback_config.enable_causal_cone_reduction = false;
    auto workers = Utils::RealizationWorkerCount(fallbacks.size(), max_workers);
    const size_t retained_copies = NetworkRealizationCopies(config, false);
    long double largest = 0;
    for (auto &job : fallbacks)
    {
        const auto c = job.row;
        job.width = FallbackWidth(circuits[c], job.terms, fallback_config, budget, c);
        const auto bytes = MaxRealizationBytes(config, job.width, retained_copies);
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
    if (fallbacks.size() > 1 && workers > 1 && cpu && config.simulation_type == Simulators::SimulationType::kStatevector)
    {
        // Start wide registers early to reduce the tail of a heterogeneous batch.
        // Results and seeds still use the original row indices.
        std::stable_sort(fallbacks.begin(), fallbacks.end(), [&](const FallbackJob &a, const FallbackJob &b) {
            if (a.width != b.width)
                return a.width > b.width;
            return circuits[a.row]->GetOperations().size() > circuits[b.row]->GetOperations().size();
        });
    }
    std::optional<SimulatorConfig> cone_config;
    const auto widest_cone = std::max(size_t{1}, result.max_cone_qubits);
    size_t cone_workers = 0;
    if (!cone_jobs.empty())
    {
        // Planning already ensured that the widest cone fits in the budget.
        const auto cone_bytes = static_cast<size_t>(Utils::RealizationStateBytes(Utils::RealizationState::kStatevector, widest_cone));
        cone_workers = Utils::LimitRealizationWorkersByMemory(Utils::RealizationWorkerCount(cone_jobs.size(), max_workers), cone_bytes, budget_mb, 0, 2);
        cone_config.emplace(config);
        cone_config->simulation_type = Simulators::SimulationType::kStatevector;
        // QCSim statevector workers have no tensor chain. Keep the original
        // typed and native settings for any rows that fall back to MPS.
        cone_config->SetMpsFusionBranchRelease(false);
        cone_config->ClearTuningOptions();
        cone_config->fixed_backend = true;
        cone_config->enable_causal_cone_reduction = false;
        cone_config->terminal_channel_policy = "trajectories"; // Only unitary gates reach a cone worker.
        GetMaestroObjectWithMute();
    }

    // Cones and fallbacks each get the whole budget, so they run one after the other.
    {
        std::vector<WorkerNetwork> networks(cone_workers);
        Utils::RunBatchRows(cone_jobs.size(), cone_workers, [&](size_t worker, size_t index) {
            const auto [circuit, job] = cone_jobs[index];
            networks[worker].Run(*job, result.values[circuit], *cone_config, widest_cone);
            job->circuit.reset();
        });
    }
    Utils::RunBatchRows(fallbacks.size(), workers, [&](size_t, size_t index) {
        const auto &job = fallbacks[index];
        const auto c = job.row;
        const auto &indices = plans[c].fallback_terms;
        auto row_config = fallback_config;
        if (!seeds.empty())
            row_config.seed = seeds[c];
        const auto estimate = EstimateCircuit(circuits[c], job.terms, row_config);
        for (size_t i = 0; i < indices.size(); ++i)
            result.values[c][indices[i]] = estimate.values[i];
    });
    result.batched_jobs = cone_jobs.size();
    result.fallback_workers = std::min(fallbacks.size(), workers);
    result.fallback_circuits = fallbacks.size();
    result.backend = result.batched_jobs ? "cpu_batched" : "per_circuit";
    result.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace MaestroExecution
