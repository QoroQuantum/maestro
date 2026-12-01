#include "Estimation.h"

#include "NoisePolicy.h"
#include "SimulatorConfig.h"
#include "TerminalExpectation.h"
#include "Transforms/BoundedPauli.h"
#include "Transforms/CausalConeTransform.h"
#include "Transforms/ConeAnalysis.h"
#include "Transforms/ObservableClustering.h"
#include "Transforms/TransformPipeline.h"
#include "Json/Json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace MaestroExecution
{
namespace
{
using Clock = std::chrono::steady_clock;

size_t Width(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables)
{
    size_t width = circuit->GetMaxQubitIndex() + 1;
    for (const auto &p : observables)
        width = std::max(width, p.size());
    return std::max(size_t{1}, width);
}

std::optional<size_t> ClusterBudget(const SimulatorConfig &config)
{
    if (config.max_cluster_qubits)
        return config.max_cluster_qubits;
    // Bound dense batching by default (16 MiB of complex doubles). A single
    // larger cone remains intact: this is an exact grouping policy, not a cut.
    if (config.simulation_type == Simulators::SimulationType::kStatevector)
        return 20;
    if (config.simulation_type == Simulators::SimulationType::kDensityMatrix)
        return 10;
    return std::nullopt;
}

bool SameUnitaryCircuit(const EstimationGroup &a, const EstimationGroup &b)
{
    if (a.qubits != b.qubits)
        return false;
    const auto &left = a.circuit->GetOperations(), &right = b.circuit->GetOperations();
    if (left.size() != right.size())
        return false;
    for (size_t i = 0; i < left.size(); ++i)
    {
        const auto x = std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(left[i]);
        const auto y = std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(right[i]);
        // Do not combine stochastic trajectories or unknown custom matrices.
        if (!x || !y || x->GetGateType() == Circuits::QuantumGateType::kNone || x->GetGateType() != y->GetGateType() ||
            x->GetNumQubits() != y->GetNumQubits() || x->GetParams() != y->GetParams())
            return false;
        for (unsigned int q = 0; q < x->GetNumQubits(); ++q)
            if (x->GetQubit(q) != y->GetQubit(q))
                return false;
    }
    return true;
}

bool ResolveConstants(EstimationGroup &group, const SimulatorConfig &config, EstimationPlan &plan)
{
    const auto count = group.indices.size();
    for (size_t i = group.indices.size(); i-- > 0;)
        if (!Simulators::IsDistributedGpuSimulator(config.simulator_type) &&
            (group.factors[i] == 0 || group.observables[i].find_first_not_of("Ii") == std::string::npos))
        {
            plan.resolved_values[group.indices[i]] = group.factors[i];
            group.indices.erase(group.indices.begin() + i);
            group.factors.erase(group.factors.begin() + i);
            group.observables.erase(group.observables.begin() + i);
        }
    return group.indices.size() != count;
}

void FinishGroup(EstimationGroup group, EstimationPlan &plan)
{
    if (group.indices.empty())
        return;
    group.qubits = Width(group.circuit, group.observables);
    for (auto &existing : plan.groups)
        if (SameUnitaryCircuit(existing, group))
        {
            existing.indices.insert(existing.indices.end(), group.indices.begin(), group.indices.end());
            existing.observables.insert(existing.observables.end(), group.observables.begin(), group.observables.end());
            existing.factors.insert(existing.factors.end(), group.factors.begin(), group.factors.end());
            return;
        }
    plan.qubits_after = std::max(plan.qubits_after, group.qubits);
    plan.total_cluster_qubits += group.qubits;
    plan.groups.push_back(std::move(group));
}

bool PrepareCached(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables, const SimulatorConfig &config,
                   EstimationCache &cache, EstimationPlan &plan)
{
    if (config.auto_reduce || config.observable_error_tolerance || !config.enable_causal_cone_reduction ||
        Simulators::IsDistributedGpuSimulator(config.simulator_type) ||
        !CanTraceCone(circuit, observables, HasEnsembleState(config), config.allow_reset_marginalization))
        return false;
    std::vector<size_t> signature{Width(circuit, observables),
                                  static_cast<size_t>(config.simulator_type),
                                  static_cast<size_t>(config.simulation_type),
                                  config.enable_observable_clustering,
                                  config.fixed_backend,
                                  config.allow_reset_marginalization,
                                  ClusterBudget(config).value_or(0),
                                  config.min_cluster_qubits.value_or(0)};
    for (const auto &op : circuit->GetOperations())
    {
        const auto qs = op->AffectedQubits();
        if (qs.size() <= 1)
            continue;
        signature.push_back(qs.size());
        signature.insert(signature.end(), qs.begin(), qs.end());
    }
    if (signature != cache.signature || observables != cache.observables)
    {
        cache.signature = std::move(signature);
        cache.observables = observables;
        cache.groups.clear();
        cache.mappings.clear();
        if (config.enable_observable_clustering && BenefitsFromObservableClustering(config.simulator_type, config.simulation_type))
            cache.groups = ClusterObservables(circuit, observables, ClusterBudget(config), HasEnsembleState(config), config.min_cluster_qubits, false,
                                              config.allow_reset_marginalization);
        else
        {
            cache.groups.emplace_back(observables.size());
            std::iota(cache.groups.back().begin(), cache.groups.back().end(), size_t{0});
        }
        for (const auto &group : cache.groups)
        {
            std::vector<std::string> subset;
            for (auto i : group)
                subset.push_back(observables[i]);
            cache.mappings.push_back(TraceStructuralCone(circuit, subset).mapping);
        }
    }
    else
        ++cache.hits;
    // Noise is injected in full, before reuse. This preserves delay scheduling,
    // spectator crosstalk, and RNG consumption. Cached structural maps allow
    // extra local operations but never reuse a noiseless symmetry projection.
    for (size_t g = 0; g < cache.groups.size(); ++g)
    {
        const auto &mapping = cache.mappings[g];
        EstimationGroup group;
        group.circuit = std::make_shared<Circuits::Circuit<double>>();
        group.indices = cache.groups[g];
        group.factors.assign(group.indices.size(), 1);
        group.qubits = std::max(size_t{1}, mapping.size());
        for (auto i : group.indices)
        {
            std::string p(group.qubits, 'I');
            for (const auto &[original, compact] : mapping)
                if (original < observables[i].size())
                    p[compact] = observables[i][original];
            group.observables.push_back(std::move(p));
        }
        for (const auto &op : circuit->GetOperations())
        {
            const auto qs = op->AffectedQubits();
            if (!qs.empty() && std::all_of(qs.begin(), qs.end(), [&](size_t q) { return mapping.count(q); }))
                group.circuit->AddOperation(op->Remap(mapping, {}));
        }
        TransformContext local{group.circuit, group.observables, config.simulator_type, config};
        TransformPipeline::Tighten(local, group.qubits, false);
        ResolveConstants(group, config, plan);
        FinishGroup(std::move(group), plan);
    }
    return true;
}

void Scatter(std::vector<double> &values, const EstimationGroup &group, const std::vector<double> &sample)
{
    if (sample.size() != group.indices.size())
        throw std::runtime_error("Backend returned an invalid expectation vector");
    for (size_t i = 0; i < sample.size(); ++i)
        values[group.indices[i]] = sample[i] * group.factors[i];
}
} // namespace

EstimationPlan PrepareEstimation(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables,
                                 const SimulatorConfig &config, EstimationCache *cache)
{
    if (!circuit)
        throw std::invalid_argument("Estimation requires a non-null circuit");
    Simulators::ValidatePauliStrings(observables);
    config.Validate();
    EstimationPlan plan;
    plan.qubits_before = Width(circuit, observables);
    plan.resolved_values.assign(observables.size(), 0);
    plan.error_bounds.assign(observables.size(), 0);
    if (observables.empty())
        return plan;
    const auto start = Clock::now();
    auto prepared = circuit->RemoveEndMeasurements();
    if (cache && PrepareCached(prepared, observables, config, *cache, plan))
    {
        plan.reduction_time = std::chrono::duration<double>(Clock::now() - start).count();
        return plan;
    }
    std::vector<std::string> paulis;
    std::vector<size_t> source_indices;
    BoundedPauliWorkspace bounded_workspace;
    for (size_t i = 0; i < observables.size(); ++i)
    {
        if (!Simulators::IsDistributedGpuSimulator(config.simulator_type) && observables[i].find_first_not_of("Ii") == std::string::npos)
        {
            plan.resolved_values[i] = 1;
            if (config.observable_error_tolerance && HasEnsembleState(config))
                ++plan.bounded_observables;
            continue;
        }
        if (config.observable_error_tolerance && HasEnsembleState(config) && !Simulators::IsDistributedGpuSimulator(config.simulator_type))
            if (const auto value = EvaluateBoundedPauli(prepared, observables[i], *config.observable_error_tolerance, &bounded_workspace))
            {
                plan.resolved_values[i] = value->value;
                plan.error_bounds[i] = value->error;
                ++plan.bounded_observables;
                continue;
            }
        source_indices.push_back(i);
        paulis.push_back(observables[i]);
    }
    if (paulis.empty())
    {
        plan.reduction_time = std::chrono::duration<double>(Clock::now() - start).count();
        return plan;
    }
    TransformContext global{prepared, paulis, config.simulator_type, config};
    global.expectation_factors.assign(paulis.size(), 1.0);
    TransformPipeline::ApplyParity(global);
    std::vector<std::vector<size_t>> groups;
    ConeSource cluster_source;
    if (config.enable_causal_cone_reduction && config.enable_observable_clustering && paulis.size() > 1 &&
        !Simulators::IsDistributedGpuSimulator(config.simulator_type) && BenefitsFromObservableClustering(config.simulator_type, config.simulation_type))
        groups = ClusterObservables(prepared, paulis, ClusterBudget(config), HasEnsembleState(config), config.min_cluster_qubits, true,
                                    config.allow_reset_marginalization, CanNormalizeZZ(config), cluster_source);
    else
    {
        groups.emplace_back(paulis.size());
        std::iota(groups.back().begin(), groups.back().end(), size_t{0});
    }

    const bool stabilizerOnly = HasCandidateList(config)
                                    ? std::all_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                                                  [](const auto &candidate) { return candidate.second == Simulators::SimulationType::kStabilizer; })
                                    : config.simulation_type == Simulators::SimulationType::kStabilizer;
    std::vector<size_t> sourceRetry;
    const auto source_width = cluster_source.circuit ? cluster_source.width : Width(prepared, paulis);
    for (auto &indices : groups)
    {
        EstimationGroup group;
        group.circuit = prepared;
        for (auto i : indices)
        {
            group.indices.push_back(source_indices[i]);
            group.observables.push_back(paulis[i]);
            group.factors.push_back(global.expectation_factors[i]);
        }
        TransformContext local{group.circuit, group.observables, config.simulator_type, config};
        local.expectation_factors.assign(group.indices.size(), 1.0);
        TightenEstimationGroup(local, source_width, !global.auto_reduced, cluster_source.circuit ? &cluster_source : nullptr);
        for (size_t i = 0; i < group.factors.size(); ++i)
            group.factors[i] *= local.expectation_factors[i];
        const bool reduced = global.auto_reduced || local.auto_reduced;
        const bool resolved = ResolveConstants(group, config, plan);
        // A surviving generic parity rotation cannot run on a stabilizer.
        // Keep projected constants and runnable groups. For the rest, the
        // physical cone and optimizer may remove the source gate or fold T;T to S.
        if (reduced && stabilizerOnly && !group.indices.empty() && !group.circuit->IsClifford())
        {
            sourceRetry.insert(sourceRetry.end(), group.indices.begin(), group.indices.end());
            plan.auto_reduced |= resolved;
        }
        else
        {
            plan.auto_reduced |= reduced;
            FinishGroup(std::move(group), plan);
        }
    }
    if (!sourceRetry.empty())
    {
        std::vector<std::string> physicalObservables;
        for (const auto index : sourceRetry)
            physicalObservables.push_back(observables[index]);
        auto physicalConfig = config;
        physicalConfig.auto_reduce = false;
        auto physical = PrepareEstimation(circuit, physicalObservables, physicalConfig, cache);
        for (size_t i = 0; i < sourceRetry.size(); ++i)
        {
            plan.resolved_values[sourceRetry[i]] = physical.resolved_values[i];
            plan.error_bounds[sourceRetry[i]] = physical.error_bounds[i];
        }
        plan.bounded_observables += physical.bounded_observables;
        for (auto &group : physical.groups)
        {
            for (auto &index : group.indices)
                index = sourceRetry[index];
            FinishGroup(std::move(group), plan);
        }
    }
    plan.reduction_time = std::chrono::duration<double>(Clock::now() - start).count();
    return plan;
}

EstimationResult EstimateCircuit(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables,
                                 const SimulatorConfig &config, EstimationCache *cache)
{
    if (!circuit)
        throw std::invalid_argument("Circuit is null.");
    config.Validate();
    const auto terminal = PrepareTerminalExpectation(circuit, observables, config);
    const bool stochastic = terminal ? terminal->RequiresTrajectories() : HasStochasticEvolution(circuit, UsesExactQuantumChannels(config));
    const size_t trajectories = stochastic && !observables.empty() ? kMeasurementTrajectories : 1;
    const auto prefix = terminal ? EstimateDeterministicTerminalPrefix(*terminal, config) : std::nullopt;
    const auto evaluate = [&](const SimulatorConfig &next) {
        return terminal ? EstimateTerminalExpectation(*terminal, next, cache, prefix ? &*prefix : nullptr)
                        : EstimateCircuitTrajectory(circuit, observables, next, cache);
    };
    if (trajectories == 1)
    {
        auto result = evaluate(config);
        result.terminal_channels_averaged = terminal.has_value();
        return result;
    }

    EstimationResult result;
    std::vector<double> means(observables.size()), m2(observables.size()), bounds(observables.size());
    double elapsed = prefix ? prefix->time_taken : 0.;
    auto next = config;
    for (size_t r = 0; r < trajectories; ++r)
    {
        if (config.seed)
            next.seed = Simulators::IState::DeriveSeed(*config.seed, r);
        result = evaluate(next);
        elapsed += result.time_taken;
        for (size_t i = 0; i < means.size(); ++i)
        {
            const double delta = result.values[i] - means[i];
            means[i] += delta / (r + 1);
            m2[i] += delta * (result.values[i] - means[i]);
            bounds[i] += result.plan.error_bounds[i] / trajectories;
        }
    }
    result.standard_errors.resize(means.size());
    for (size_t i = 0; i < means.size(); ++i)
        result.standard_errors[i] = std::sqrt(std::max(0.0, m2[i]) / (trajectories - 1) / trajectories);
    result.values = std::move(means);
    result.plan.error_bounds = std::move(bounds);
    result.time_taken = elapsed;
    result.measurement_trajectories = trajectories;
    result.terminal_channels_averaged = terminal.has_value();
    return result;
}

EstimationResult EstimateCircuitTrajectory(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables,
                                           const SimulatorConfig &config, EstimationCache *cache)
{
    return EstimateCircuitTrajectory(circuit, observables, config, cache, {});
}

EstimationResult EstimateCircuitTrajectory(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables,
                                           const SimulatorConfig &config, EstimationCache *cache,
                                           const std::function<std::shared_ptr<Circuits::Circuit<double>>(const EstimationGroup &)> &execution_circuit)
{
    EstimationResult result;
    result.values.assign(observables.size(), 0.0);
    result.simulator = config.simulator_type;
    result.method = config.simulation_type;
    result.plan = PrepareEstimation(circuit, observables, config, cache);
    result.values = result.plan.resolved_values;
    result.time_taken = result.plan.reduction_time;
    if (result.plan.groups.empty())
        return result;

    struct GroupNetwork
    {
        unsigned long handle = 0;
        std::shared_ptr<Network::INetwork<double>> network;

        GroupNetwork() = default;
        GroupNetwork(const GroupNetwork &) = delete;
        GroupNetwork &operator=(const GroupNetwork &) = delete;

        ~GroupNetwork()
        {
            network.reset();
            if (handle)
                DestroySimpleSimulator(handle);
        }
    };

    // Fixed statevector jobs reset and size their register on each execution.
    // Share only the configured network. Trajectories keep independent RNGs.
    const bool reuse = result.plan.groups.size() > 1 && !execution_circuit && config.fixed_backend &&
                       config.simulator_type == Simulators::SimulatorType::kQCSim && config.simulation_type == Simulators::SimulationType::kStatevector &&
                       !HasStochasticEvolution(circuit, false);
    GroupNetwork shared;
    GetMaestroObjectWithMute();
    for (const auto &group : result.plan.groups)
    {
        GroupNetwork local;
        auto &owner = reuse ? shared : local;
        auto &network = owner.network;
        if (!network)
        {
            owner.handle = CreateSimpleSimulator(static_cast<int>(reuse ? result.plan.qubits_after : group.qubits));
            if (!owner.handle)
                throw std::runtime_error("Failed to create simulator handle");
            network = ConfigureNetwork(owner.handle, config);
            if (!network)
                throw std::runtime_error("Failed to configure network");
            // The caller has already chosen the terminal plan or requested this raw trajectory.
            network->Configure("terminal_channel_policy", "trajectories");
        }
        if (config.fixed_backend &&
            (network->GetSimulator()->GetType() != config.simulator_type || network->GetSimulator()->GetSimulationType() != config.simulation_type))
            throw Error("backend_unavailable", "Requested fixed backend/method is unavailable");
        // Only a fixed backend runs on the network's simulator; automatic
        // selection creates its GPU backend on the configured device, checked
        // after the run.
        if (config.fixed_backend && !Simulators::IsDistributedGpuSimulator(config.simulator_type) && config.native_options.count("gpu_device") &&
            network->GetSimulator()->GetGpuDevice() != std::stoi(config.native_options.at("gpu_device")))
            throw Error("backend_unavailable", "Requested GPU device was not selected");
        const auto start = Clock::now();
        Scatter(result.values, group, network->ExecuteOnHostExpectations(execution_circuit ? execution_circuit(group) : group.circuit, 0, group.observables));
        result.time_taken += std::chrono::duration<double>(Clock::now() - start).count();
        if (network->GetLastSimulatorType() == Simulators::SimulatorType::kGpuSim && config.native_options.count("gpu_device") &&
            network->GetLastGpuDevice() != std::stoi(config.native_options.at("gpu_device")))
            throw Error("backend_unavailable", "Requested GPU device was not selected");
        if (result.cluster_methods.empty())
        {
            result.simulator = network->GetLastSimulatorType();
            result.method = network->GetLastSimulationType();
            result.gpu_device = network->GetLastGpuDevice();
        }
        result.cluster_methods.push_back(network->GetLastSimulationType());
        result.gate_fusion = result.gate_fusion || network->WasGateFusionEnabled();
        result.gate_fusion_max_qubits = std::max(result.gate_fusion_max_qubits, static_cast<size_t>(network->GetLastGateFusionMaxQubits()));
        result.max_bond_dimension = std::max(result.max_bond_dimension, network->GetCurrentMaxBondDimension());
    }
    return result;
}

SimulatorConfig NetworkEstimateConfig(const Network::INetwork<double> &network)
{
    // Plan for every backend the network may run: its simulator's while
    // selection keeps it, else any candidate selection may choose (a
    // configured list, or the whole set a cost model ranks).
    SimulatorConfig config;
    config.simulator_type = network.GetSimulator()->GetType();
    config.simulation_type = network.GetSimulator()->GetSimulationType();
    config.fixed_backend = true;
    if (network.GetOptimizeSimulator() && !Simulators::IsDistributedGpuSimulator(network.GetSimulator()->GetType()))
    {
        auto candidates = network.GetOptimizationCandidates();
        if (candidates.empty() && network.HasCostModel())
        {
            const auto &set = network.GetSimulatorsSet();
            candidates.assign(set.begin(), set.end());
            std::sort(candidates.begin(), candidates.end());
        }
        if (!candidates.empty())
        {
            config.fixed_backend = false;
            config.optimization_candidates = std::move(candidates);
        }
    }
    const auto terminal_policy = network.GetSimulator()->GetConfiguration("terminal_channel_policy");
    if (!terminal_policy.empty())
        config.terminal_channel_policy = terminal_policy;
    return config;
}

std::optional<std::vector<double>> TryNetworkTerminalExpectation(const std::shared_ptr<Circuits::Circuit<double>> &circuit,
                                                                 const std::vector<std::string> &observables, const Network::INetwork<double> &network,
                                                                 const NetworkExpectationEvaluator &evaluate)
{
    if (!circuit || observables.empty() || !circuit->HasQuantumChannels() || !network.GetSimulator())
        return std::nullopt;
    const auto terminal = PrepareTerminalExpectation(circuit, observables, NetworkEstimateConfig(network));
    if (!terminal)
        return std::nullopt;
    const auto prefix = terminal->prefix_observables.empty() ? std::vector<double>{} : evaluate(terminal->prefix, terminal->prefix_observables);
    const auto sampled = terminal->sampled_indices.empty() ? std::vector<double>{} : evaluate(circuit, terminal->sampled_observables);
    return terminal->Combine(prefix, sampled);
}

std::vector<double> EstimateOnNetwork(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const std::vector<std::string> &observables,
                                      const std::shared_ptr<Network::INetwork<double>> &network, std::optional<size_t> host, bool auto_reduce,
                                      EstimationCache *cache, bool *executed)
{
    if (executed)
        *executed = false;
    if (observables.empty())
        return {};
    const auto simulator = network->GetSimulator();
    if (!simulator || (!host && network->GetNumHosts() != 1))
    {
        // A network without a simulator does not simulate.
        if (executed)
            *executed = simulator != nullptr;
        return host ? network->ExecuteOnHostExpectations(circuit, *host, observables) : network->ExecuteExpectations(circuit, observables);
    }
    auto config = NetworkEstimateConfig(*network);
    config.auto_reduce = auto_reduce;
    const auto plan = PrepareEstimation(circuit, observables, config, cache);
    auto values = plan.resolved_values;
    for (const auto &group : plan.groups)
        Scatter(values, group, network->ExecuteOnHostExpectations(group.circuit, host.value_or(0), group.observables));
    if (executed)
        *executed = !plan.groups.empty();
    return values;
}
} // namespace MaestroExecution
