/**
 * @file SimulatorConfig.h
 * @ingroup execution
 * @brief Shared native simulator configuration with no Python dependency.
 */
#pragma once
#include "../Network/Configuration.h"
#include "../Simulators/Core/RandomSeed.h"
#include "../Utils/SystemMemory.h"
#include "../Utils/Threads/RealizationWorkers.h"
#include "../maestrolib/Interface.h"
#include "../maestrolib/Maestro.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace MaestroExecution
{
// Deduplication cadence for PauliPropagator simulations that leave it unset.
inline constexpr int kDefaultPpGatesBetweenDeduplications = 10;

inline const std::vector<std::string> &TruncationModes()
{
    static const std::vector<std::string> values{"relative_max", "discarded_weight"};
    return values;
}

inline const std::vector<std::string> &Precisions()
{
    static const std::vector<std::string> values{"single", "double"};
    return values;
}

inline const std::vector<std::string> &PairRoutingModes()
{
    static const std::vector<std::string> values{"minimum_bond", "bond_cost", "cap_aware"};
    return values;
}

inline const std::vector<std::string> &SvdSolvers()
{
    static const std::vector<std::string> values{"gesvd", "gesvdj", "gesvdp", "gesvdr"};
    return values;
}

inline const std::vector<std::string> &MpsSamplingModes()
{
    static const std::vector<std::string> values{"probabilities", "apply_measure"};
    return values;
}

inline const std::vector<std::string> &CountsPolicies()
{
    static const std::vector<std::string> values{"auto", "legacy", "frame_v1", "multinomial_v1"};
    return values;
}

inline const std::vector<std::string> &TerminalChannelPolicies()
{
    static const std::vector<std::string> values{"auto", "trajectories"};
    return values;
}

inline const std::vector<std::string> &MpsRoutingStrategies()
{
    static const std::vector<std::string> values{"combined", "legacy"};
    return values;
}

inline const std::vector<std::string> &KrausCompletenessChecks()
{
    static const std::vector<std::string> values{"ignore", "warn", "strict"};
    return values;
}

inline void RequireOneOf(const std::optional<std::string> &value, const std::vector<std::string> &allowed, const char *name)
{
    if (!value || std::find(allowed.begin(), allowed.end(), *value) != allowed.end())
        return;
    std::string message = std::string(name) + " must be one of";
    for (size_t i = 0; i < allowed.size(); ++i)
        message += (i ? ", '" : " '") + allowed[i] + "'";
    throw std::invalid_argument(message + "; got '" + *value + "'.");
}

// Range limits of the Pauli propagation tuning options, shared by native
// requests (Options.h) and the typed SimulatorConfig fields. Returns an empty
// string for a valid value, otherwise the error message.
inline std::string PauliTuningError(const std::string &name, uint64_t value, bool gpu)
{
    constexpr auto kMax = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    if (name == "pp_workers")
    {
        if (gpu)
            return value >= 1 && value <= 64 ? "" : "GPU pp_workers must be in [1, 64]";
        return value <= 1024 ? "" : "pp_workers exceeds 1024";
    }
    if (name == "pp_max_fused_gates")
        return value >= 1 && value <= 256 ? "" : "pp_max_fused_gates must be in [1, 256]";
    if (name == "pp_memory_limit_bytes")
        return value >= 1 && value <= kMax ? "" : "pp_memory_limit_bytes must be positive and at most 2**63 - 1";
    if (name == "pp_sampling_cache_nodes")
        return value <= kMax ? "" : "pp_sampling_cache_nodes must be at most 2**63 - 1";
    return "";
}

/// @ingroup execution
struct SimulatorConfig
{
    // Python exposes these typed fields directly. Native requests also use typed
    // network controls, but store most validated backend options in
    // native_options below. Both representations are active and meet in
    // ConfigureNetwork.
    Simulators::SimulatorType simulator_type = Simulators::SimulatorType::kQCSim;
    Simulators::SimulationType simulation_type = Simulators::SimulationType::kStatevector;
    // Unset uses the backend default; GPU MPS/MPO resolve to 128 in the network
    // configuration so initial-layout planning and execution share the cap.
    // The three truncation settings also apply to MPO and GPU tensor networks.
    std::optional<size_t> max_bond_dimension = std::nullopt;
    // Unset keeps the backend default: 1e-15 for QCSim MPS/MPO. Explicit zero
    // disables this cutoff while retaining the backend's numerical rank floor.
    std::optional<double> singular_value_threshold = std::nullopt;
    // "relative_max" (keep sigma_i >= threshold * sigma_max, the historical
    // QCSim/GPU convention) or "discarded_weight" (discard the smallest singular
    // values until their cumulative squared weight reaches the threshold,
    // matching Qiskit Aer's and ITensor's convention -- the default on every
    // backend unless this is set). The Aer backend only ever implements
    // discarded_weight and raises if relative_max is requested; QCSim and the GPU
    // backend support switching between both.
    std::optional<std::string> truncation_mode = std::nullopt;
    // "single" or "double" for Qiskit Aer and the GPU simulators; unset keeps
    // each backend's default. Other backends ignore it.
    std::optional<std::string> precision = std::nullopt;
    bool disable_optimized_swapping = false;
    int lookahead_depth = -1;
    // CPU MPS/MPO automatic routing: "combined" or "legacy". Unset retains native options or the legacy default.
    std::optional<std::string> mps_routing_strategy;
    // Experimental accuracy-aware routing. Unset preserves native request values.
    std::optional<bool> mps_routing_virtual_bonds;
    std::optional<double> mps_routing_truncation_weight;
    // "probabilities" (no collapse) or "apply_measure" (measure and restore).
    std::string mps_sampling = "probabilities";
    std::optional<std::string> mpo_kraus_completeness_check = std::nullopt;
    bool mpo_restore_trace_after_truncation = false;
    bool mpo_hermitize_after_truncation = false;
    std::optional<bool> keep_nonzero_singular_values;
    std::optional<bool> tensor_cut_statistics;
    std::optional<bool> mps_use_gram_split;
    std::optional<uint64_t> mps_environment_cache_bytes;
    std::optional<bool> mpo_sparse_sampling;
    std::optional<bool> mps_prefix_sampling;
    std::optional<bool> mps_shot_major_sampling;
    std::optional<int> jacobi_svd_limit;
    std::optional<int> gpu_tile_qubits;
    std::optional<std::string> tensor_pair_routing;
    std::optional<bool> tensor_track_peak_bond;
    std::optional<bool> mps_stage_independent_gates;
    // GPU SVD solver per backend: "gesvd", "gesvdj", "gesvdp" or "gesvdr"; unset
    // keeps the GPU library's default.
    std::optional<std::string> mps_svd_solver = std::nullopt;
    std::optional<std::string> mpo_svd_solver = std::nullopt;
    std::optional<std::string> tensor_network_svd_solver = std::nullopt;

    // GPU thresholds apply at trim boundaries; QCSim also trims at deduplication boundaries.
    std::optional<double> pp_coefficient_threshold = std::nullopt;
    std::optional<size_t> pp_max_pauli_weight = std::nullopt;
    std::optional<int> pp_gates_between_trims = std::nullopt;
    std::optional<int> pp_gates_between_deduplications = std::nullopt;
    // Pauli propagation tuning; unset keeps the backend default. Limits are
    // in PauliTuningError.
    std::optional<uint64_t> pp_workers = std::nullopt;
    std::optional<uint64_t> pp_max_fused_gates = std::nullopt;
    std::optional<uint64_t> pp_memory_limit_bytes = std::nullopt;
    std::optional<uint64_t> pp_sampling_cache_nodes = std::nullopt;

    // path integral parameters
    std::optional<double> path_integral_threshold = std::nullopt;
    // QCSim extended stabilizer pruning. Unset (both) runs exactly. A
    // tolerance drops the components whose amplitude is at most this fraction
    // of the state's norm after each non-Clifford gate and measurement; a cap
    // then keeps at most this many of the largest. Either one selects
    // approximate mode, which batched extended frames cannot run.
    std::optional<double> extended_stabilizer_amplitude_tolerance = std::nullopt;
    std::optional<uint64_t> extended_stabilizer_max_components = std::nullopt;
    // Qiskit Aer extended stabilizer, under Aer's own names. Aer always
    // approximates a non-Clifford circuit: it samples a stabilizer-rank
    // decomposition of ceil(extent / error^2) terms, and samples outcomes from
    // it with the chosen method. Unset keeps Aer's defaults: an error of 0.05,
    // "resampled_metropolis", 5000 mixing steps, 100 norm estimation samples
    // and 3 repetitions. A different quantity from QCSim's pruning, so each
    // backend has its own settings (Validate refuses those of the other).
    std::optional<double> extended_stabilizer_approximation_error = std::nullopt;
    std::optional<std::string> extended_stabilizer_sampling_method = std::nullopt;
    std::optional<uint64_t> extended_stabilizer_metropolis_mixing_time = std::nullopt;
    std::optional<uint64_t> extended_stabilizer_norm_estimation_samples = std::nullopt;
    std::optional<uint64_t> extended_stabilizer_norm_estimation_repetitions = std::nullopt;
    std::optional<uint64_t> seed = std::nullopt;
    std::optional<int> gpu_device = std::nullopt;
    bool enable_causal_cone_reduction = true;
    // Exact independent sampling of disjoint measurement cones. Opt-in while
    // automatic selection lacks a workload-based cost model.
    bool enable_sampling_reduction = false;
    // Average over unobserved reset outcomes when reducing pure trajectories.
    // Preserves ensemble expectations/distributions, not individual trajectories.
    bool allow_reset_marginalization = false;
    // With causal-cone reduction, split multi-observable estimates into groups
    // with disjoint lightcones and simulate each on its own compact register.
    bool enable_observable_clustering = true;
    // Unset: dense statevectors use a 20-qubit batching budget, density matrices
    // use 10; other methods merge connected cones. Oversized cones stay intact.
    std::optional<size_t> max_cluster_qubits = std::nullopt;
    // Optionally batch disjoint small cones up to this width to amortize setup.
    std::optional<size_t> min_cluster_qubits = std::nullopt;
    // Opt-in absolute error budget per expectation, for bounded backward Pauli
    // evaluation of exact noisy channels. Unset preserves exact reduction.
    std::optional<double> observable_error_tolerance = std::nullopt;
    // Automatically reduce check-generated invariant subspaces for expectation evaluation.
    bool auto_reduce = true;
    // Values use the same names and syntax as ISimulator::Configure.
    std::unordered_map<std::string, std::string> distributed_options;

    // Native requests use fixed selection; Python's legacy automatic path keeps
    // its historical default. Extra options are validated by the request parser.
    std::vector<std::pair<Simulators::SimulatorType, Simulators::SimulationType>> optimization_candidates;
    bool fixed_backend = false;
    bool optimize_circuit = true;
    // Unset: each backend's default, which turns fusion off for registers too
    // small to benefit. true/false force it.
    std::optional<bool> gate_fusion;
    // Unset retains the network defaults and any native request options.
    std::optional<std::string> trajectory_policy;
    std::optional<size_t> trajectory_max_memory_mb;
    std::optional<size_t> max_simulators;
    // auto allows adaptive terminal count sampling with or without a seed.
    std::string counts_policy = "auto";
    std::unordered_map<std::string, std::string> native_options;
    // Auto averages eligible statevector channels at the final observable or measurement.
    // Trajectories requests branch sampling for those channels too.
    std::string terminal_channel_policy = "auto";
    // Written preserves measurement boundaries. An explicit native option
    // overrides this member, as it does for optimize_circuit. The default is auto.
    std::optional<std::string> measurement_order;

    // Both the typed and JSON interfaces use the same backend option, without
    // adding a data member to this public configuration structure.
    bool MpsFusionBranchRelease() const
    {
        if (native_options.empty())
            return false;
        static const std::string option = Simulators::RoutingConfig::kFusionBranchRelease;
        const auto setting = native_options.find(option);
        return setting != native_options.end() && Simulators::RoutingConfig::ParseFlag(setting->second);
    }

    void SetMpsFusionBranchRelease(bool enable)
    {
        if (enable)
            native_options[Simulators::RoutingConfig::kFusionBranchRelease] = "true";
        else
            native_options.erase(Simulators::RoutingConfig::kFusionBranchRelease);
    }

    bool SupportsFusionBranchRelease() const
    {
        if (fixed_backend || optimization_candidates.empty())
            return Simulators::SupportsNativeChainRouting(simulator_type, simulation_type);
        return std::all_of(optimization_candidates.begin(), optimization_candidates.end(),
                           [](const auto &candidate) { return Simulators::SupportsNativeChainRouting(candidate.first, candidate.second); });
    }

    // Whether the configuration may run this backend and method. With
    // automatic selection a candidate list names every backend allowed and
    // replaces the requested pair (ConfigureNetwork); otherwise only the
    // requested pair runs.
    bool MayRun(Simulators::SimulatorType type, Simulators::SimulationType method) const
    {
        if (fixed_backend || optimization_candidates.empty())
            return simulator_type == type && simulation_type == method;
        return std::find(optimization_candidates.begin(), optimization_candidates.end(), std::pair{type, method}) != optimization_candidates.end();
    }

    // Throws std::invalid_argument for an unsupported combination or value.
    void Validate() const
    {
        if (MpsFusionBranchRelease())
        {
            if (!SupportsFusionBranchRelease())
                throw std::invalid_argument("mps_fusion_branch_release requires QCSim or GPU MPS/MPO for every selected backend");
            const auto native = native_options.find("gate_fusion");
            const bool fusionOff = native == native_options.end() ? gate_fusion == false : (native->second == "false" || native->second == "0");
            if (fusionOff)
                throw std::invalid_argument("mps_fusion_branch_release requires gate_fusion to be enabled");
        }
        if ((simulator_type == Simulators::SimulatorType::kCompositeQCSim
#ifndef NO_QISKIT_AER
             || simulator_type == Simulators::SimulatorType::kCompositeQiskitAer
#endif
             ) &&
            simulation_type != Simulators::SimulationType::kStatevector)
            throw std::invalid_argument("Composite simulators only support Statevector simulation type.");
        if (simulator_type == Simulators::SimulatorType::kQuestSim && simulation_type != Simulators::SimulationType::kStatevector)
            throw std::invalid_argument("QuestSim only supports Statevector simulation type.");
        if (mps_routing_truncation_weight && (!std::isfinite(*mps_routing_truncation_weight) || *mps_routing_truncation_weight < 0.))
            throw std::invalid_argument("mps_routing_truncation_weight must be finite and nonnegative");
        if (gpu_device && *gpu_device < 0)
            throw std::invalid_argument("gpu_device must be nonnegative");
        if (const auto native = native_options.find("optimize_circuit"); native != native_options.end())
            Network::ParseOptimizeCircuit(native->second);
        RequireOneOf(trajectory_policy, {"block_v1", "shot_v1"}, "trajectory_policy");
        RequireOneOf(counts_policy, CountsPolicies(), "counts_policy");
        RequireOneOf(terminal_channel_policy, TerminalChannelPolicies(), "terminal_channel_policy");
        if (measurement_order)
            Simulators::IsWrittenMeasurementOrder(*measurement_order);
        if (const auto native = native_options.find(Simulators::kMeasurementOrderOption); native != native_options.end())
            Simulators::IsWrittenMeasurementOrder(native->second);
        if (const auto native = native_options.find("counts_policy"); native != native_options.end())
            RequireOneOf(native->second, CountsPolicies(), "counts_policy");
        if (trajectory_max_memory_mb && (!*trajectory_max_memory_mb || *trajectory_max_memory_mb > (std::numeric_limits<size_t>::max() >> 20)))
            throw std::invalid_argument("trajectory_max_memory_mb must be a positive representable MiB count");
        if (max_cluster_qubits && !*max_cluster_qubits)
            throw std::invalid_argument("max_cluster_qubits must be positive");
        if (min_cluster_qubits && (!*min_cluster_qubits || (max_cluster_qubits && *min_cluster_qubits > *max_cluster_qubits)))
            throw std::invalid_argument("min_cluster_qubits must be positive and no greater than max_cluster_qubits");
        if (observable_error_tolerance && (!std::isfinite(*observable_error_tolerance) || *observable_error_tolerance <= 0 || *observable_error_tolerance > 1))
            throw std::invalid_argument("observable_error_tolerance must be finite and in (0, 1]");
        if (max_simulators && (!*max_simulators || *max_simulators > 1024))
            throw std::invalid_argument("max_simulators must be between 1 and 1024");
        ValidateExtendedStabilizer();
        RequireOneOf(truncation_mode, TruncationModes(), "truncation_mode");
        RequireOneOf(precision, Precisions(), "precision");
        RequireOneOf(mps_sampling, MpsSamplingModes(), "mps_sampling");
        RequireOneOf(mps_routing_strategy, MpsRoutingStrategies(), "mps_routing_strategy");
        RequireOneOf(mpo_kraus_completeness_check, KrausCompletenessChecks(), "mpo_kraus_completeness_check");
        if (gpu_tile_qubits && *gpu_tile_qubits < -1)
            throw std::invalid_argument("gpu_tile_qubits must be at least -1");
        if (jacobi_svd_limit && (*jacobi_svd_limit < -1 || *jacobi_svd_limit > 256))
            throw std::invalid_argument("jacobi_svd_limit must be -1 to 256");
        RequireOneOf(tensor_pair_routing, PairRoutingModes(), "tensor_pair_routing");
        RequireOneOf(mps_svd_solver, SvdSolvers(), "mps_svd_solver");
        RequireOneOf(mpo_svd_solver, SvdSolvers(), "mpo_svd_solver");
        RequireOneOf(tensor_network_svd_solver, SvdSolvers(), "tensor_network_svd_solver");
        // The propagator takes these modulo a gate index.
        for (const auto &[cadence, name] :
             {std::pair{pp_gates_between_trims, "pp_gates_between_trims"}, std::pair{pp_gates_between_deduplications, "pp_gates_between_deduplications"}})
            if (cadence && *cadence < 1)
                throw std::invalid_argument(std::string(name) + " must be positive");
        for (const auto &[value, name] :
             {std::pair{pp_workers, "pp_workers"}, std::pair{pp_max_fused_gates, "pp_max_fused_gates"},
              std::pair{pp_memory_limit_bytes, "pp_memory_limit_bytes"}, std::pair{pp_sampling_cache_nodes, "pp_sampling_cache_nodes"}})
            if (value)
                if (const auto error = PauliTuningError(name, *value, simulator_type == Simulators::SimulatorType::kGpuSim); !error.empty())
                    throw std::invalid_argument(error);
        for (const auto &entry : distributed_options)
            if (entry.first.compare(0, 12, "distributed_") != 0 && entry.first.compare(0, 4, "mpi_") != 0)
                throw std::invalid_argument("distributed_options accepts only distributed_* and mpi_* keys");
        // Distribution is an explicit execution choice, never selected automatically.
        for (const auto &candidate : optimization_candidates)
            if (Simulators::IsDistributedGpuSimulator(candidate.first))
                throw std::invalid_argument("Distribution cannot be an automatic candidate");
    }

  private:
    // The settings of the two extended stabilizers, as typed fields and as
    // native keys: the range of each value, by the functions the simulators
    // use, and which backend a setting belongs to.
    void ValidateExtendedStabilizer() const
    {
        namespace Settings = Simulators::ExtendedStabilizerConfig;
        const auto reject = [](const std::string &error) {
            if (!error.empty())
                throw std::invalid_argument(error);
        };
        if (extended_stabilizer_amplitude_tolerance)
            reject(Settings::AmplitudeToleranceError(*extended_stabilizer_amplitude_tolerance));
        if (extended_stabilizer_max_components)
            reject(Settings::MaxComponentsError(*extended_stabilizer_max_components));
        if (extended_stabilizer_approximation_error)
            reject(Settings::ApproximationErrorError(*extended_stabilizer_approximation_error));
        if (extended_stabilizer_sampling_method)
            reject(Settings::SamplingMethodError(*extended_stabilizer_sampling_method));
        for (const auto &[count, key] : {std::pair{extended_stabilizer_metropolis_mixing_time, Settings::kMetropolisMixingTime},
                                         std::pair{extended_stabilizer_norm_estimation_samples, Settings::kNormEstimationSamples},
                                         std::pair{extended_stabilizer_norm_estimation_repetitions, Settings::kNormEstimationRepetitions}})
            if (count)
                reject(Settings::AerCountError(key, *count));
        bool nativePruning = false, nativeAer = false;
        for (const auto &[key, value] : native_options)
        {
            Settings::Validate(key, value);
            nativePruning = nativePruning || Settings::IsPruningKey(key);
            nativeAer = nativeAer || Settings::IsAerKey(key);
        }
        // Each backend approximates in its own way and ignores the settings of
        // the other. A setting is refused when the backend that would ignore it
        // may run, as the requested pair or as a candidate. A list with both
        // extended stabilizers therefore takes neither family.
        const auto extended = Simulators::SimulationType::kExtendedStabilizer;
#ifndef NO_QISKIT_AER
        if ((extended_stabilizer_amplitude_tolerance || extended_stabilizer_max_components || nativePruning) &&
            MayRun(Simulators::SimulatorType::kQiskitAer, extended))
            throw std::invalid_argument("extended_stabilizer_amplitude_tolerance and extended_stabilizer_max_components apply to the QCSim "
                                        "extended stabilizer only, and this configuration may run Aer's, which takes "
                                        "extended_stabilizer_approximation_error; a candidate list with both takes neither");
#endif
        if ((extended_stabilizer_approximation_error || extended_stabilizer_sampling_method || extended_stabilizer_metropolis_mixing_time ||
             extended_stabilizer_norm_estimation_samples || extended_stabilizer_norm_estimation_repetitions || nativeAer) &&
            MayRun(Simulators::SimulatorType::kQCSim, extended))
            throw std::invalid_argument("extended_stabilizer_approximation_error and the extended_stabilizer sampling settings apply to the Aer "
                                        "extended stabilizer only, and this configuration may run QCSim's, which takes "
                                        "extended_stabilizer_amplitude_tolerance and extended_stabilizer_max_components; a candidate list with "
                                        "both takes neither");
    }
};

// The realization state a method holds, for realization memory budgets
// (Utils::RealizationStateBytes); none when its size has no known bound.
inline std::optional<Utils::RealizationState> RealizationStateOf(Simulators::SimulationType method)
{
    using Method = Simulators::SimulationType;
    switch (method)
    {
    case Method::kStatevector:
        return Utils::RealizationState::kStatevector;
    case Method::kDensityMatrix:
        return Utils::RealizationState::kDensityMatrix;
    case Method::kStabilizer:
        return Utils::RealizationState::kStabilizer;
    case Method::kMatrixProductState:
        return Utils::RealizationState::kMatrixProductState;
    case Method::kMatrixProductOperator:
        return Utils::RealizationState::kMatrixProductOperator;
    default:
        return std::nullopt;
    }
}

// The configured MPS/MPO bond cap, or 0 when none is set.
inline size_t ConfiguredBondCap(const SimulatorConfig &config)
{
    if (config.max_bond_dimension)
        return *config.max_bond_dimension;
    auto value =
        config.native_options.find(config.simulation_type == Simulators::SimulationType::kMatrixProductOperator ? "matrix_product_operator_max_bond_dimension"
                                                                                                                : "matrix_product_state_max_bond_dimension");
    if (value == config.native_options.end())
        value = config.native_options.find("matrix_product_state_max_bond_dimension");
    return value == config.native_options.end() ? 0 : static_cast<size_t>(std::stoull(value->second));
}

inline bool UsesWrittenMeasurementOrder(const SimulatorConfig &config)
{
    return Simulators::UsesWrittenMeasurementOrder(config.native_options, config.measurement_order);
}

// Splitting the circuit into independent measurement cones changes which
// operations execute. Written order keeps the whole circuit on the backend.
inline bool AllowsDisjointSampling(const SimulatorConfig &config)
{
    return config.enable_sampling_reduction && !UsesWrittenMeasurementOrder(config) && !Simulators::IsDistributedGpuSimulator(config.simulator_type);
}

inline bool EffectiveOptimizeCircuit(const SimulatorConfig &config)
{
    const auto it = config.native_options.find("optimize_circuit");
    return it == config.native_options.end() ? config.optimize_circuit : Network::ParseOptimizeCircuit(it->second);
}

// Python sets typed options; native requests can supply the same settings
// in native_options. Match ConfigureNetwork's precedence for dry-run planning.
inline Simulators::ShotPrefixPolicy ConfiguredShotPrefix(const SimulatorConfig &config, Simulators::SimulatorType type, Simulators::SimulationType method)
{
    return Simulators::ShotPrefixPolicy::FromConfiguration(type, method, config.native_options, config.path_integral_threshold, config.measurement_order);
}

inline bool IsAerTrajectoryBackend(const SimulatorConfig &config);

// The soft realization memory budget in MiB (trajectory_max_memory_mb). Unset,
// it is 1 GiB, except on the CPU Aer statevector and MPS: Aer itself runs as
// many shots at once as the machine's memory holds, so their trajectories take
// half of it (Utils::MachineTrajectoryBudgetMB). With 1 GiB, 22 qubits got 5
// workers where Aer runs 16 shots, at twice its time.
inline size_t RealizationBudgetMB(const SimulatorConfig &config)
{
    if (config.trajectory_max_memory_mb)
        return *config.trajectory_max_memory_mb;
    const auto value = config.native_options.find("trajectory_max_memory_mb");
    if (value != config.native_options.end())
        return static_cast<size_t>(std::stoull(value->second));
    return IsAerTrajectoryBackend(config) ? Utils::MachineTrajectoryBudgetMB() : 1024;
}

// ConfigureNetwork applies the typed worker limit after native options.
inline std::optional<size_t> EffectiveMaxSimulators(const SimulatorConfig &config)
{
    if (config.max_simulators)
        return config.max_simulators;
    const auto value = config.native_options.find("max_simulators");
    return value == config.native_options.end() ? std::nullopt : std::optional<size_t>{static_cast<size_t>(std::stoull(value->second))};
}

// QCSim stores one d x left-bond x right-bond tensor per site (d=2 for
// MPS, 4 for MPO). The bond at cut i cannot exceed d^min(i,n-i), or the
// configured cap. Sum the rising/falling edges together and the plateau once.
inline long double BatchTensorWorkerBytes(bool mpo, size_t qubits, size_t bond_cap, size_t copies)
{
    const unsigned site_bits = mpo ? 2 : 1;
    const unsigned dimension = 1u << site_bits;
    const auto cap = static_cast<long double>(bond_cap ? bond_cap : std::numeric_limits<size_t>::max());
    long double rank = 1, adjacent_products = 0, squared_ranks = 0, ranks = 0;
    size_t edge = 0;
    while (edge < qubits / 2 && rank < cap)
    {
        const auto next = std::min(cap, rank * dimension);
        adjacent_products += 2 * rank * next;
        squared_ranks += 2 * rank * rank;
        ranks += 2 * rank;
        rank = next;
        ++edge;
    }
    const auto middle = static_cast<long double>(qubits - 2 * edge);
    adjacent_products += middle * rank * rank;
    squared_ranks += (middle + 1) * rank * rank;
    ranks += (middle + 1) * rank;

    // MPS may keep two square environments per bond. For MPO keep the
    // calibrated eight site-tensor payloads, including temporary direct sums.
    const long double tensor_bytes = 16 * dimension * adjacent_products;
    const long double register_bytes = (mpo ? 8 * tensor_bytes : tensor_bytes + 32 * squared_ranks) + 8 * ranks;

    // The largest adjacent block is central. A k-site contraction has
    // d^k * left-bond * right-bond complex entries before any truncation.
    const auto block = [&](size_t sites) {
        sites = std::min(sites, qubits);
        const size_t outside = qubits - sites;
        const auto boundary_rank = [&](size_t distance) { return std::min(cap, std::ldexp(1.L, static_cast<int>(site_bits * std::min(distance, edge)))); };
        return std::ldexp(1.L, static_cast<int>(site_bits * sites)) * boundary_rank(outside / 2) * boundary_rank(outside - outside / 2);
    };
    // Allow room for the contracted and weighted blocks, split factors and
    // thin-SVD solver scratch. MPO Hermitization can double both outer bonds
    // of a two-site split. Register checkpoints do not contain SVD workspaces.
    const auto peak_block = mpo ? std::max(block(3), 4 * block(2)) : block(3);
    return copies * (register_bytes + (1 << 20)) + 16 * 16 * peak_block;
}

// Bytes of one realization, or 0 when unknown. Batch admission supplies the
// number of retained register copies to include in a worker's estimate.
inline long double RealizationBytes(const SimulatorConfig &config, size_t qubits, size_t batch_copies = 0)
{
    const auto state = RealizationStateOf(config.simulation_type);
    if (!state)
        return 0;
    const bool tensor = *state == Utils::RealizationState::kMatrixProductState || *state == Utils::RealizationState::kMatrixProductOperator;
    size_t bond = tensor ? ConfiguredBondCap(config) : 0;
    if (tensor && batch_copies && config.simulator_type == Simulators::SimulatorType::kQCSim)
    {
        const auto bytes = BatchTensorWorkerBytes(*state == Utils::RealizationState::kMatrixProductOperator, qubits, bond, batch_copies);
        return bytes < static_cast<long double>(std::numeric_limits<size_t>::max()) ? bytes : 0;
    }
    if (tensor && batch_copies)
    {
        // The largest Schmidt rank is at the central cut. Each site has
        // dimension two for a state and four for a vectorized operator.
        const size_t exponent = (qubits / 2) * (*state == Utils::RealizationState::kMatrixProductOperator ? 2 : 1);
        if (exponent < std::numeric_limits<size_t>::digits)
        {
            const size_t physical = size_t{1} << exponent;
            bond = bond ? std::min(bond, physical) : physical;
        }
    }
    if (tensor && !bond)
        return 0;
    const long double bytes = Utils::RealizationStateBytes(*state, qubits, bond) * std::max<size_t>(1, batch_copies);
    return std::isfinite(bytes) && bytes < static_cast<long double>(std::numeric_limits<size_t>::max()) ? bytes : 0;
}

inline bool HasCandidateList(const SimulatorConfig &config)
{
    return !config.fixed_backend && !config.optimization_candidates.empty();
}

// The register bytes of the most demanding backend a request may run: a
// candidate list replaces the requested pair, and selection may run any of
// its entries. 0 when one of them has no known, representable bound.
inline long double MaxRealizationBytes(const SimulatorConfig &config, size_t qubits, size_t batch_copies = 0)
{
    if (!HasCandidateList(config))
        return RealizationBytes(config, qubits, batch_copies);
    long double largest = 0;
    for (const auto &[type, method] : config.optimization_candidates)
    {
        auto candidate = config;
        candidate.simulator_type = type;
        candidate.simulation_type = method;
        candidate.fixed_backend = true;
        candidate.optimization_candidates.clear();
        const long double bytes = RealizationBytes(candidate, qubits, batch_copies);
        if (!(bytes > 0))
            return 0;
        largest = std::max(largest, bytes);
    }
    return largest;
}

// Retained register copies for one network realization. A fixed one-shot job
// needs no reusable shot checkpoint. Automatic selection can prepare a saved
// prefix even for one shot. Dense clones share that prepared saved state,
// whereas bounded tensor/tableau clones copy it. The latter bound also covers
// private terminal measurement snapshots. State-byte workspace allowances do
// not replace accounting for these independently retained copies.
inline size_t NetworkRealizationCopies(const SimulatorConfig &config, bool multiple_shots)
{
    if (!multiple_shots && config.fixed_backend)
        return 2;
    const auto copies = [](Simulators::SimulationType method) {
        return method == Simulators::SimulationType::kStabilizer || method == Simulators::SimulationType::kMatrixProductState ||
                       method == Simulators::SimulationType::kMatrixProductOperator
                   ? size_t{4}
                   : size_t{3};
    };
    if (!HasCandidateList(config))
        return copies(config.simulation_type);
    size_t largest = 3;
    for (const auto &candidate : config.optimization_candidates)
        largest = std::max(largest, copies(candidate.second));
    return largest;
}

// Whether every backend a request may run is a QCSim one (realization workers
// rely on its thread budget).
inline bool RunsOnlyQCSim(const SimulatorConfig &config)
{
    if (!HasCandidateList(config))
        return config.simulator_type == Simulators::SimulatorType::kQCSim;
    return std::all_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                       [](const auto &candidate) { return candidate.first == Simulators::SimulatorType::kQCSim; });
}

// A fixed CPU Aer statevector or matrix product state: the Aer methods whose
// trajectories run as QCSim's do, on realization workers and reused sessions.
inline bool IsAerTrajectoryBackend(const SimulatorConfig &config)
{
#ifndef NO_QISKIT_AER
    return !HasCandidateList(config) && config.simulator_type == Simulators::SimulatorType::kQiskitAer &&
           (config.simulation_type == Simulators::SimulationType::kStatevector || config.simulation_type == Simulators::SimulationType::kMatrixProductState);
#else
    (void)config;
    return false;
#endif
}

// Whether every backend a request may run can host realization workers: QCSim,
// and the CPU Aer statevector and matrix product state. An Aer worker runs
// single-threaded (the network turns its internal threads off under a worker),
// so the workers supply the parallelism that Aer gives shots on its own.
inline bool RunsRealizationWorkerBackends(const SimulatorConfig &config)
{
    const auto supported = [](Simulators::SimulatorType type, Simulators::SimulationType method) {
        if (type == Simulators::SimulatorType::kQCSim)
            return true;
#ifndef NO_QISKIT_AER
        if (type == Simulators::SimulatorType::kQiskitAer)
            return method == Simulators::SimulationType::kStatevector || method == Simulators::SimulationType::kMatrixProductState;
#endif
        (void)method;
        return false;
    };
    if (!HasCandidateList(config))
        return supported(config.simulator_type, config.simulation_type);
    return std::all_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                       [&](const auto &candidate) { return supported(candidate.first, candidate.second); });
}

// Whether every backend a request may run evolves an ensemble: a density
// matrix or MPO, or a channel-capable Pauli propagator, whose observable passes
// through the adjoint channels. Planning may then treat resets and channels
// outside the observable support as maps that cancel. A candidate list
// replaces the requested pair, and selection may run any of its entries.
inline bool HasEnsembleState(const SimulatorConfig &config)
{
    const auto ensemble = [](Simulators::SimulatorType type, Simulators::SimulationType method) {
        return method == Simulators::SimulationType::kDensityMatrix || method == Simulators::SimulationType::kMatrixProductOperator ||
               Simulators::EvolvesExactQuantumChannels(type, method);
    };
    if (HasCandidateList(config))
        return std::all_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                           [&](const auto &candidate) { return ensemble(candidate.first, candidate.second); });
    return ensemble(config.simulator_type, config.simulation_type);
}

inline bool CandidateListAdmitsStabilizer(const SimulatorConfig &config)
{
    for (const auto &[type, method] : config.optimization_candidates)
        if (type == Simulators::SimulatorType::kQCSim && method == Simulators::SimulationType::kStabilizer)
            return true;
    return false;
}

// Whether the ordinary executor could itself run this request on the QCSim
// stabilizer simulator. ConfigureNetwork restricts automatic selection to the
// requested method, or to optimization_candidates when they are supplied: an
// explicit list replaces the requested method, so a requested Stabilizer
// method is admitted only if the list contains it too.
inline bool AdmitsStabilizerExecution(const SimulatorConfig &config)
{
    return HasCandidateList(config) ? CandidateListAdmitsStabilizer(config) : config.simulation_type == Simulators::SimulationType::kStabilizer;
}

// Whether a request may use reference frames: a QCSim Stabilizer request, or
// automatic selection that permits the stabilizer. An explicit candidate list
// names every backend the request allows and replaces the requested pair
// (ConfigureNetwork), so it decides on its own: frames need the QCSim
// stabilizer in it, whatever the requested backend.
inline bool AdmitsReferenceFrames(const SimulatorConfig &config)
{
    if (HasCandidateList(config))
        return CandidateListAdmitsStabilizer(config);
    return config.simulator_type == Simulators::SimulatorType::kQCSim &&
           (config.simulation_type == Simulators::SimulationType::kStabilizer || !config.fixed_backend);
}

// The QCSim extended stabilizer's pruning that a configuration asks for: the
// typed field, else its native key (ConfigureNetwork applies the typed field
// after the native options, so it decides). Parsed as the simulator parses it:
// a native value that Validate would refuse throws std::invalid_argument.
inline std::optional<double> EffectiveExtendedStabilizerTolerance(const SimulatorConfig &config)
{
    if (config.extended_stabilizer_amplitude_tolerance)
        return config.extended_stabilizer_amplitude_tolerance;
    const auto native = config.native_options.find(Simulators::ExtendedStabilizerConfig::kAmplitudeTolerance);
    return native == config.native_options.end() ? std::nullopt
                                                 : std::optional<double>(Simulators::ExtendedStabilizerConfig::ParseAmplitudeTolerance(native->second));
}

inline std::optional<uint64_t> EffectiveExtendedStabilizerMaxComponents(const SimulatorConfig &config)
{
    if (config.extended_stabilizer_max_components)
        return config.extended_stabilizer_max_components;
    const auto native = config.native_options.find(Simulators::ExtendedStabilizerConfig::kMaxComponents);
    return native == config.native_options.end() ? std::nullopt
                                                 : std::optional<uint64_t>(Simulators::ExtendedStabilizerConfig::ParseMaxComponents(native->second));
}

// Whether the configuration prunes the QCSim extended stabilizer: a positive
// tolerance or a component cap. Batched extended frames run exactly, so such a
// request keeps scalar trajectories. A zero tolerance drops nothing, so frames
// still apply. The method is not checked: callers ask this of a QCSim extended
// stabilizer request.
inline bool SetsExtendedStabilizerApproximation(const SimulatorConfig &config)
{
    const auto tolerance = EffectiveExtendedStabilizerTolerance(config);
    return (tolerance && *tolerance > 0) || EffectiveExtendedStabilizerMaxComponents(config);
}

// Whether a run of this configuration may prune: it sets the pruning and may
// run the QCSim extended stabilizer, requested or as a candidate.
inline bool PrunesExtendedStabilizer(const SimulatorConfig &config)
{
    return config.MayRun(Simulators::SimulatorType::kQCSim, Simulators::SimulationType::kExtendedStabilizer) && SetsExtendedStabilizerApproximation(config);
}

// ConfigureNetwork applies native counts_policy after the typed option.
inline const std::string &EffectiveCountsPolicy(const SimulatorConfig &config)
{
    const auto native = config.native_options.find("counts_policy");
    return native == config.native_options.end() ? config.counts_policy : native->second;
}

// ConfigureNetwork applies a typed seed after the native option map.
inline std::optional<uint64_t> EffectiveSamplingSeed(const SimulatorConfig &config)
{
    if (config.seed)
        return config.seed;
    const auto native = config.native_options.find("seed");
    if (native != config.native_options.end())
        return std::stoull(native->second);
    return std::nullopt;
}

// Apply a resolved policy to a per-call copy, including native configurations.
inline void SetCountsPolicy(SimulatorConfig &config, std::string policy)
{
    config.native_options.erase("counts_policy");
    config.counts_policy = std::move(policy);
}

// auto never replaces a method the ordinary executor would honor. frame_v1 is an
// explicit opt-in and may replace an automatically selected method, but an
// explicit candidate list names every backend the request allows: frame_v1
// uses the stabilizer only if that list includes it. Sampling reduction keeps
// the ordinary executor, which splits disjoint measurement cones.
inline bool PreferFrameCounts(const SimulatorConfig &config)
{
    if (!AdmitsReferenceFrames(config) || config.enable_sampling_reduction)
        return false;
    const auto &policy = EffectiveCountsPolicy(config);
    if (policy == "frame_v1")
        return true;
    return policy == "auto" && AdmitsStabilizerExecution(config);
}

// The backend makes the cost-based choice once it knows the distribution.
// The optional noise seed remains accepted by existing C++ callers.
inline bool PreferMultinomialCounts(const SimulatorConfig &config, std::optional<uint64_t> = std::nullopt)
{
    if (const auto sampling = config.native_options.find("sampling_policy"); sampling != config.native_options.end() && sampling->second == "legacy")
        return false;
    const auto &policy = EffectiveCountsPolicy(config);
    if (policy == "multinomial_v1")
        return true;
    if (policy != "auto")
        return false;
    const auto supports = [](Simulators::SimulatorType backend, Simulators::SimulationType method) {
        using Method = Simulators::SimulationType;
        return backend == Simulators::SimulatorType::kQCSim &&
               (method == Method::kStatevector || method == Method::kDensityMatrix || method == Method::kPathIntegral ||
                method == Method::kMatrixProductState || method == Method::kMatrixProductOperator || method == Method::kExtendedStabilizer);
    };
    if (!HasCandidateList(config))
        return supports(config.simulator_type, config.simulation_type);
    for (const auto &[backend, method] : config.optimization_candidates)
        if (supports(backend, method))
            return true;
    return false;
}

// Whether noisy extended_stabilizer shots may run on batched Pauli frames
// (ExtendedFrameSampler): the QCSim extended stabilizer itself, as a direct
// session runs it, so not a candidate list (the network selects from it) or
// sampling reduction (the network splits measurement cones). Both automatic
// and explicitly requested frames support deterministic seeded execution;
// legacy keeps the scalar trajectories.
inline bool PreferExtendedFrames(const SimulatorConfig &config)
{
    if (config.simulator_type != Simulators::SimulatorType::kQCSim || config.simulation_type != Simulators::SimulationType::kExtendedStabilizer ||
        HasCandidateList(config) || config.enable_sampling_reduction)
        return false;
    const auto &policy = EffectiveCountsPolicy(config);
    if (policy == "frame_v1")
        return true;
    return policy == "auto";
}

// Native Configure keys for typed options without a one-to-one key. Precision
// sets both precision aliases for compatibility with existing callers.
inline std::vector<std::pair<std::string, std::string>> TypedNativeOptions(const SimulatorConfig &config)
{
    std::vector<std::pair<std::string, std::string>> options;
    for (const auto &[backend, solver] : {std::pair{"matrix_product_state", config.mps_svd_solver}, std::pair{"matrix_product_operator", config.mpo_svd_solver},
                                          std::pair{"tensor_network", config.tensor_network_svd_solver}})
        if (solver)
            options.emplace_back(std::string(backend) + "_use_" + *solver, "true");
    if (config.precision)
    {
        options.emplace_back("precision", *config.precision);
        options.emplace_back("use_double_precision", *config.precision == "double" ? "1" : "0");
    }
    options.emplace_back("mps_sample_measure_algorithm", "mps_" + config.mps_sampling);
    return options;
}

// Helper to configure the simulation network. The network's simulator selects
// the backend; network execution allocates its own register (see
// INetwork::CreateSimulator). allocationQubits says how it is used:
//  - 0: the network executes. A fixed backend or a candidate gets a placeholder
//    of INetwork::kBackendPlaceholderQubits qubits, never a dense register of
//    the whole network that execution would discard. Distribution keeps the
//    whole network's register, on which it executes.
//  - nonzero: the caller operates on GetSimulator() itself. A fixed backend,
//    a distributed one or the first fitting candidate gets exactly that
//    register.
// Automatic selection without candidates keeps the cheap default placeholder
// either way; a caller that needs a register replaces it.
inline std::shared_ptr<Network::INetwork<double>> ConfigureNetwork(unsigned long int handle, const SimulatorConfig &config, size_t allocationQubits = 0)
{
    config.Validate();
    if (Simulators::IsDistributedGpuSimulator(config.simulator_type) && config.simulation_type != Simulators::SimulationType::kStatevector)
        throw std::invalid_argument("Distributed GPU supports only Statevector simulation");
    // QuEST only supports statevector simulation
    if (config.simulator_type == Simulators::SimulatorType::kQuestSim && config.simulation_type != Simulators::SimulationType::kStatevector)
    {
        throw std::invalid_argument("QuestSim only supports Statevector simulation type.");
    }

    // Composite only supports statevector simulation
    if ((config.simulator_type == Simulators::SimulatorType::kCompositeQCSim
#ifndef NO_QISKIT_AER
         || config.simulator_type == Simulators::SimulatorType::kCompositeQiskitAer
#endif
         ) &&
        config.simulation_type != Simulators::SimulationType::kStatevector)
    {
        throw std::invalid_argument("Composite simulators only support Statevector simulation type.");
    }

    if (RemoveAllOptimizationSimulatorsAndAdd(handle, (int)config.simulator_type, (int)config.simulation_type) == 0)
    {
        return nullptr;
    }

    if (!config.optimization_candidates.empty())
    {
        const auto &first = config.optimization_candidates.front();
        RemoveAllOptimizationSimulatorsAndAdd(handle, static_cast<int>(first.first), static_cast<int>(first.second));
        for (size_t i = 1; i < config.optimization_candidates.size(); ++i)
            AddOptimizationSimulator(handle, static_cast<int>(config.optimization_candidates[i].first),
                                     static_cast<int>(config.optimization_candidates[i].second));
    }
    auto *maestro = static_cast<Maestro *>(GetMaestroObject());
    auto network = maestro->GetSimpleSimulator(handle);

    if (!network)
        return nullptr;

    network->Configure("gate_fusion", !config.gate_fusion ? "auto" : *config.gate_fusion ? "true" : "false");
    if (config.keep_nonzero_singular_values)
        network->Configure("keep_nonzero_singular_values", *config.keep_nonzero_singular_values ? "true" : "false");
    else if (!config.native_options.count("keep_nonzero_singular_values"))
        network->RemoveConfiguration("keep_nonzero_singular_values");
    if (config.tensor_cut_statistics)
        network->Configure("tensor_cut_statistics", *config.tensor_cut_statistics ? "true" : "false");
    else if (!config.native_options.count("tensor_cut_statistics"))
        network->RemoveConfiguration("tensor_cut_statistics");
    if (config.mps_use_gram_split)
        network->Configure("mps_use_gram_split", *config.mps_use_gram_split ? "true" : "false");
    else if (!config.native_options.count("mps_use_gram_split"))
        network->RemoveConfiguration("mps_use_gram_split");
    if (config.mps_environment_cache_bytes)
        network->Configure("mps_environment_cache_bytes", std::to_string(*config.mps_environment_cache_bytes).c_str());
    else if (!config.native_options.count("mps_environment_cache_bytes"))
        network->RemoveConfiguration("mps_environment_cache_bytes");
    if (config.mpo_sparse_sampling)
        network->Configure("mpo_sparse_sampling", *config.mpo_sparse_sampling ? "true" : "false");
    else if (!config.native_options.count("mpo_sparse_sampling"))
        network->RemoveConfiguration("mpo_sparse_sampling");
    if (config.mps_prefix_sampling)
        network->Configure("mps_prefix_sampling", *config.mps_prefix_sampling ? "true" : "false");
    else if (!config.native_options.count("mps_prefix_sampling"))
        network->RemoveConfiguration("mps_prefix_sampling");
    if (config.mps_shot_major_sampling)
        network->Configure("mps_shot_major_sampling", *config.mps_shot_major_sampling ? "true" : "false");
    else if (!config.native_options.count("mps_shot_major_sampling"))
        network->RemoveConfiguration("mps_shot_major_sampling");
    if (config.jacobi_svd_limit)
        network->Configure("jacobi_svd_limit", std::to_string(*config.jacobi_svd_limit).c_str());
    else if (!config.native_options.count("jacobi_svd_limit"))
        network->RemoveConfiguration("jacobi_svd_limit");
    if (config.gpu_tile_qubits)
        network->Configure("gpu_tile_qubits", std::to_string(*config.gpu_tile_qubits).c_str());
    else if (!config.native_options.count("gpu_tile_qubits"))
        network->RemoveConfiguration("gpu_tile_qubits");
    if (config.tensor_pair_routing)
        network->Configure("tensor_pair_routing", config.tensor_pair_routing->c_str());
    else if (!config.native_options.count("tensor_pair_routing"))
        network->RemoveConfiguration("tensor_pair_routing");
    if (config.tensor_track_peak_bond)
        network->Configure("tensor_track_peak_bond", *config.tensor_track_peak_bond ? "true" : "false");
    else if (!config.native_options.count("tensor_track_peak_bond"))
        network->RemoveConfiguration("tensor_track_peak_bond");
    if (config.mps_stage_independent_gates)
        network->Configure("mps_stage_independent_gates", *config.mps_stage_independent_gates ? "true" : "false");
    else if (!config.native_options.count("mps_stage_independent_gates"))
        network->RemoveConfiguration("mps_stage_independent_gates");
    if (!config.native_options.count(Simulators::RoutingConfig::kFusionBranchRelease))
        network->RemoveConfiguration(Simulators::RoutingConfig::kFusionBranchRelease);
    network->SetOptimizeSimulator(!config.fixed_backend);
    network->Configure("counts_policy", config.counts_policy.c_str());
    network->Configure("terminal_channel_policy", config.terminal_channel_policy.c_str());
    network->GetController()->SetOptimizeCircuit(EffectiveOptimizeCircuit(config));
    if (!config.singular_value_threshold && !config.native_options.count("matrix_product_state_truncation_threshold") &&
        !config.native_options.count("matrix_product_operator_truncation_threshold"))
        network->RemoveConfiguration("matrix_product_state_truncation_threshold");
    // A handle that was configured before keeps its settings. An extended
    // stabilizer setting that this configuration leaves unset goes back to its
    // default (exact for QCSim, Aer's own for Aer), or the run would silently
    // keep the approximation of an earlier one. Only where the backend that
    // reads the setting may run: elsewhere a leftover value changes nothing.
    {
        namespace Settings = Simulators::ExtendedStabilizerConfig;
        const auto extended = Simulators::SimulationType::kExtendedStabilizer;
        const std::pair<const char *, bool> typed[] = {
            {Settings::kAmplitudeTolerance, config.extended_stabilizer_amplitude_tolerance.has_value()},
            {Settings::kMaxComponents, config.extended_stabilizer_max_components.has_value()},
            {Settings::kApproximationError, config.extended_stabilizer_approximation_error.has_value()},
            {Settings::kSamplingMethod, config.extended_stabilizer_sampling_method.has_value()},
            {Settings::kMetropolisMixingTime, config.extended_stabilizer_metropolis_mixing_time.has_value()},
            {Settings::kNormEstimationSamples, config.extended_stabilizer_norm_estimation_samples.has_value()},
            {Settings::kNormEstimationRepetitions, config.extended_stabilizer_norm_estimation_repetitions.has_value()}};
        const bool qcsim = config.MayRun(Simulators::SimulatorType::kQCSim, extended);
#ifndef NO_QISKIT_AER
        const bool aer = config.MayRun(Simulators::SimulatorType::kQiskitAer, extended);
#else
        const bool aer = false;
#endif
        for (const auto &[key, set] : typed)
            if (!set && !config.native_options.count(key) && (Settings::IsPruningKey(key) ? qcsim : aer))
                network->RemoveConfiguration(key);
    }
    for (const auto &[key, value] : config.native_options)
        if (key != "optimize_circuit" && key != Simulators::kMeasurementOrderOption)
            network->Configure(key.c_str(), value.c_str());
    // Reusing a network also restores automatic order when both forms are unset.
    network->Configure("measurement_order", UsesWrittenMeasurementOrder(config) ? "written" : "auto");
    if (config.mps_routing_strategy)
        network->Configure(Simulators::RoutingConfig::kStrategy, config.mps_routing_strategy->c_str());
    if (config.mps_routing_virtual_bonds)
        network->Configure(Simulators::RoutingConfig::kVirtualBonds, *config.mps_routing_virtual_bonds ? "true" : "false");
    if (config.mps_routing_truncation_weight)
    {
        std::ostringstream weight;
        weight << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.mps_routing_truncation_weight;
        network->Configure(Simulators::RoutingConfig::kTruncationWeight, weight.str().c_str());
    }
    if (config.trajectory_policy)
        network->Configure("trajectory_policy", config.trajectory_policy->c_str());
    if (config.trajectory_max_memory_mb)
        network->Configure("trajectory_max_memory_mb", std::to_string(*config.trajectory_max_memory_mb).c_str());
    if (config.max_simulators)
        network->SetMaxSimulators(*config.max_simulators);

    for (const auto &[key, value] : config.distributed_options)
        network->Configure(key.c_str(), value.c_str());
    if (config.simulator_type == Simulators::SimulatorType::kDistMpiGpuSim && !config.seed)
        network->Configure("seed", std::to_string(Simulators::GenerateRandomSeed(config.simulator_type, config.distributed_options)).c_str());
    if (config.gpu_device)
    {
        if (*config.gpu_device < 0)
            throw std::invalid_argument("gpu_device must be nonnegative");
        network->Configure("gpu_device", std::to_string(*config.gpu_device).c_str());
    }

    if (config.max_bond_dimension)
    {
        auto val = std::to_string(*config.max_bond_dimension);
        network->Configure("matrix_product_state_max_bond_dimension", val.c_str());
    }
    else if (config.simulator_type == Simulators::SimulatorType::kGpuSim &&
             (config.simulation_type == Simulators::SimulationType::kMatrixProductState ||
              config.simulation_type == Simulators::SimulationType::kMatrixProductOperator) &&
             !config.native_options.count("matrix_product_state_max_bond_dimension") &&
             !(config.simulation_type == Simulators::SimulationType::kMatrixProductOperator &&
               config.native_options.count("matrix_product_operator_max_bond_dimension")))
    {
        // Match GpuState and the GPU library before the network's initial-layout
        // planner runs. Explicit native options already applied above take priority.
        network->Configure("matrix_product_state_max_bond_dimension", "128");
    }
    if (config.singular_value_threshold)
    {
        std::ostringstream oss;
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.singular_value_threshold;
        auto val = oss.str();
        network->Configure("matrix_product_state_truncation_threshold", val.c_str());
    }
    if (config.truncation_mode)
    {
        network->Configure("matrix_product_state_truncation_mode", config.truncation_mode->c_str());
    }
    if (config.mpo_kraus_completeness_check)
        network->Configure("matrix_product_operator_kraus_completeness_check", config.mpo_kraus_completeness_check->c_str());
    if (config.mpo_restore_trace_after_truncation)
        network->Configure("matrix_product_operator_restore_trace_after_truncation", "true");
    if (config.mpo_hermitize_after_truncation)
        network->Configure("matrix_product_operator_hermitize_after_truncation", "true");
    for (const auto &[key, value] : TypedNativeOptions(config))
        network->Configure(key.c_str(), value.c_str());
    if (config.seed)
    {
        const auto value = std::to_string(*config.seed);
        network->Configure("seed", value.c_str());
    }

    // Disable MPS swap optimization if requested
    if (config.disable_optimized_swapping)
    {
        network->SetInitialQubitsMapOptimization(false);
        network->SetMPSOptimizeSwaps(false);
    }

    // Set the lookahead depth for swap optimization
    network->SetLookaheadDepth(config.lookahead_depth);

    // Create the configured backend. The desired simulator type is specified via
    // RemoveAllOptimizationSimulatorsAndAdd above.
    // PauliPropagator truncation settings are Configured before CreateSimulator;
    // the state replays its config map once the propagator exists, so they are
    // applied then. An omitted trim interval follows the effective deduplication
    // interval when thresholds are supplied. Explicit trim settings take precedence.
    if (config.pp_coefficient_threshold)
    {
        std::ostringstream oss;
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.pp_coefficient_threshold;
        network->Configure("pauli_propagator_coefficient_threshold", oss.str().c_str());
    }
    if (config.pp_max_pauli_weight)
    {
        network->Configure("pauli_propagator_pauli_weight_threshold", std::to_string(*config.pp_max_pauli_weight).c_str());
    }
    for (const auto &[value, key] :
         {std::pair{config.pp_workers, "pauli_propagator_workers"}, std::pair{config.pp_max_fused_gates, "pauli_propagator_max_fused_gates"},
          std::pair{config.pp_memory_limit_bytes, "pauli_propagator_memory_limit_bytes"},
          std::pair{config.pp_sampling_cache_nodes, "pauli_propagator_sampling_cache_nodes"}})
        if (value)
            network->Configure(key, std::to_string(*value).c_str());
    auto pp_gates_between_deduplications = config.pp_gates_between_deduplications;
    const auto native_deduplication = config.native_options.find("pauli_propagator_num_gates_between_deduplications");
    if (!pp_gates_between_deduplications && config.simulation_type == Simulators::SimulationType::kPauliPropagator &&
        native_deduplication == config.native_options.end())
        pp_gates_between_deduplications = kDefaultPpGatesBetweenDeduplications;
    if (pp_gates_between_deduplications)
        network->Configure("pauli_propagator_num_gates_between_deduplications", std::to_string(*pp_gates_between_deduplications).c_str());

    if (config.pp_gates_between_trims)
        network->Configure("pauli_propagator_steps_between_trims", std::to_string(*config.pp_gates_between_trims).c_str());
    else if (config.simulation_type == Simulators::SimulationType::kPauliPropagator && !config.native_options.count("pauli_propagator_steps_between_trims") &&
             (config.pp_coefficient_threshold || config.pp_max_pauli_weight || config.native_options.count("pauli_propagator_coefficient_threshold") ||
              config.native_options.count("pauli_propagator_pauli_weight_threshold")))
    {
        const auto interval = pp_gates_between_deduplications ? std::to_string(*pp_gates_between_deduplications) : native_deduplication->second;
        network->Configure("pauli_propagator_steps_between_trims", interval.c_str());
    }
    if (config.path_integral_threshold)
    {
        std::ostringstream oss;
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.path_integral_threshold;
        auto val = oss.str();
        network->Configure("path_integral_threshold", val.c_str());
    }
    if (config.extended_stabilizer_amplitude_tolerance)
    {
        std::ostringstream oss;
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.extended_stabilizer_amplitude_tolerance;
        network->Configure("extended_stabilizer_amplitude_tolerance", oss.str().c_str());
    }
    if (config.extended_stabilizer_max_components)
        network->Configure("extended_stabilizer_max_components", std::to_string(*config.extended_stabilizer_max_components).c_str());
    if (config.extended_stabilizer_approximation_error)
    {
        std::ostringstream oss;
        oss << std::setprecision(std::numeric_limits<double>::max_digits10) << *config.extended_stabilizer_approximation_error;
        network->Configure(Simulators::ExtendedStabilizerConfig::kApproximationError, oss.str().c_str());
    }
    if (config.extended_stabilizer_sampling_method)
        network->Configure(Simulators::ExtendedStabilizerConfig::kSamplingMethod, config.extended_stabilizer_sampling_method->c_str());
    for (const auto &[count, key] :
         {std::pair{config.extended_stabilizer_metropolis_mixing_time, Simulators::ExtendedStabilizerConfig::kMetropolisMixingTime},
          std::pair{config.extended_stabilizer_norm_estimation_samples, Simulators::ExtendedStabilizerConfig::kNormEstimationSamples},
          std::pair{config.extended_stabilizer_norm_estimation_repetitions, Simulators::ExtendedStabilizerConfig::kNormEstimationRepetitions}})
        if (count)
            network->Configure(key, std::to_string(*count).c_str());

    // A backend placeholder: the network executes on a register of its own.
    const size_t placeholderQubits = Network::INetwork<double>::kBackendPlaceholderQubits;

    // Distribution must be selected before circuit mapping: its configured
    // register and MPI control flow must not depend on the CPU optimizer.
    // Network execution runs on the whole network's register; a caller that
    // operates on the simulator itself gets exactly its own register.
    if (Simulators::IsDistributedGpuSimulator(config.simulator_type))
        network->CreateSimulator(config.simulator_type, config.simulation_type, allocationQubits);
    else if (config.fixed_backend)
        // The simulator records the fixed backend; it still validates that the
        // backend (and its GPU device) can be created.
        network->CreateSimulator(config.simulator_type, config.simulation_type, allocationQubits ? allocationQubits : placeholderQubits);
    else if (HasCandidateList(config))
    {
        // An explicit candidate list names every backend the request allows,
        // one or several, in order. Network execution selects among them on
        // the register it maps (INetwork::GetOptimizationCandidates): the
        // first listed candidate whose register fits, starting from the
        // network's simulator. So it only needs a placeholder of the first
        // listed candidate that can be constructed; probing the declared width
        // would reject a density matrix that holds the qubits a circuit uses.
        // A caller that operates on the simulator itself (allocationQubits)
        // gets the first listed candidate whose register of that width can be
        // allocated (a density matrix of 40 qubits yields to a listed MPO).
        // When none can be created, report that instead of running a
        // placeholder outside the list. (Without a list, a GPU mixed-state
        // request below keeps its CPU fallback.)
        const size_t width = allocationQubits ? allocationQubits : placeholderQubits;
        bool created = false;
        std::exception_ptr failure;
        for (const auto &[type, method] : config.optimization_candidates)
        {
            try
            {
                network->CreateSimulator(type, method, width);
            }
            catch (const std::exception &)
            {
                failure = std::current_exception();
                continue; // a failed allocation leaves an unusable simulator behind
            }
            const auto simulator = network->GetSimulator();
            if ((created = simulator && simulator->GetType() == type && simulator->GetSimulationType() == method))
                break;
        }
        if (!created)
        {
            if (failure)
                std::rethrow_exception(failure);
            throw std::runtime_error("No optimization candidate backend is available");
        }
    }
    else if (config.simulator_type == Simulators::SimulatorType::kGpuSim && (config.simulation_type == Simulators::SimulationType::kDensityMatrix ||
                                                                             config.simulation_type == Simulators::SimulationType::kMatrixProductOperator))
        // Automatic selection retains this CPU simulator when the GPU is absent.
        // MPO preserves mixed states and exact channels without a dense allocation.
        network->CreateSimulator(Simulators::SimulatorType::kQCSim, Simulators::SimulationType::kMatrixProductOperator);
    else
        network->CreateSimulator();

    // Verify the simulator was actually created (e.g. GPU library may fail)
    if (!network->GetSimulator())
    {
        return nullptr;
    }

    return network;
}

// The one backend that code creating its simulator explicitly (checkpoints,
// noisy fidelity) uses, so that noise policy, allocation and metadata agree:
// the requested pair, the sole candidate of an automatic list, or the first
// listed candidate whose register of `qubits` qubits can be allocated, as
// ConfigureNetwork chooses. The result is fixed to that backend. Several
// candidates are probed by allocating them in turn, each on a network of its
// own: `probed` receives the handle of the one that held the register,
// configured with the result and allocationQubits = max(1, qubits), or 0 when
// nothing was probed. The caller owns it, and should adopt it rather than
// allocate that register a second time.
inline SimulatorConfig ResolveCandidateBackend(const SimulatorConfig &config, size_t qubits, unsigned long &probed)
{
    probed = 0;
    if (!HasCandidateList(config))
        return config;
    auto resolved = config;
    resolved.fixed_backend = true;
    resolved.optimization_candidates.clear();
    if (config.optimization_candidates.size() == 1)
    {
        std::tie(resolved.simulator_type, resolved.simulation_type) = config.optimization_candidates.front();
        return resolved;
    }
    const size_t width = std::max<size_t>(1, qubits);
    if (width > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Circuit width exceeds the simulator limit");
    GetMaestroObjectWithMute();
    std::exception_ptr failure;
    for (const auto &[type, method] : config.optimization_candidates)
    {
        resolved.simulator_type = type;
        resolved.simulation_type = method;
        const auto handle = CreateSimpleSimulator(static_cast<int>(width));
        if (!handle)
            continue;
        bool usable = false;
        try
        {
            const auto network = ConfigureNetwork(handle, resolved, width);
            usable = network && network->GetSimulator();
        }
        catch (...)
        {
            failure = std::current_exception();
        }
        if (usable)
        {
            probed = handle;
            return resolved;
        }
        DestroySimpleSimulator(handle);
    }
    if (failure)
        std::rethrow_exception(failure);
    throw std::runtime_error("No optimization candidate can hold the register");
}

// The same, for callers whose registers differ from the probed one.
inline SimulatorConfig ResolveCandidateBackend(const SimulatorConfig &config, size_t qubits)
{
    unsigned long probed = 0;
    auto resolved = ResolveCandidateBackend(config, qubits, probed);
    if (probed)
        DestroySimpleSimulator(probed);
    return resolved;
}
} // namespace MaestroExecution
