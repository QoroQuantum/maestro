#include "core.h"
#include "Execution/Options.h"
#include "module.h"

namespace maestro_bindings
{

static void ValidateConfig(const SimulatorConfig &config)
{
    config.Validate();
    if (const auto *name = MaestroExecution::UnsupportedTuningOption(config))
        throw std::invalid_argument(std::string("Option is unsupported by selected backend/method: ") + name);
}

template <typename T> struct IsOptional : std::false_type
{
};

template <typename T> struct IsOptional<std::optional<T>> : std::true_type
{
};

template <bool Convert, typename T> constexpr auto SetterArg()
{
    constexpr auto value = [] {
        if constexpr (IsOptional<T>::value)
            return nb::arg("value").none();
        else
            return nb::arg("value");
    }();
    if constexpr (Convert)
        return value;
    else
        return value.noconvert();
}

// A property whose setter validates the whole config before committing, so an
// invalid value leaves the config unchanged.
template <bool Convert = true, typename T> void BindConfigField(nb::class_<SimulatorConfig> &cls, const char *name, T SimulatorConfig::*member, const char *doc)
{
    cls.def_prop_rw(
        name, [member](const SimulatorConfig &c) -> T { return c.*member; },
        [member](SimulatorConfig &c, T value) {
            SimulatorConfig next = c;
            next.*member = std::move(value);
            ValidateConfig(next);
            c = std::move(next);
        },
        nb::for_setter(SetterArg<Convert, T>()), doc);
}

// Constructor keywords and __repr__ order.
const char *const kConfigFields[] = {
    "simulator_type",
    "simulation_type",
    "max_bond_dimension",
    "singular_value_threshold",
    "truncation_mode",
    "precision",
    "seed",
    "gpu_device",
    "distributed_options",
    "disable_optimized_swapping",
    "lookahead_depth",
    "mps_sampling",
    "mps_svd_solver",
    "mpo_svd_solver",
    "tensor_network_svd_solver",
    "mpo_kraus_completeness_check",
    "mpo_restore_trace_after_truncation",
    "mpo_hermitize_after_truncation",
    "pp_coefficient_threshold",
    "pp_max_pauli_weight",
    "pp_gates_between_trims",
    "pp_gates_between_deduplications",
    "pp_workers",
    "pp_max_fused_gates",
    "pp_memory_limit_bytes",
    "pp_sampling_cache_nodes",
    "path_integral_threshold",
    "extended_stabilizer_amplitude_tolerance",
    "extended_stabilizer_max_components",
    "extended_stabilizer_approximation_error",
    "extended_stabilizer_sampling_method",
    "extended_stabilizer_metropolis_mixing_time",
    "extended_stabilizer_norm_estimation_samples",
    "extended_stabilizer_norm_estimation_repetitions",
    "gate_fusion",
    "mps_fusion_branch_release",
    "enable_causal_cone_reduction",
    "enable_observable_clustering",
    "max_cluster_qubits",
    "min_cluster_qubits",
    "observable_error_tolerance",
    "enable_sampling_reduction",
    "allow_reset_marginalization",
    "auto_reduce",
    "trajectory_policy",
    "trajectory_max_memory_mb",
    "max_simulators",
    "counts_policy",
    "mps_routing_virtual_bonds",
    "mps_routing_truncation_weight",
    "mps_routing_strategy",
    "fixed_backend",
    "optimization_candidates",
    "terminal_channel_policy",
    "measurement_order",
    "optimize_circuit",
    "keep_nonzero_singular_values",
    "tensor_cut_statistics",
    "mps_use_gram_split",
    "mps_environment_cache_bytes",
    "mpo_sparse_sampling",
    "mps_prefix_sampling",
    "mps_shot_major_sampling",
    "jacobi_svd_limit",
    "gpu_tile_qubits",
    "tensor_pair_routing",
    "tensor_track_peak_bond",
    "mps_stage_independent_gates",
};

void bind_config(nb::module_ &m)
{
    // --- Enums (must be registered before SimulatorConfig) ---
    nb::enum_<Simulators::SimulatorType>(m, "SimulatorType", nb::is_arithmetic())
        .value("QCSim", Simulators::SimulatorType::kQCSim)
#ifndef NO_QISKIT_AER
        .value("QiskitAer", Simulators::SimulatorType::kQiskitAer)
        .value("CompositeQiskitAer", Simulators::SimulatorType::kCompositeQiskitAer)
#endif
        .value("CompositeQCSim", Simulators::SimulatorType::kCompositeQCSim)
        .value("Gpu", Simulators::SimulatorType::kGpuSim)
        .value("DistributedGpu", Simulators::SimulatorType::kDistGpuSim)
        .value("DistributedMpiGpu", Simulators::SimulatorType::kDistMpiGpuSim)
        .value("QuestSim", Simulators::SimulatorType::kQuestSim)
        .export_values();

    nb::enum_<Simulators::SimulationType>(m, "SimulationType", nb::is_arithmetic())
        .value("Statevector", Simulators::SimulationType::kStatevector)
        .value("MatrixProductState", Simulators::SimulationType::kMatrixProductState)
        .value("Stabilizer", Simulators::SimulationType::kStabilizer)
        .value("TensorNetwork", Simulators::SimulationType::kTensorNetwork)
        .value("PauliPropagator", Simulators::SimulationType::kPauliPropagator)
        .value("ExtendedStabilizer", Simulators::SimulationType::kExtendedStabilizer)
        .value("PathIntegral", Simulators::SimulationType::kPathIntegral)
        .value("DensityMatrix", Simulators::SimulationType::kDensityMatrix)
        .value("MatrixProductOperator", Simulators::SimulationType::kMatrixProductOperator)
        .export_values();

    // --- SimulatorConfig ---
    const SimulatorConfig defaults;
    auto config_class = nb::class_<SimulatorConfig>(m, "SimulatorConfig",
                                                    "Configuration for the quantum simulator backend. Create once and "
                                                    "reuse across execute/estimate/statevector calls. Every field is a "
                                                    "keyword argument of the constructor.");
    config_class.def(
        "__init__",
        [](SimulatorConfig *self, Simulators::SimulatorType simulator_type, Simulators::SimulationType simulation_type,
           std::optional<size_t> max_bond_dimension, std::optional<double> singular_value_threshold, std::optional<std::string> truncation_mode,
           std::optional<std::string> precision, std::optional<uint64_t> seed, std::optional<int> gpu_device,
           std::unordered_map<std::string, std::string> distributed_options, bool disable_optimized_swapping, int lookahead_depth, std::string mps_sampling,
           std::optional<std::string> mps_svd_solver, std::optional<std::string> mpo_svd_solver, std::optional<std::string> tensor_network_svd_solver,
           std::optional<std::string> mpo_kraus_completeness_check, bool mpo_restore_trace_after_truncation, bool mpo_hermitize_after_truncation,
           std::optional<double> pp_coefficient_threshold, std::optional<size_t> pp_max_pauli_weight, std::optional<int> pp_gates_between_trims,
           std::optional<int> pp_gates_between_deduplications, std::optional<uint64_t> pp_workers, std::optional<uint64_t> pp_max_fused_gates,
           std::optional<uint64_t> pp_memory_limit_bytes, std::optional<uint64_t> pp_sampling_cache_nodes, std::optional<double> path_integral_threshold,
           std::optional<double> extended_stabilizer_amplitude_tolerance, std::optional<uint64_t> extended_stabilizer_max_components,
           std::optional<double> extended_stabilizer_approximation_error, std::optional<std::string> extended_stabilizer_sampling_method,
           std::optional<uint64_t> extended_stabilizer_metropolis_mixing_time, std::optional<uint64_t> extended_stabilizer_norm_estimation_samples,
           std::optional<uint64_t> extended_stabilizer_norm_estimation_repetitions, std::optional<bool> gate_fusion, bool enable_causal_cone_reduction,
           bool enable_observable_clustering, std::optional<size_t> max_cluster_qubits, bool auto_reduce, std::optional<std::string> trajectory_policy,
           std::optional<size_t> trajectory_max_memory_mb, std::optional<size_t> max_simulators, std::optional<bool> mps_routing_virtual_bonds,
           std::optional<double> mps_routing_truncation_weight, std::optional<std::string> mps_routing_strategy, std::optional<size_t> min_cluster_qubits,
           std::optional<double> observable_error_tolerance, bool enable_sampling_reduction, bool allow_reset_marginalization, std::string counts_policy,
           bool fixed_backend, std::vector<std::pair<Simulators::SimulatorType, Simulators::SimulationType>> optimization_candidates,
           std::string terminal_channel_policy, std::string measurement_order, bool optimize_circuit, bool mps_fusion_branch_release,
           std::optional<bool> keep_nonzero_singular_values,
           std::optional<bool> tensor_cut_statistics,
           std::optional<bool> mps_use_gram_split,
           std::optional<uint64_t> mps_environment_cache_bytes,
           std::optional<bool> mpo_sparse_sampling,
           std::optional<bool> mps_prefix_sampling,
           std::optional<bool> mps_shot_major_sampling,
           std::optional<int> jacobi_svd_limit,
           std::optional<int> gpu_tile_qubits,
           std::optional<std::string> tensor_pair_routing,
           std::optional<bool> tensor_track_peak_bond,
           std::optional<bool> mps_stage_independent_gates) {
            SimulatorConfig config;
            config.simulator_type = simulator_type;
            config.simulation_type = simulation_type;
            config.fixed_backend = fixed_backend;
            config.optimization_candidates = std::move(optimization_candidates);
            config.max_bond_dimension = max_bond_dimension;
            config.singular_value_threshold = singular_value_threshold;
            config.truncation_mode = std::move(truncation_mode);
            config.precision = std::move(precision);
            config.seed = seed;
            config.gpu_device = gpu_device;
            config.distributed_options = std::move(distributed_options);
            config.disable_optimized_swapping = disable_optimized_swapping;
            config.lookahead_depth = lookahead_depth;
            config.mps_sampling = std::move(mps_sampling);
            config.mps_svd_solver = std::move(mps_svd_solver);
            config.mpo_svd_solver = std::move(mpo_svd_solver);
            config.tensor_network_svd_solver = std::move(tensor_network_svd_solver);
            config.mpo_kraus_completeness_check = std::move(mpo_kraus_completeness_check);
            config.mpo_restore_trace_after_truncation = mpo_restore_trace_after_truncation;
            config.mpo_hermitize_after_truncation = mpo_hermitize_after_truncation;
            config.pp_coefficient_threshold = pp_coefficient_threshold;
            config.pp_max_pauli_weight = pp_max_pauli_weight;
            config.pp_gates_between_trims = pp_gates_between_trims;
            config.pp_gates_between_deduplications = pp_gates_between_deduplications;
            config.pp_workers = pp_workers;
            config.pp_max_fused_gates = pp_max_fused_gates;
            config.pp_memory_limit_bytes = pp_memory_limit_bytes;
            config.pp_sampling_cache_nodes = pp_sampling_cache_nodes;
            config.path_integral_threshold = path_integral_threshold;
            config.extended_stabilizer_amplitude_tolerance = extended_stabilizer_amplitude_tolerance;
            config.extended_stabilizer_max_components = extended_stabilizer_max_components;
            config.extended_stabilizer_approximation_error = extended_stabilizer_approximation_error;
            config.extended_stabilizer_sampling_method = std::move(extended_stabilizer_sampling_method);
            config.extended_stabilizer_metropolis_mixing_time = extended_stabilizer_metropolis_mixing_time;
            config.extended_stabilizer_norm_estimation_samples = extended_stabilizer_norm_estimation_samples;
            config.extended_stabilizer_norm_estimation_repetitions = extended_stabilizer_norm_estimation_repetitions;
            config.gate_fusion = gate_fusion;
            config.keep_nonzero_singular_values = keep_nonzero_singular_values;
            config.tensor_cut_statistics = tensor_cut_statistics;
            config.mps_use_gram_split = mps_use_gram_split;
            config.mps_environment_cache_bytes = mps_environment_cache_bytes;
            config.mpo_sparse_sampling = mpo_sparse_sampling;
            config.mps_prefix_sampling = mps_prefix_sampling;
            config.mps_shot_major_sampling = mps_shot_major_sampling;
            config.jacobi_svd_limit = jacobi_svd_limit;
            config.gpu_tile_qubits = gpu_tile_qubits;
            config.tensor_pair_routing = tensor_pair_routing;
            config.tensor_track_peak_bond = tensor_track_peak_bond;
            config.mps_stage_independent_gates = mps_stage_independent_gates;
            config.SetMpsFusionBranchRelease(mps_fusion_branch_release);
            config.enable_causal_cone_reduction = enable_causal_cone_reduction;
            config.enable_observable_clustering = enable_observable_clustering;
            config.max_cluster_qubits = max_cluster_qubits;
            config.min_cluster_qubits = min_cluster_qubits;
            config.observable_error_tolerance = observable_error_tolerance;
            config.enable_sampling_reduction = enable_sampling_reduction;
            config.allow_reset_marginalization = allow_reset_marginalization;
            config.auto_reduce = auto_reduce;
            config.trajectory_policy = std::move(trajectory_policy);
            config.trajectory_max_memory_mb = trajectory_max_memory_mb;
            config.max_simulators = max_simulators;
            config.counts_policy = std::move(counts_policy);
            config.terminal_channel_policy = std::move(terminal_channel_policy);
            config.measurement_order = std::move(measurement_order);
            config.optimize_circuit = optimize_circuit;
            config.mps_routing_virtual_bonds = mps_routing_virtual_bonds;
            config.mps_routing_truncation_weight = mps_routing_truncation_weight;
            config.mps_routing_strategy = std::move(mps_routing_strategy);
            ValidateConfig(config);
            new (self) SimulatorConfig(std::move(config));
        },
        nb::kw_only(), "simulator_type"_a = defaults.simulator_type, "simulation_type"_a = defaults.simulation_type, "max_bond_dimension"_a = nb::none(),
        "singular_value_threshold"_a = nb::none(), "truncation_mode"_a = nb::none(), "precision"_a = nb::none(), "seed"_a = nb::none(),
        "gpu_device"_a = nb::none(), "distributed_options"_a = defaults.distributed_options,
        "disable_optimized_swapping"_a = defaults.disable_optimized_swapping, "lookahead_depth"_a = defaults.lookahead_depth,
        "mps_sampling"_a = defaults.mps_sampling, "mps_svd_solver"_a = nb::none(), "mpo_svd_solver"_a = nb::none(), "tensor_network_svd_solver"_a = nb::none(),
        "mpo_kraus_completeness_check"_a = nb::none(), "mpo_restore_trace_after_truncation"_a = defaults.mpo_restore_trace_after_truncation,
        "mpo_hermitize_after_truncation"_a = defaults.mpo_hermitize_after_truncation, "pp_coefficient_threshold"_a = nb::none(),
        "pp_max_pauli_weight"_a = nb::none(), "pp_gates_between_trims"_a = nb::none(), "pp_gates_between_deduplications"_a = nb::none(),
        "pp_workers"_a.noconvert() = nb::none(), "pp_max_fused_gates"_a.noconvert() = nb::none(), "pp_memory_limit_bytes"_a.noconvert() = nb::none(),
        "pp_sampling_cache_nodes"_a.noconvert() = nb::none(), "path_integral_threshold"_a = nb::none(),
        "extended_stabilizer_amplitude_tolerance"_a = nb::none(), "extended_stabilizer_max_components"_a.noconvert() = nb::none(),
        "extended_stabilizer_approximation_error"_a = nb::none(), "extended_stabilizer_sampling_method"_a = nb::none(),
        "extended_stabilizer_metropolis_mixing_time"_a.noconvert() = nb::none(), "extended_stabilizer_norm_estimation_samples"_a.noconvert() = nb::none(),
        "extended_stabilizer_norm_estimation_repetitions"_a.noconvert() = nb::none(), "gate_fusion"_a = nb::none(),
        "enable_causal_cone_reduction"_a = defaults.enable_causal_cone_reduction, "enable_observable_clustering"_a = defaults.enable_observable_clustering,
        "max_cluster_qubits"_a.noconvert() = nb::none(), "auto_reduce"_a = defaults.auto_reduce, "trajectory_policy"_a = nb::none(),
        "trajectory_max_memory_mb"_a.noconvert() = nb::none(), "max_simulators"_a.noconvert() = nb::none(), "mps_routing_virtual_bonds"_a = nb::none(),
        "mps_routing_truncation_weight"_a = nb::none(), "mps_routing_strategy"_a = nb::none(), "min_cluster_qubits"_a.noconvert() = nb::none(),
        "observable_error_tolerance"_a = nb::none(), "enable_sampling_reduction"_a = defaults.enable_sampling_reduction,
        "allow_reset_marginalization"_a = defaults.allow_reset_marginalization, "counts_policy"_a = defaults.counts_policy,
        "fixed_backend"_a = defaults.fixed_backend, "optimization_candidates"_a = defaults.optimization_candidates,
        "terminal_channel_policy"_a = defaults.terminal_channel_policy, "measurement_order"_a = "auto",
        "optimize_circuit"_a.noconvert() = defaults.optimize_circuit, "mps_fusion_branch_release"_a.noconvert() = false,
        "keep_nonzero_singular_values"_a.noconvert() = nb::none(),
        "tensor_cut_statistics"_a.noconvert() = nb::none(),
        "mps_use_gram_split"_a.noconvert() = nb::none(),
        "mps_environment_cache_bytes"_a.noconvert() = nb::none(),
        "mpo_sparse_sampling"_a.noconvert() = nb::none(),
        "mps_prefix_sampling"_a.noconvert() = nb::none(),
        "mps_shot_major_sampling"_a.noconvert() = nb::none(),
        "jacobi_svd_limit"_a.noconvert() = nb::none(),
        "gpu_tile_qubits"_a.noconvert() = nb::none(),
        "tensor_pair_routing"_a.noconvert() = nb::none(),
        "tensor_track_peak_bond"_a.noconvert() = nb::none(),
        "mps_stage_independent_gates"_a.noconvert() = nb::none());

    config_class.def_prop_rw(
        "mps_fusion_branch_release", &SimulatorConfig::MpsFusionBranchRelease,
        [](SimulatorConfig &config, bool enabled) {
            auto next = config;
            next.SetMpsFusionBranchRelease(enabled);
            ValidateConfig(next);
            config = std::move(next);
        },
        nb::for_setter(SetterArg<false, bool>()), "Allow QCSim and GPU MPS/MPO fusion to release completed chain branches early. Requires gate fusion.");

    BindConfigField(config_class, "optimization_candidates", &SimulatorConfig::optimization_candidates,
                    "With fixed_backend=False, the (SimulatorType, SimulationType) pairs automatic selection may choose from, "
                    "replacing simulator_type/simulation_type. Without a cost model the first listed candidate that can hold the "
                    "register runs; a Clifford circuit moves to a stabilizer only as a listed pair, and a list none of whose "
                    "candidates can be created raises instead of running another backend. Exact noise channels are used only "
                    "when every candidate applies them (density matrix, MPO). Empty (the default) keeps the requested pair. "
                    "Distributed GPU backends cannot be candidates.");

    BindConfigField(config_class, "fixed_backend", &SimulatorConfig::fixed_backend,
                    "Require the selected simulator and method; disable automatic backend replacement, including reference-frame sampling.");

    BindConfigField(config_class, "counts_policy", &SimulatorConfig::counts_policy,
                    "'auto' allows eligible adaptive terminal counts, frames and direct trajectories with or without a seed. "
                    "'legacy' uses the ordinary sampler, 'frame_v1' enables frame counts, and 'multinomial_v1' selects adaptive terminal counts. "
                    "The same request, seed and configuration reproduce the histogram within one Maestro version; sequences may change between versions.");

    BindConfigField(config_class, "allow_reset_marginalization", &SimulatorConfig::allow_reset_marginalization,
                    "Allow ensemble-equivalent reset marginalization; individual trajectories can change.");

    BindConfigField(config_class, "terminal_channel_policy", &SimulatorConfig::terminal_channel_policy,
                    "'auto' averages eligible final statevector channels for estimates and samples eligible final populations for counts and shot rows. "
                    "'trajectories' samples the channel branches during circuit execution.");
    config_class.def_prop_rw(
        "measurement_order", [](const SimulatorConfig &config) { return MaestroExecution::UsesWrittenMeasurementOrder(config) ? "written" : "auto"; },
        [](SimulatorConfig &config, const std::string &order) {
            Simulators::IsWrittenMeasurementOrder(order);
            config.measurement_order = order;
        },
        "Shot scheduling on every backend. 'auto' uses the backend's usual scheduler. 'written' keeps measurements before later operations "
        "and allows bulk sampling of terminal measurements.");
    BindConfigField<false>(
        config_class, "optimize_circuit", &SimulatorConfig::optimize_circuit,
        "Simplify gates before execution, including cancelling adjacent inverse gates. Defaults to True. Gate fusion is controlled separately.");
    BindConfigField(config_class, "enable_sampling_reduction", &SimulatorConfig::enable_sampling_reduction,
                    "Opt into exact independent sampling of disjoint measurement cones; repeated seeded requests remain reproducible.");
    BindConfigField(config_class, "observable_error_tolerance", &SimulatorConfig::observable_error_tolerance,
                    "Opt-in absolute expectation error budget for bounded backward evaluation of exact noisy channels.");
    BindConfigField<false>(config_class, "min_cluster_qubits", &SimulatorConfig::min_cluster_qubits,
                           "Optionally batch disjoint small cones up to this width, within the maximum budget.");
    BindConfigField(config_class, "mps_routing_strategy", &SimulatorConfig::mps_routing_strategy,
                    "CPU MPS/MPO automatic routing: 'legacy' (default) or opt-in 'combined'. Explicit lookahead overrides this selection.");
    BindConfigField(config_class, "mps_routing_virtual_bonds", &SimulatorConfig::mps_routing_virtual_bonds,
                    "Opt into bounded virtual-bond routing on QCSim/GPU MPS and MPO; defaults to disabled.");
    BindConfigField(config_class, "mps_routing_truncation_weight", &SimulatorConfig::mps_routing_truncation_weight,
                    "Nonnegative overflow penalty relative to capped runtime cost. Default 1; zero charges runtime alone.");

    BindConfigField(config_class, "trajectory_policy", &SimulatorConfig::trajectory_policy,
                    "QCSim dynamic circuits: 'block_v1' schedules fixed logical blocks; 'shot_v1' "
                    "distributes individual shots with streams independent of worker count. The "
                    "policies can give different seeded sequences. None uses 'shot_v1' on supported "
                    "QCSim statevector, density-matrix, path-integral, stabilizer, extended-stabilizer, "
                    "MPS and MPO trajectories. Terminal sampling is unaffected.");
    BindConfigField<false>(config_class, "trajectory_max_memory_mb", &SimulatorConfig::trajectory_max_memory_mb,
                           "Positive MiB soft budget for concurrent trajectory work on QCSim and the CPU "
                           "Qiskit Aer statevector and MPS: dense, stabilizer and bounded MPS/MPO trajectory "
                           "shots, parallel noise realizations (executions, estimates and fidelities) and "
                           "checkpoint suffixes. None uses 1024 MiB, or half the machine's memory on the CPU "
                           "Aer statevector and MPS. An Aer MPS without a bond limit uses one worker under an "
                           "explicit budget and is unlimited without one. At least one worker always runs.");
    BindConfigField<false>(config_class, "max_simulators", &SimulatorConfig::max_simulators,
                           "Maximum concurrent simulators, from 1 to 1024. None keeps the network "
                           "default; CPU and trajectory memory budgets may reduce concurrency.");

    BindConfigField(config_class, "gate_fusion", &SimulatorConfig::gate_fusion,
                    "Fuse compatible gates on supported backends. None (the "
                    "default) uses each backend's default: on, except for CPU "
                    "statevectors below 11 qubits and CPU density matrices "
                    "below 5, where fusion costs more than it saves. True or "
                    "False force it. Truncated MPS/MPO results can change.");
    BindConfigField(config_class, "simulator_type", &SimulatorConfig::simulator_type, "Simulator backend, a SimulatorType.");
    BindConfigField(config_class, "simulation_type", &SimulatorConfig::simulation_type, "Simulation method, a SimulationType.");
    BindConfigField(config_class, "max_bond_dimension", &SimulatorConfig::max_bond_dimension,
                    "Largest bond dimension kept when truncating MPS, MPO and GPU "
                    "tensor-network states. None uses the backend default (128 for GPU MPS "
                    "and MPO).");
    BindConfigField(config_class, "singular_value_threshold", &SimulatorConfig::singular_value_threshold,
                    "SVD truncation threshold for MPS, MPO and GPU tensor-network states, "
                    "read according to truncation_mode. Under 'relative_max' it is a ratio "
                    "of singular values; under 'discarded_weight' it bounds the discarded "
                    "normalised squared weight, so the same number truncates much harder "
                    "(1e-8 drops singular values up to about 1e-4 of the spectrum's norm). "
                    "None uses the backend default (1e-15 for QCSim MPS and MPO). "
                    "An explicit value, including zero, replaces that default.");
    BindConfigField(config_class, "truncation_mode", &SimulatorConfig::truncation_mode,
                    "'relative_max' drops singular values below singular_value_threshold "
                    "times the largest; 'discarded_weight' (the default on every backend) "
                    "drops the smallest until their cumulative normalised squared weight "
                    "reaches the threshold. Only QCSim and the GPU "
                    "backend support 'relative_max'; Aer raises if it is requested.");
    BindConfigField(config_class, "precision", &SimulatorConfig::precision,
                    "'single' or 'double' floating point for Qiskit Aer and the GPU "
                    "simulators. None keeps each backend's default. Other backends ignore "
                    "it; QCSim always computes in double precision.");
    BindConfigField(config_class, "seed", &SimulatorConfig::seed,
                    "Seed for simulation randomness: measurement, readout and reset. The "
                    "noisy functions also seed their injected noise from its low 32 bits "
                    "when their noise_seed is unset. None seeds from system entropy.");
    BindConfigField(config_class, "gpu_device", &SimulatorConfig::gpu_device, "CUDA-visible device ordinal, or None to use the default.");
    BindConfigField(config_class, "distributed_options", &SimulatorConfig::distributed_options,
                    "Distribution settings passed to Configure before allocation. Keys "
                    "start with ``distributed_`` or ``mpi_``. Defaults: first global qubits, "
                    "automatic Ex execution, visible GPUs. MPI calls must match across "
                    "ranks; mpi_communicator is mpi4py Comm.py2f().");
    BindConfigField(config_class, "disable_optimized_swapping", &SimulatorConfig::disable_optimized_swapping,
                    "Turn off swap-cost optimisation and the initial qubit-map "
                    "optimisation.");
    BindConfigField(config_class, "lookahead_depth", &SimulatorConfig::lookahead_depth,
                    "Lookahead depth for swap optimisation; -1 uses Maestro's "
                    "default.");
    BindConfigField(config_class, "mps_sampling", &SimulatorConfig::mps_sampling,
                    "How QCSim and Aer MPS simulations sample shots; the GPU MPS simulator "
                    "ignores it. 'probabilities' (the default) samples without collapsing "
                    "the state; 'apply_measure' measures, collapses and restores it for "
                    "every shot. Both draw from the same distribution, but consume the "
                    "random stream differently, so one seed gives different counts.");
    BindConfigField<false>(config_class, "keep_nonzero_singular_values", &SimulatorConfig::keep_nonzero_singular_values, "Keep nonzero singular values when selecting numerical rank on native MPS and MPO. Caps and cutoffs still apply.");
    BindConfigField<false>(config_class, "tensor_cut_statistics", &SimulatorConfig::tensor_cut_statistics, "Collect aggregate split statistics on native MPS and MPO. This can disable optimized splits.");
    BindConfigField<false>(config_class, "mps_use_gram_split", &SimulatorConfig::mps_use_gram_split, "Allow guarded Gram splits at saturated MPS bonds. GPU requires FP64 and automatic solver selection.");
    BindConfigField<false>(config_class, "mps_environment_cache_bytes", &SimulatorConfig::mps_environment_cache_bytes, "Native MPS environment cache budget in bytes. Zero disables persistent checkpoints.");
    BindConfigField<false>(config_class, "mpo_sparse_sampling", &SimulatorConfig::mpo_sparse_sampling, "Allow QCSim to choose sparse MPO sampling.");
    BindConfigField<false>(config_class, "mps_prefix_sampling", &SimulatorConfig::mps_prefix_sampling, "Use shared-prefix sampling on GPU MPS.");
    BindConfigField<false>(config_class, "mps_shot_major_sampling", &SimulatorConfig::mps_shot_major_sampling, "Generate GPU MPS sampling draws in shot-major order.");
    BindConfigField<false>(config_class, "jacobi_svd_limit", &SimulatorConfig::jacobi_svd_limit, "GPU MPS and MPO Jacobi size limit from -1 to 256. Use -1 for automatic selection or 0 to disable.");
    BindConfigField<false>(config_class, "gpu_tile_qubits", &SimulatorConfig::gpu_tile_qubits, "GPU statevector and density matrix tile threshold. None disables tiling for double-precision statevector and uses plugin defaults elsewhere. Use -1 for the plugin default, 0 to disable, or a positive minimum register width.");
    BindConfigField<false>(config_class, "tensor_pair_routing", &SimulatorConfig::tensor_pair_routing, "Native pair routing policy. Choose minimum_bond, bond_cost or cap_aware. Maestro meeting callbacks retain priority.");
    BindConfigField<false>(config_class, "tensor_track_peak_bond", &SimulatorConfig::tensor_track_peak_bond, "Track the historical peak bond on native MPS and MPO. Disabling tracking omits the peak report and allows callback-free execution.");
    BindConfigField<false>(config_class, "mps_stage_independent_gates", &SimulatorConfig::mps_stage_independent_gates, "Stage independent adjacent pairs on QCSim MPS when gate fusion is enabled and peak tracking is disabled.");
    BindConfigField(config_class, "mps_svd_solver", &SimulatorConfig::mps_svd_solver,
                    "GPU SVD solver for MPS truncation: 'gesvd', 'gesvdj' (Jacobi), "
                    "'gesvdp' (polar) or 'gesvdr' (randomised). None keeps the GPU "
                    "library's default.");
    BindConfigField(config_class, "mpo_svd_solver", &SimulatorConfig::mpo_svd_solver,
                    "GPU SVD solver for MPO truncation; the choices of "
                    "mps_svd_solver.");
    BindConfigField(config_class, "tensor_network_svd_solver", &SimulatorConfig::tensor_network_svd_solver,
                    "GPU SVD solver for tensor-network truncation; the choices "
                    "of mps_svd_solver.");
    BindConfigField(config_class, "mpo_kraus_completeness_check", &SimulatorConfig::mpo_kraus_completeness_check,
                    "How the MPO simulator treats Kraus operators that do not sum to the "
                    "identity: 'ignore', 'warn' or 'strict' (raise). None uses the "
                    "default.");
    BindConfigField(config_class, "mpo_restore_trace_after_truncation", &SimulatorConfig::mpo_restore_trace_after_truncation,
                    "Rescale the MPO (CPU or GPU) to unit trace after each truncation.");
    BindConfigField(config_class, "mpo_hermitize_after_truncation", &SimulatorConfig::mpo_hermitize_after_truncation,
                    "Make the MPO (CPU or GPU) Hermitian again after each truncation.");
    BindConfigField(config_class, "pp_coefficient_threshold", &SimulatorConfig::pp_coefficient_threshold,
                    "Pauli propagation: truncation passes drop strings whose ``|coefficient|`` "
                    "is at most this value.");
    BindConfigField(config_class, "pp_max_pauli_weight", &SimulatorConfig::pp_max_pauli_weight,
                    "Pauli propagation: truncation passes drop strings acting on more "
                    "qubits than this; a value at or above the qubit count keeps them all.");
    BindConfigField(config_class, "pp_gates_between_trims", &SimulatorConfig::pp_gates_between_trims,
                    "Pauli propagation: apply both thresholds every this many operations, "
                    "counting each primitive operation a gate decomposes into. Must be "
                    "positive.");
    BindConfigField(config_class, "pp_gates_between_deduplications", &SimulatorConfig::pp_gates_between_deduplications,
                    "Pauli propagation: every this many operations, merge repeated strings "
                    "and then apply both thresholds; takes precedence over a trim due on "
                    "the same operation. Must be positive. Unset, PauliPropagator "
                    "simulations use 10.");
    BindConfigField<false>(config_class, "pp_workers", &SimulatorConfig::pp_workers,
                           "Pauli propagation workers. On the GPU PauliPropagator, estimates "
                           "parallelise independent observables across this many workers, each on "
                           "its own CUDA stream, from 1 to 64; the workers share the memory budget, "
                           "and memory pressure lowers concurrency. The CPU PauliPropagator uses this "
                           "many threads, from 0 to 1024, where 0 picks a count from the hardware. "
                           "The best count depends on the workload (the number of observables and "
                           "the work per observable): more workers can add overhead on small "
                           "batches, so measure before raising it. None uses the backend default, "
                           "one worker on the GPU.");
    BindConfigField<false>(config_class, "pp_max_fused_gates", &SimulatorConfig::pp_max_fused_gates,
                           "GPU Pauli propagation: the most gates fused into one block, from 1 to "
                           "256; 1 disables fusion. None uses 64.");
    BindConfigField<false>(config_class, "pp_memory_limit_bytes", &SimulatorConfig::pp_memory_limit_bytes,
                           "GPU Pauli propagation: the device memory budget in bytes within which "
                           "buffers grow. Must be positive. None uses 90% of available device "
                           "memory. A budget is a limit, not a reservation against other GPU users.");
    BindConfigField<false>(config_class, "pp_sampling_cache_nodes", &SimulatorConfig::pp_sampling_cache_nodes,
                           "Pauli propagation: the most nodes kept in the shot-sampling cache; 0 "
                           "disables caching. None uses the backend default (8192 on the GPU).");
    BindConfigField(config_class, "extended_stabilizer_amplitude_tolerance", &SimulatorConfig::extended_stabilizer_amplitude_tolerance,
                    "QCSim ExtendedStabilizer: after each non-Clifford gate and measurement, drop the components "
                    "whose amplitude is at most this fraction of the state's norm, in [0, 1). None (with "
                    "extended_stabilizer_max_components None) runs exactly. Pruned runs keep scalar trajectories, "
                    "not batched extended frames.");
    BindConfigField<false>(config_class, "extended_stabilizer_max_components", &SimulatorConfig::extended_stabilizer_max_components,
                           "QCSim ExtendedStabilizer: keep at most this many of the largest components after each "
                           "non-Clifford gate and measurement. Must be positive; None sets no cap.");
    BindConfigField(config_class, "extended_stabilizer_approximation_error", &SimulatorConfig::extended_stabilizer_approximation_error,
                    "Qiskit Aer ExtendedStabilizer: the error bound of Aer's stabilizer-rank decomposition, in (0, 1]. "
                    "Aer samples about extent / error**2 terms, so a smaller error costs more time and memory. None "
                    "keeps Aer's default, 0.05. Aer has no exact mode on a non-Clifford circuit. The QCSim "
                    "ExtendedStabilizer ignores Aer's settings and Aer ignores QCSim's, so a configuration that may "
                    "run the other backend's ExtendedStabilizer raises.");
    BindConfigField(config_class, "extended_stabilizer_sampling_method", &SimulatorConfig::extended_stabilizer_sampling_method,
                    "Qiskit Aer ExtendedStabilizer: how outcomes are sampled from the decomposition: "
                    "'resampled_metropolis' (Aer's default: a fresh Metropolis walk for each shot), 'metropolis' (one "
                    "walk for all the shots) or 'norm_estimation' (qubit by qubit, from estimated norms). None keeps "
                    "the default.");
    BindConfigField<false>(config_class, "extended_stabilizer_metropolis_mixing_time", &SimulatorConfig::extended_stabilizer_metropolis_mixing_time,
                           "Qiskit Aer ExtendedStabilizer: Metropolis steps taken before a sample is read. Positive; "
                           "None keeps Aer's default, 5000.");
    BindConfigField<false>(config_class, "extended_stabilizer_norm_estimation_samples", &SimulatorConfig::extended_stabilizer_norm_estimation_samples,
                           "Qiskit Aer ExtendedStabilizer: random stabilizer states used in one norm estimate, which "
                           "expectation values, probabilities and 'norm_estimation' sampling rest on. Positive; None "
                           "keeps Aer's default, 100.");
    BindConfigField<false>(config_class, "extended_stabilizer_norm_estimation_repetitions", &SimulatorConfig::extended_stabilizer_norm_estimation_repetitions,
                           "Qiskit Aer ExtendedStabilizer: norm estimates taken, of which Aer keeps the median. "
                           "Positive; None keeps Aer's default, 3.");
    BindConfigField(config_class, "path_integral_threshold", &SimulatorConfig::path_integral_threshold,
                    "Trim threshold for PathIntegral simulation; None disables "
                    "trimming.");
    BindConfigField(config_class, "enable_causal_cone_reduction", &SimulatorConfig::enable_causal_cone_reduction,
                    "Reduce observable causal cones before allocation; distributed GPU backends retain full execution.");
    BindConfigField(config_class, "enable_observable_clustering", &SimulatorConfig::enable_observable_clustering,
                    "With causal-cone reduction, partition multi-observable estimates into groups with disjoint "
                    "lightcones and simulate each on its own compact register. GPU PauliPropagator "
                    "keeps all observables in one run, since each extra run costs more than it saves.");
    BindConfigField<false>(config_class, "max_cluster_qubits", &SimulatorConfig::max_cluster_qubits,
                           "With observable clustering, split overlapping lightcones into groups of at most "
                           "this many qubits; a larger single-observable lightcone gets its own group. "
                           "None uses 20 for statevectors, 10 for density matrices, or connected components for other methods. GPU "
                           "PauliPropagator ignores it and keeps all observables in one run. With "
                           "PauliPropagator and pp_gates_between_trims above 1, trims fall on different "
                           "gates per group, so values can vary with the budget within the truncation error.");
    BindConfigField(config_class, "auto_reduce", &SimulatorConfig::auto_reduce,
                    "Detect check-generated invariant subspaces before estimation and simulate the reduced register using the configured backend; unsupported "
                    "circuits retain full execution.");
    nb::list config_fields;
    for (const char *name : kConfigFields)
        config_fields.append(name);
    config_class.attr("_fields") = nb::tuple(config_fields);
    config_class.def("__repr__", [](nb::handle self) {
        std::string out = "SimulatorConfig(";
        for (size_t i = 0; i < std::size(kConfigFields); ++i)
        {
            const std::string name = kConfigFields[i];
            nb::object value = nb::getattr(self, name.c_str());
            const bool is_enum = name == "simulator_type" || name == "simulation_type";
            out += (i ? ", " : "") + name + "=" + nb::cast<std::string>(is_enum ? nb::str(value) : nb::repr(value));
        }
        return out + ")";
    });
}

} // namespace maestro_bindings
