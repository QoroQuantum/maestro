/**
 * @file Options.h
 * @ingroup execution
 * @brief Backend, method, and option parsing helpers for native requests.
 */
#pragma once
#include "SimulatorConfig.h"
#include "Json/Json.h"
#include <climits>
#include <map>
#include <set>

namespace MaestroExecution
{
using Backend = Simulators::SimulatorType;
using Method = Simulators::SimulationType;

inline const std::map<std::string, Backend> &Backends()
{
    static const std::map<std::string, Backend> values{
        {"qcsim", Backend::kQCSim},   {"composite_qcsim", Backend::kCompositeQCSim},   {"quest", Backend::kQuestSim},
#ifndef NO_QISKIT_AER
        {"aer", Backend::kQiskitAer}, {"composite_aer", Backend::kCompositeQiskitAer},
#endif
#ifdef __linux__
        {"gpu", Backend::kGpuSim},    {"distributed_gpu", Backend::kDistGpuSim},       {"distributed_mpi_gpu", Backend::kDistMpiGpuSim},
#endif
    };
    return values;
}

inline const std::map<std::string, Method> &Methods()
{
    static const std::map<std::string, Method> values{{"statevector", Method::kStatevector},
                                                      {"matrix_product_state", Method::kMatrixProductState},
                                                      {"stabilizer", Method::kStabilizer},
                                                      {"tensor_network", Method::kTensorNetwork},
                                                      {"pauli_propagator", Method::kPauliPropagator},
                                                      {"extended_stabilizer", Method::kExtendedStabilizer},
                                                      {"path_integral", Method::kPathIntegral},
                                                      {"density_matrix", Method::kDensityMatrix},
                                                      {"matrix_product_operator", Method::kMatrixProductOperator}};
    return values;
}

inline std::string BackendName(Backend backend)
{
    for (const auto &entry : Backends())
        if (entry.second == backend)
            return entry.first;
    return "unknown";
}

inline std::string MethodName(Method method)
{
    for (const auto &entry : Methods())
        if (entry.second == method)
            return entry.first;
    return "unknown";
}

inline bool Accepts(Backend backend, Method method)
{
    if (backend == Backend::kQCSim)
        return true;
    if (backend == Backend::kGpuSim)
        return method == Method::kStatevector || method == Method::kMatrixProductState || method == Method::kTensorNetwork ||
               method == Method::kPauliPropagator || method == Method::kDensityMatrix || method == Method::kMatrixProductOperator;
#ifndef NO_QISKIT_AER
    if (backend == Backend::kQiskitAer)
        return method != Method::kPauliPropagator && method != Method::kPathIntegral && method != Method::kMatrixProductOperator;
#endif
    return method == Method::kStatevector;
}

inline bool Mixed(const SimulatorConfig &config)
{
    return config.simulation_type == Method::kDensityMatrix || config.simulation_type == Method::kMatrixProductOperator;
}

inline bool MatrixProductChain(const SimulatorConfig &config)
{
    return config.simulation_type == Method::kMatrixProductState || config.simulation_type == Method::kMatrixProductOperator;
}

struct Option
{
    const char *name;
    const char *native_name;
    const char *type;
    const char *family;
    // Typed options that reject incompatible backends also in Python.
    bool (*specified)(const SimulatorConfig &) = nullptr;
};

template <auto Member> inline bool Specified(const SimulatorConfig &config)
{
    return (config.*Member).has_value();
}

inline const std::vector<Option> &Options()
{
    static const std::vector<Option> options{
        {"max_bond_dimension", "matrix_product_state_max_bond_dimension", "positive_integer", "tensor"},
        {"singular_value_threshold", "matrix_product_state_truncation_threshold", "nonnegative", "tensor"},
        {"truncation_mode", "matrix_product_state_truncation_mode", "string", "tensor"},
        {"precision", "", "string", "precision"},
        {"gpu_device", "gpu_device", "integer", "device"},
        {"seed", "seed", "integer", "all"},
        {"mps_sampling", "", "string", "mps"},
        {"disable_optimized_swapping", "", "boolean", "routing"},
        {"lookahead_depth", "", "lookahead", "routing"},
        {"mps_routing_strategy", "mps_routing_strategy", "string", "cpu_routing"},
        {Simulators::RoutingConfig::kFusionBranchRelease, Simulators::RoutingConfig::kFusionBranchRelease, "boolean", "native_routing"},
        {"mps_routing_virtual_bonds", "mps_routing_virtual_bonds", "boolean", "native_routing"},
        {"mps_routing_truncation_weight", "mps_routing_truncation_weight", "nonnegative", "native_routing"},
        {"mps_routing_legacy_cap", "mps_routing_legacy_cap", "boolean", "native_routing"},
        {"optimize_circuit", "optimize_circuit", "boolean", "all"},
        {"gate_fusion", "", "boolean", "all"},
        {"auto_reduce", "", "boolean", "all"},
        {"enable_causal_cone_reduction", "", "boolean", "all"},
        {"enable_observable_clustering", "", "boolean", "all"},
        {"max_cluster_qubits", "", "positive_integer", "all"},
        {"min_cluster_qubits", "", "positive_integer", "all"},
        {"observable_error_tolerance", "", "positive_probability", "all"},
        {"allow_reset_marginalization", "", "boolean", "all"},
        {"enable_sampling_reduction", "", "boolean", "all"},
        {"max_simulators", "max_simulators", "positive_integer", "all"},
        {"trajectory_policy", "trajectory_policy", "string", "cpu_trajectory"},
        {"counts_policy", "", "string", "all"},
        {"measurement_order", "measurement_order", "string", "all"},
        {"terminal_channel_policy", "", "string", "all"},
        {"trajectory_max_memory_mb", "trajectory_max_memory_mb", "positive_integer", "cpu_realization"},
        {"mpo_kraus_completeness_check", "matrix_product_operator_kraus_completeness_check", "string", "mpo"},
        {"mpo_restore_trace_after_truncation", "matrix_product_operator_restore_trace_after_truncation", "boolean", "mpo"},
        {"mpo_hermitize_after_truncation", "matrix_product_operator_hermitize_after_truncation", "boolean", "mpo"},
        {"keep_nonzero_singular_values", "keep_nonzero_singular_values", "boolean", "native_routing", Specified<&SimulatorConfig::keep_nonzero_singular_values>},
        {"tensor_pair_routing", "tensor_pair_routing", "string", "native_routing", Specified<&SimulatorConfig::tensor_pair_routing>},
        {"tensor_track_peak_bond", "tensor_track_peak_bond", "boolean", "native_routing", Specified<&SimulatorConfig::tensor_track_peak_bond>},
        {"mps_stage_independent_gates", "mps_stage_independent_gates", "boolean", "cpu_mps", Specified<&SimulatorConfig::mps_stage_independent_gates>},
        {"tensor_cut_statistics", "tensor_cut_statistics", "boolean", "native_routing", Specified<&SimulatorConfig::tensor_cut_statistics>},
        {"mps_use_gram_split", "mps_use_gram_split", "boolean", "native_mps", Specified<&SimulatorConfig::mps_use_gram_split>},
        {"mps_environment_cache_bytes", "mps_environment_cache_bytes", "integer", "native_mps", Specified<&SimulatorConfig::mps_environment_cache_bytes>},
        {"mpo_sparse_sampling", "mpo_sparse_sampling", "boolean", "cpu_mpo", Specified<&SimulatorConfig::mpo_sparse_sampling>},
        {"mps_prefix_sampling", "mps_prefix_sampling", "boolean", "gpu_mps", Specified<&SimulatorConfig::mps_prefix_sampling>},
        {"mps_shot_major_sampling", "mps_shot_major_sampling", "boolean", "gpu_mps", Specified<&SimulatorConfig::mps_shot_major_sampling>},
        {"gpu_tile_qubits", "gpu_tile_qubits", "integer", "gpu_dense", Specified<&SimulatorConfig::gpu_tile_qubits>},
        {"jacobi_svd_limit", "jacobi_svd_limit", "integer", "gpu_chain", Specified<&SimulatorConfig::jacobi_svd_limit>},
        {"mps_svd_solver", "", "string", "gpu_mps"},
        {"mpo_svd_solver", "", "string", "gpu_mpo"},
        {"tensor_network_svd_solver", "", "string", "gpu_tn"},
        {"pp_workers", "pauli_propagator_workers", "integer", "pp"},
        {"pp_sampling_cache_nodes", "pauli_propagator_sampling_cache_nodes", "integer", "pp"},
        {"pp_memory_limit_bytes", "pauli_propagator_memory_limit_bytes", "positive_integer", "gpu_pp"},
        {"pp_max_fused_gates", "pauli_propagator_max_fused_gates", "positive_integer", "gpu_pp"},
        {"pp_coefficient_threshold", "pauli_propagator_coefficient_threshold", "nonnegative", "pp"},
        {"pp_max_pauli_weight", "pauli_propagator_pauli_weight_threshold", "integer", "pp"},
        {"pp_gates_between_trims", "pauli_propagator_steps_between_trims", "positive_integer", "pp"},
        {"pp_gates_between_deduplications", "pauli_propagator_num_gates_between_deduplications", "positive_integer", "pp"},
        {"path_integral_threshold", "path_integral_threshold", "nonnegative", "path"},
        {"extended_stabilizer_amplitude_tolerance", "extended_stabilizer_amplitude_tolerance", "nonnegative", "cpu_extended_stabilizer"},
        {"extended_stabilizer_max_components", "extended_stabilizer_max_components", "positive_integer", "cpu_extended_stabilizer"},
        {"extended_stabilizer_approximation_error", "extended_stabilizer_approximation_error", "positive_probability", "aer_extended_stabilizer"},
        {"extended_stabilizer_sampling_method", "extended_stabilizer_sampling_method", "string", "aer_extended_stabilizer"},
        {"extended_stabilizer_metropolis_mixing_time", "extended_stabilizer_metropolis_mixing_time", "positive_integer", "aer_extended_stabilizer"},
        {"extended_stabilizer_norm_estimation_samples", "extended_stabilizer_norm_estimation_samples", "positive_integer", "aer_extended_stabilizer"},
        {"extended_stabilizer_norm_estimation_repetitions", "extended_stabilizer_norm_estimation_repetitions", "positive_integer", "aer_extended_stabilizer"},
    };
    return options;
}

inline bool Applies(const Option &option, const SimulatorConfig &config)
{
    const std::string family(option.family);
    const auto backend = config.simulator_type;
    const auto method = config.simulation_type;
    const bool gpu = backend == Backend::kGpuSim;
    const bool distributed = Simulators::IsDistributedGpuSimulator(backend);
    const bool mps = method == Method::kMatrixProductState;
    const bool mpo = method == Method::kMatrixProductOperator;
    if (family == "all")
        return true;
    // Dense and path-integral trajectories always use logical shot streams;
    // an explicit policy opts the stabilizer and tensor-chain methods in.
    if (family == "cpu_trajectory")
        return backend == Backend::kQCSim && (method == Method::kStatevector || method == Method::kDensityMatrix || method == Method::kPathIntegral ||
                                              method == Method::kStabilizer || method == Method::kExtendedStabilizer || mps || mpo);
    // Methods whose concurrent trajectory shots or noise realizations are
    // budgeted: dense shot workers, stabilizer and bounded MPS/MPO shot
    // workers under an explicit trajectory policy, parallel native and
    // Python realizations, and extended-stabilizer frame batches. On Aer, the
    // CPU statevector and matrix product state: their realization workers and
    // the network's shot workers read the budget too.
    if (family == "cpu_realization")
    {
#ifndef NO_QISKIT_AER
        if (backend == Backend::kQiskitAer)
            return method == Method::kStatevector || mps;
#endif
        return backend == Backend::kQCSim && (method == Method::kStatevector || method == Method::kDensityMatrix || method == Method::kStabilizer ||
                                              method == Method::kExtendedStabilizer || mps || mpo);
    }
    if (family == "device")
        return gpu || distributed;
    if (family == "precision")
    {
#ifndef NO_QISKIT_AER
        if (backend == Backend::kQiskitAer || backend == Backend::kCompositeQiskitAer)
            return true;
#endif
        return gpu || distributed;
    }
    if (family == "tensor")
        return mps || mpo || method == Method::kTensorNetwork;
    if (family == "mps")
        return mps;
    // swap routing of the tensor-network chains (MPS and MPO)
    if (family == "cpu_routing")
        return (mps || mpo) && backend == Backend::kQCSim;
    if (family == "native_routing")
        return Simulators::SupportsNativeChainRouting(backend, method);
    if (family == "routing")
        return mps || mpo;
    if (family == "mpo")
        return mpo;
    if (family == "cpu_mps")
        return mps && backend == Backend::kQCSim;
    if (family == "cpu_mpo")
        return mpo && backend == Backend::kQCSim;
    if (family == "native_mps")
        return mps && (gpu || backend == Backend::kQCSim);
    if (family == "gpu_dense")
        return gpu && (method == Method::kStatevector || method == Method::kDensityMatrix);
    if (family == "gpu_chain")
        return gpu && (mps || mpo);
    if (family == "gpu_mps")
        return gpu && mps;
    if (family == "gpu_mpo")
        return gpu && mpo;
    if (family == "gpu_tn")
        return gpu && method == Method::kTensorNetwork;
    if (family == "gpu_pp")
        return gpu && method == Method::kPauliPropagator;
    if (family == "cpu_pp")
        return method == Method::kPauliPropagator && backend == Backend::kQCSim;
    if (family == "pp")
        return method == Method::kPauliPropagator;
    if (family == "path")
        return method == Method::kPathIntegral;
    if (family == "cpu_extended_stabilizer")
        return method == Method::kExtendedStabilizer && backend == Backend::kQCSim;
#ifndef NO_QISKIT_AER
    if (family == "aer_extended_stabilizer")
        return method == Method::kExtendedStabilizer && backend == Backend::kQiskitAer;
#endif
    return false;
}

// Both APIs validate explicit settings, including false and zero. Check all
// requested candidates before the optimizer can silently discard an option.
inline const char *UnsupportedTuningOption(const SimulatorConfig &config)
{
    for (const auto &option : Options())
    {
        if (!option.specified || (!option.specified(config) && !config.native_options.count(option.native_name)))
            continue;
        if (!HasCandidateList(config))
        {
            if (!Applies(option, config))
                return option.name;
            continue;
        }
        for (const auto &[backend, method] : config.optimization_candidates)
        {
            SimulatorConfig candidate;
            candidate.simulator_type = backend;
            candidate.simulation_type = method;
            if (!Applies(option, candidate))
                return option.name;
        }
    }
    return nullptr;
}

inline SimulatorConfig ParseConfig(const json::object &simulator, const char *defaultMethod = "statevector")
{
    Keys(simulator, {"backend", "method", "selection", "options", "distribution", "candidates"});
    SimulatorConfig config;
    const auto backend = Backends().find(String(simulator, "backend", "qcsim"));
    std::string methodName = String(simulator, "method", defaultMethod);
    if (methodName == "mps")
        methodName = "matrix_product_state";
    if (methodName == "mpo")
        methodName = "matrix_product_operator";
    const auto method = Methods().find(methodName);
    Supported(backend != Backends().end(), "Backend is unknown or not compiled into this library");
    Supported(method != Methods().end(), "Unknown simulation method");
    config.simulator_type = backend->second;
    config.simulation_type = method->second;
    Supported(Accepts(config.simulator_type, config.simulation_type), "Unsupported backend/method combination");
    const auto selection = String(simulator, "selection", "fixed");
    Require(selection == "fixed" || selection == "automatic", "selection must be fixed or automatic");
    config.fixed_backend = selection == "fixed";
    Supported(config.fixed_backend || !Simulators::IsDistributedGpuSimulator(config.simulator_type), "Distributed backends require fixed selection");
    std::set<std::string> seen;
    const auto choice = [](const json::value &value, const std::vector<std::string> &allowed, const std::string &key) {
        auto text = String(value);
        RequireOneOf(text, allowed, key.c_str());
        return text;
    };
    for (const auto &entry : Sub(simulator, "options"))
    {
        const std::string key(entry.key());
        const Option *match = nullptr;
        for (const auto &option : Options())
            if (key == option.name || (option.native_name[0] && key == option.native_name))
                match = &option;
        Require(match != nullptr, "Unknown simulator option: " + key);
        Require(seen.insert(match->name).second, "Duplicate option alias: " + key);
        if (key == Simulators::RoutingConfig::kFusionBranchRelease)
        {
            // False is the default on every method. Validate an opt-in once the candidate list is known.
            config.SetMpsFusionBranchRelease(Boolean(entry.value()));
            continue;
        }
        // Validate typed tuning options against the effective candidate list below.
        Supported(match->specified || Applies(*match, config), "Option is unsupported by selected backend/method: " + key);
        const auto &value = entry.value();
        const std::string type(match->type), name(match->name), native(match->native_name);
        if (type == "boolean")
            Boolean(value);
        else if (name == "gpu_tile_qubits")
            Require(value.is_int64() && value.as_int64() >= -1 && value.as_int64() <= INT_MAX, "gpu_tile_qubits must be at least -1");
        else if (name == "jacobi_svd_limit")
            Require(value.is_int64() && value.as_int64() >= -1 && value.as_int64() <= 256, "jacobi_svd_limit must be -1 to 256");
        else if (type == "integer")
            UInt(value);
        else if (type == "positive_integer")
            Require(UInt(value) > 0 ||
                        (name == "max_bond_dimension" && (config.simulator_type == Backend::kGpuSim || config.simulator_type == Backend::kQCSim) &&
                         config.simulation_type == Method::kMatrixProductOperator),
                    key + " must be positive (MPO accepts zero for unlimited)");
        else if (type == "nonnegative")
            Require(Number(value) >= 0, key + " must be nonnegative");
        else if (type == "positive_probability")
            Require(Number(value) > 0 && Number(value) <= 1, key + " must be in (0, 1]");
        else if (type == "lookahead")
            Require(value.is_int64() && value.as_int64() >= -1 && value.as_int64() <= 1000000, "Invalid lookahead_depth");
        else
            String(value);
        if (name == "gpu_device")
            Require(UInt(value) <= INT_MAX, "gpu_device is too large");
        if (name == "pp_workers" || name == "pp_max_fused_gates" || name == "pp_memory_limit_bytes" || name == "pp_sampling_cache_nodes")
        {
            const auto error = PauliTuningError(name, UInt(value), config.simulator_type == Backend::kGpuSim);
            Require(error.empty(), error);
        }
        if (name == "pp_gates_between_trims" || name == "pp_gates_between_deduplications")
            Require(UInt(value) <= INT_MAX, "Pauli gate interval exceeds INT_MAX");
        if (name == "max_simulators")
            Require(UInt(value) <= 1024, "max_simulators exceeds 1024");
        if (name == "extended_stabilizer_amplitude_tolerance")
            Require(Number(value) < 1, key + " must be below 1");
        if (Simulators::ExtendedStabilizerConfig::IsAerCountKey(name))
            Require(UInt(value) <= Simulators::ExtendedStabilizerConfig::kMaxAerCount, key + " exceeds INT_MAX");
        if (name == "extended_stabilizer_sampling_method")
            choice(value, Simulators::ExtendedStabilizerConfig::SamplingMethods(), key);
        if (name == "trajectory_policy")
            choice(value, {"block_v1", "shot_v1"}, key);
        if (name == "counts_policy")
            choice(value, CountsPolicies(), key);
        if (name == "trajectory_max_memory_mb")
            Require(UInt(value) <= (std::numeric_limits<size_t>::max() >> 20), "trajectory_max_memory_mb is too large");
        if (name == "truncation_mode")
        {
            const auto mode = choice(value, TruncationModes(), key);
#ifndef NO_QISKIT_AER
            Supported(config.simulator_type != Backend::kQiskitAer || mode == "discarded_weight", "Aer supports only discarded_weight truncation");
#endif
        }
        if (name == "mpo_kraus_completeness_check")
            choice(value, KrausCompletenessChecks(), key);
        if (name == "mps_routing_strategy")
            choice(value, MpsRoutingStrategies(), key);
        // Network controls and reshaped options use typed fields; other settings
        // keep the validated native Configure key/value. Keep both paths in
        // SimulatorConfig.h in sync when changing serialization or an option's
        // meaning.
        if (name == "disable_optimized_swapping")
            config.disable_optimized_swapping = Boolean(value);
        else if (name == "lookahead_depth")
            config.lookahead_depth = static_cast<int>(value.as_int64());
        else if (name == "optimize_circuit")
            config.optimize_circuit = Boolean(value);
        else if (name == "gate_fusion")
            config.gate_fusion = Boolean(value);
        else if (name == "auto_reduce")
            config.auto_reduce = Boolean(value);
        else if (name == "enable_causal_cone_reduction")
            config.enable_causal_cone_reduction = Boolean(value);
        else if (name == "enable_observable_clustering")
            config.enable_observable_clustering = Boolean(value);
        else if (name == "allow_reset_marginalization")
            config.allow_reset_marginalization = Boolean(value);
        else if (name == "enable_sampling_reduction")
            config.enable_sampling_reduction = Boolean(value);
        else if (name == "counts_policy")
            config.counts_policy = choice(value, CountsPolicies(), key);
        else if (name == "measurement_order")
            config.measurement_order = choice(value, {"auto", "written"}, key);
        else if (name == "terminal_channel_policy")
            config.terminal_channel_policy = choice(value, TerminalChannelPolicies(), key);
        else if (name == "observable_error_tolerance")
            config.observable_error_tolerance = Number(value);
        else if (name == "min_cluster_qubits")
            config.min_cluster_qubits = UInt(value);
        else if (name == "max_cluster_qubits")
            config.max_cluster_qubits = UInt(value);
        else if (name == "mps_sampling")
            config.mps_sampling = choice(value, MpsSamplingModes(), key);
        else if (name == "precision")
            config.precision = choice(value, Precisions(), key);
        else if (name == "tensor_pair_routing")
            config.tensor_pair_routing = choice(value, PairRoutingModes(), key);
        else if (name == "mps_svd_solver")
            config.mps_svd_solver = choice(value, SvdSolvers(), key);
        else if (name == "mpo_svd_solver")
            config.mpo_svd_solver = choice(value, SvdSolvers(), key);
        else if (name == "tensor_network_svd_solver")
            config.tensor_network_svd_solver = choice(value, SvdSolvers(), key);
        else if (name == "seed")
            config.seed = UInt(value);
        else
            config.native_options[native] = Scalar(value);
    }
    const auto &distribution = Sub(simulator, "distribution");
    if (distribution.contains("global_qubits"))
        Require(Array(Field(distribution, "global_qubits")).size() <= 5, "At most five global qubits are supported");
    Supported(distribution.empty() || Simulators::IsDistributedGpuSimulator(config.simulator_type), "distribution requires a distributed backend");
    Keys(distribution, {"devices", "global_qubits", "backend", "flags", "max_queued_gates", "transfer_workspace_bytes", "snapshot_storage",
                        "host_qubit_indexing", "mpi_p2p_bits"});
    for (const auto &entry : distribution)
    {
        const std::string key(entry.key());
        Supported(key != "devices" || config.simulator_type != Backend::kDistMpiGpuSim, "MPI device selection uses rank-local visibility or gpu_device");
        Supported(key != "mpi_p2p_bits" || config.simulator_type == Backend::kDistMpiGpuSim, "mpi_p2p_bits requires MPI");
        std::string value;
        if (key == "devices" || key == "global_qubits")
        {
            std::set<uint64_t> unique;
            for (const auto &item : Array(entry.value()))
            {
                const auto number = UInt(item);
                Require(number <= INT_MAX && (key == "devices" || unique.insert(number).second), "Invalid or duplicate global qubit index");
                if (!value.empty())
                    value += ",";
                value += std::to_string(number);
            }
            Require(!value.empty() || key == "global_qubits", "Device list must not be empty");
        }
        else
        {
            if (key == "flags")
                Require(UInt(entry.value()) <= 31, "flags must be in 0..31");
            else if (key == "max_queued_gates")
                Require(UInt(entry.value()) >= 1 && UInt(entry.value()) <= 65536, "max_queued_gates must be in 1..65536");
            else if (key == "transfer_workspace_bytes")
                UInt(entry.value());
            else if (key == "mpi_p2p_bits")
                Require(UInt(entry.value()) <= 5, "mpi_p2p_bits must be in 0..5");
            else if (key == "host_qubit_indexing")
                Require(String(entry.value()) == "auto" || String(entry.value()) == "local" || String(entry.value()) == "global",
                        "Invalid host_qubit_indexing");
            else if (key == "snapshot_storage")
                Require(String(entry.value()) == "host" || String(entry.value()) == "gpu", "snapshot_storage must be host or gpu");
            else if (key == "backend")
            {
                Require(String(entry.value()) == "ex" || String(entry.value()) == "conventional", "Unknown distribution backend");
                Supported(config.simulator_type != Backend::kDistMpiGpuSim || String(entry.value()) == "ex", "MPI requires the ex backend");
            }
            value = Scalar(entry.value());
        }
        config.distributed_options[key == "mpi_p2p_bits" ? key : "distributed_" + key] = value;
    }
    const auto flags = UInt(distribution, "flags", 0);
    Require((flags & 10) != 10, "fixed and pinned layouts are mutually exclusive");
    Supported(!(flags & 17) || (config.simulator_type != Backend::kDistMpiGpuSim && String(distribution, "backend", "ex") == "conventional"),
              "Shared-device and host-staging flags require the conventional "
              "local backend");
    Supported(config.simulator_type != Backend::kDistMpiGpuSim || !(flags & 4), "MPI does not support the local full-mesh topology flag");
    if (const auto *devices = distribution.if_contains("devices"))
    {
        const auto count = Array(*devices).size();
        Require(count > 0 && count <= 32 && !(count & (count - 1)), "devices must contain a power of two shards in 1..32");
        std::set<uint64_t> unique;
        for (const auto &device : Array(*devices))
            unique.insert(UInt(device));
        Require(!(UInt(distribution, "flags", 0) & 1) || String(distribution, "backend", "ex") == "conventional",
                "allow-shared-device requires the conventional backend");
        // Native flag 1 explicitly permits multiple logical shards on a device.
        Require(unique.size() == count || (UInt(distribution, "flags", 0) & 1), "Repeated devices require the allow-shared-device flag (1)");
        if (const auto *globals = distribution.if_contains("global_qubits"))
            Require((size_t{1} << Array(*globals).size()) == count, "global_qubits count must equal log2(shards)");
    }
    // Omitted seeds stay unset; execution resolves them after validation.
    if (const auto *candidates = simulator.if_contains("candidates"))
    {
        Supported(!config.fixed_backend, "Candidate lists require automatic selection");
        const auto &values = Array(*candidates);
        Require(!values.empty() && values.size() <= 64, "Invalid candidate count");
        for (const auto &value : values)
        {
            const auto &candidate = Object(value);
            Keys(candidate, {"backend", "method"});
            const auto parsed = ParseConfig(candidate);
            Supported(!Simulators::IsDistributedGpuSimulator(parsed.simulator_type), "Distribution cannot be an automatic candidate");
            config.optimization_candidates.emplace_back(parsed.simulator_type, parsed.simulation_type);
        }
    }
    if (const auto *name = UnsupportedTuningOption(config))
        Supported(false, std::string("Option is unsupported by selected backend/method: ") + name);
    if (config.MpsFusionBranchRelease())
        Supported(config.SupportsFusionBranchRelease(), "mps_fusion_branch_release requires QCSim or GPU MPS/MPO for every selected backend");
    config.Validate();
    return config;
}
} // namespace MaestroExecution
