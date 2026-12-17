#pragma once
#include "../Interfaces/State.h"
#include "../TensorNetworks/RoutingConfig.h"
#include <charconv>
#include <string_view>

namespace Simulators
{
// Backend-specific options shared by typed configurations, string setters,
// native requests and legacy C calls. False and zero are explicit settings.
struct TuningOption
{
    const char *name;
    const char *type;
    const char *family;

    bool Applies(SimulatorType backend, SimulationType method) const
    {
        const std::string_view group(family);
        const bool gpu = backend == SimulatorType::kGpuSim;
        const bool cpu = backend == SimulatorType::kQCSim;
        const bool mps = method == SimulationType::kMatrixProductState;
        const bool mpo = method == SimulationType::kMatrixProductOperator;
        if (group == "native_routing")
            return SupportsNativeChainRouting(backend, method);
        if (group == "native_mps")
            return mps && (cpu || gpu);
        if (group == "cpu_mps")
            return mps && cpu;
        if (group == "cpu_mpo")
            return mpo && cpu;
        if (group == "gpu_dense")
            return gpu && (method == SimulationType::kStatevector || method == SimulationType::kDensityMatrix);
        if (group == "gpu_chain")
            return gpu && (mps || mpo);
        return group == "gpu_mps" && gpu && mps;
    }

    void Validate(const std::string &value) const
    {
        const auto integer = [value](auto &number) {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, number);
            return parsed.ec == std::errc{} && parsed.ptr == end;
        };
        bool valid;
        if (std::string_view(type) == "boolean")
            valid = value == "true" || value == "false" || value == "0" || value == "1";
        else if (std::string_view(name) == "tensor_pair_routing")
            return static_cast<void>(RoutingConfig::PairMode(value));
        else if (std::string_view(name) == "mps_environment_cache_bytes")
        {
            uint64_t bytes = 0;
            valid = integer(bytes);
        }
        else
        {
            int number = 0;
            valid = integer(number) && number >= -1 && (std::string_view(name) != "jacobi_svd_limit" || number <= 256);
        }
        if (!valid)
            throw std::invalid_argument(std::string("Invalid value for ") + name);
    }
};

inline constexpr TuningOption kTuningOptions[] = {
    {"keep_nonzero_singular_values", "boolean", "native_routing"},
    {"tensor_pair_routing", "string", "native_routing"},
    {"tensor_track_peak_bond", "boolean", "native_routing"},
    {"mps_stage_independent_gates", "boolean", "cpu_mps"},
    {"tensor_cut_statistics", "boolean", "native_routing"},
    {"mps_use_gram_split", "boolean", "native_mps"},
    {"mps_environment_cache_bytes", "integer", "native_mps"},
    {"mpo_sparse_sampling", "boolean", "cpu_mpo"},
    {"mps_prefix_sampling", "boolean", "gpu_mps"},
    {"mps_shot_major_sampling", "boolean", "gpu_mps"},
    {"gpu_tile_qubits", "integer", "gpu_dense"},
    {"jacobi_svd_limit", "integer", "gpu_chain"},
};

inline const TuningOption *FindTuningOption(std::string_view key)
{
    // Most configuration keys are unrelated. Avoid a string length scan
    // for every option on every forwarded setting.
    if (key.empty())
        return nullptr;
    for (const auto &option : kTuningOptions)
        if (key.front() == option.name[0] && key == option.name)
            return &option;
    return nullptr;
}
} // namespace Simulators
