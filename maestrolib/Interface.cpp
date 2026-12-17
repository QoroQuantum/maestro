/**
 * @file interface.cpp
 * @version 1.0
 *
 * @section DESCRIPTION
 * C interface implementation for the maestro library.
 */

#include "Interface.h"

#ifdef MAESTRO_ENABLE_COMPOSER
#include <composer/Estimators/ExecutionEstimator.h>
#endif

#include "../Execution/ReferenceFrameSampler.h"
#include "../Simulators/Core/Factory.h"
#include "../Simulators/Core/GenericGateValidation.h"
#include "../Utils/RandomStream.h"

#include "Maestro.h"

#include "Json.h"

#include <array>
#include <memory>
#include <mutex>

#include "../Utils/LogFile.h"
#include "../qasm/QasmCirc.h"

static std::once_flag initFlag;
static std::unique_ptr<Maestro> maestroInstance;

// Concurrent first calls block until the instance exists.
static void *InitializeMaestro(bool mute)
{
    std::call_once(initFlag, [mute] {
        // A host may free this library while OpenMP workers are still alive.
        Utils::KeepOpenMPRuntimeLoaded();
        if (mute)
            Simulators::SimulatorsFactory::InitQuestLibraryWithMute();
        else
            Simulators::SimulatorsFactory::InitQuestLibrary();

#ifdef MAESTRO_ENABLE_COMPOSER
        Estimators::ExecutionEstimator<>::InitializeRegressors();
#endif

        maestroInstance = std::make_unique<Maestro>();
    });
    return (void *)maestroInstance.get();
}

// Legacy configuration uses JSON integers, including zero and the full uint64
// range. Reject malformed seeds without throwing across this C ABI. A missing
// seed restores unseeded execution, like the other legacy defaults.
static bool ConfigureLegacySeed(Network::INetwork<> &network, const boost::json::value &config)
{
    const auto *value = config.is_object() ? config.as_object().if_contains("seed") : nullptr;
    if (!value)
    {
        network.RemoveConfiguration("seed");
        return true;
    }
    uint64_t seed;
    if (value->is_uint64())
        seed = value->as_uint64();
    else if (value->is_int64() && value->as_int64() >= 0)
        seed = static_cast<uint64_t>(value->as_int64());
    else
        return false;
    network.Configure("seed", std::to_string(seed).c_str());
    return true;
}

// Validate fusion and routing together before changing a reused handle.
static bool ConfigureLegacyRouting(Network::INetwork<> &network, const boost::json::value &config)
{
    using namespace Simulators::RoutingConfig;
    std::string strategy = "legacy";
    bool enabled = false, legacy = false, branchRelease = false;
    std::optional<bool> fusion;
    double weight = 1.;
    if (config.is_object())
    {
        if (const auto *value = config.as_object().if_contains("gate_fusion"))
        {
            if (!value->is_bool())
                return false;
            fusion = value->as_bool();
        }
        if (const auto *value = config.as_object().if_contains(kStrategy))
        {
            if (!value->is_string())
                return false;
            strategy.assign(value->as_string().data(), value->as_string().size());
            try
            {
                ParseStrategy(strategy);
            }
            catch (const std::invalid_argument &)
            {
                return false;
            }
        }
        for (const auto &[key, target] : {std::pair{kVirtualBonds, &enabled}, std::pair{kLegacyCap, &legacy}, std::pair{kFusionBranchRelease, &branchRelease}})
            if (const auto *value = config.as_object().if_contains(key))
            {
                if (!value->is_bool())
                    return false;
                *target = value->as_bool();
            }
        if (const auto *value = config.as_object().if_contains(kTruncationWeight))
        {
            if (!value->is_number())
                return false;
            weight = value->to_number<double>();
            if (!std::isfinite(weight) || weight < 0.)
                return false;
        }
    }
    if (branchRelease)
    {
        if (fusion == false)
            return false;
        const auto &candidates = network.GetSimulatorsSet();
        if (!network.GetOptimizeSimulator() || candidates.empty())
        {
            const auto sim = network.GetSimulator();
            if (!sim || !Simulators::SupportsNativeChainRouting(sim->GetType(), sim->GetSimulationType()))
                return false;
        }
        else if (!std::all_of(candidates.begin(), candidates.end(),
                              [](const auto &candidate) { return Simulators::SupportsNativeChainRouting(candidate.first, candidate.second); }))
            return false;
    }
    network.Configure("gate_fusion", !fusion ? "auto" : *fusion ? "true" : "false");
    network.Configure(kStrategy, strategy.c_str());
    if (branchRelease)
        network.Configure(kFusionBranchRelease, "true");
    else
        network.RemoveConfiguration(kFusionBranchRelease);
    network.Configure(kVirtualBonds, enabled ? "true" : "false");
    network.Configure(kLegacyCap, legacy ? "true" : "false");
    network.Configure(kTruncationWeight, boost::json::serialize(weight).c_str());
    return true;
}

static std::shared_ptr<Circuits::Circuit<>> ParseLegacyCircuit(const char *source)
{
    if (source[0] == '{' || source[0] == '[')
    {
        try
        {
            return Json::JsonParserMaestro<>{}.ParseCircuit(source);
        }
        catch (const std::exception &)
        {
            return nullptr;
        }
    }
    qasm::QasmToCirc<> parser;
    std::string input(source);
    auto circuit = parser.ParseAndTranslate(input);
    return parser.Failed() ? nullptr : circuit;
}

// Reused legacy handles start each request with the default policies unless the caller supplies an override.
static bool ConfigureLegacyTrajectories(Network::INetwork<> &network, const boost::json::value &config)
{
    try
    {
        std::string policy = "shot_v1";
        std::string terminal_policy = "auto";
        std::string measurementOrder = "auto";
        bool optimizeCircuit = true;
        uint64_t workers = 0;
        uint64_t memoryMb = 1024;
        if (config.is_object())
        {
            if (const auto *value = config.as_object().if_contains("optimize_circuit"))
            {
                if (!value->is_bool())
                    return false;
                optimizeCircuit = value->as_bool();
            }
            if (const auto *value = config.as_object().if_contains("measurement_order"))
            {
                if (!value->is_string())
                    return false;
                measurementOrder = std::string(value->as_string());
                Simulators::IsWrittenMeasurementOrder(measurementOrder);
            }
            if (const auto *value = config.as_object().if_contains("terminal_channel_policy"))
            {
                if (!value->is_string())
                    return false;
                terminal_policy = std::string(value->as_string());
                if (terminal_policy != "auto" && terminal_policy != "trajectories")
                    return false;
            }
            if (const auto *value = config.as_object().if_contains("trajectory_policy"))
            {
                if (!value->is_string())
                    return false;
                policy = std::string(value->as_string());
                if (policy != "block_v1" && policy != "shot_v1")
                    return false;
            }
            if (const auto *value = config.as_object().if_contains("max_simulators"))
            {
                if (value->is_uint64())
                    workers = value->as_uint64();
                else if (value->is_int64() && value->as_int64() > 0)
                    workers = static_cast<uint64_t>(value->as_int64());
                else
                    return false;
                if (!workers || workers > 1024)
                    return false;
            }
            if (const auto *value = config.as_object().if_contains("trajectory_max_memory_mb"))
            {
                uint64_t mb = 0;
                if (value->is_uint64())
                    mb = value->as_uint64();
                else if (value->is_int64() && value->as_int64() > 0)
                    mb = static_cast<uint64_t>(value->as_int64());
                else
                    return false;
                if (!mb || mb > (std::numeric_limits<size_t>::max() >> 20))
                    return false;
                memoryMb = mb;
            }
        }
        if (workers)
            network.SetMaxSimulators(static_cast<size_t>(workers));
        network.Configure("trajectory_max_memory_mb", std::to_string(memoryMb).c_str());
        network.Configure("trajectory_policy", policy.c_str());
        network.Configure("terminal_channel_policy", terminal_policy.c_str());
        network.Configure("measurement_order", measurementOrder.c_str());
        network.Configure("optimize_circuit", optimizeCircuit ? "true" : "false");
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

// The extended stabilizer settings, under their ISimulator::Configure keys:
// QCSim's pruning (extended_stabilizer_amplitude_tolerance,
// extended_stabilizer_max_components) and Aer's approximation error and
// sampling settings. Legacy calls do not pass arbitrary keys through, so each
// is forwarded here, after the check the simulators make. A missing one goes
// back to its default (exact for QCSim, Aer's own), like the other legacy
// options. A setting is refused when the network may run the other backend's
// extended stabilizer, which would ignore it: the rule of
// SimulatorConfig::Validate. `configured` is set when a setting was applied,
// so that the caller re-creates the network's simulator.
static bool ConfigureLegacyExtendedStabilizer(Network::INetwork<> &network, const boost::json::value &config, bool &configured)
{
    namespace Settings = Simulators::ExtendedStabilizerConfig;
    const auto mayRun = [&network](Simulators::SimulatorType type) {
        const auto method = Simulators::SimulationType::kExtendedStabilizer;
        if (network.GetOptimizeSimulator())
            return network.OptimizationSimulatorExists(type, method);
        const auto simulator = network.GetSimulator();
        return simulator && simulator->GetType() == type && simulator->GetSimulationType() == method;
    };
    try
    {
        const bool qcsim = mayRun(Simulators::SimulatorType::kQCSim);
#ifndef NO_QISKIT_AER
        const bool aer = mayRun(Simulators::SimulatorType::kQiskitAer);
#else
        const bool aer = false;
#endif
        // Every setting is checked before the first one is applied, so a
        // refused call leaves the network as it was.
        struct Setting
        {
            const char *key;
            bool reader; // the backend that reads it may run
            bool present;
            std::string text;
        };

        std::vector<Setting> settings;
        const auto read = [&](const char *key, bool reader, bool other) {
            const auto *value = config.is_object() ? config.as_object().if_contains(key) : nullptr;
            if (!value || value->is_null())
            {
                settings.push_back({key, reader, false, {}});
                return true;
            }
            if ((!value->is_string() && !value->is_number()) || other)
                return false;
            settings.push_back({key, reader, true, Json::JsonParserMaestro<>::GetConfigString(key, config)});
            Settings::Validate(key, settings.back().text);
            return true;
        };
        for (const char *key : Settings::kPruningKeys)
            if (!read(key, qcsim, aer))
                return false;
        for (const char *key : Settings::kAerKeys)
            if (!read(key, aer, qcsim))
                return false;
        for (const auto &setting : settings)
        {
            if (!setting.present)
            {
                // Only where the backend that reads it may run: elsewhere a
                // leftover value changes nothing.
                if (setting.reader)
                    network.RemoveConfiguration(setting.key);
                continue;
            }
            configured = true;
            if (network.GetSimulator())
                network.GetSimulator()->Clear();
            network.Configure(setting.key, setting.text.c_str());
        }
        return true;
    }
    catch (const std::exception &)
    {
        return false;
    }
}

// Validate the full set before changing a reusable legacy handle. An
// explicit candidate list replaces the simulator currently on the network.
static bool ConfigureLegacyTuning(Network::INetwork<> &network, const boost::json::value &config, bool &configured)
{
    try
    {
        const auto simulator = network.GetSimulator();
        const auto &candidates = network.GetSimulatorsSet();
        std::vector<std::pair<const char *, std::string>> settings;
        std::array<const char *, std::size(Simulators::kTuningOptions)> unset;
        size_t count = 0;
        for (const auto &option : Simulators::kTuningOptions)
        {
            const auto *value = config.is_object() ? config.as_object().if_contains(option.name) : nullptr;
            if (!value || value->is_null())
            {
                unset[count++] = option.name;
                continue;
            }
            if (network.GetOptimizeSimulator() && !candidates.empty())
            {
                if (!std::all_of(candidates.begin(), candidates.end(),
                                 [&](const auto &pair) { return option.Applies(pair.first, pair.second); }))
                    return false;
            }
            else if (!simulator || !option.Applies(simulator->GetType(), simulator->GetSimulationType()))
                return false;
            const std::string_view type(option.type);
            if ((type == "boolean" && !value->is_bool()) || (type == "integer" && !value->is_int64() && !value->is_uint64()) ||
                (type == "string" && !value->is_string()))
                return false;
            auto text = value->is_string() ? std::string(value->as_string()) : boost::json::serialize(*value);
            option.Validate(text);
            settings.emplace_back(option.name, std::move(text));
        }
        for (size_t i = 0; i < count; ++i)
            network.RemoveConfiguration(unset[i]);
        if (!settings.empty())
        {
            configured = true;
            if (network.GetSimulator())
                network.GetSimulator()->Clear();
            for (const auto &[name, value] : settings)
                network.Configure(name, value.c_str());
        }
        return true;
    }
    catch (...)
    {
        return false;
    }
}

// SimpleExecute accepts the same count policies as native requests.
static bool ParseLegacyCountsPolicy(const boost::json::value &config, std::string &policy)
{
    policy = "auto";
    const auto *value = config.is_object() ? config.as_object().if_contains("counts_policy") : nullptr;
    if (!value)
        return true;
    if (!value->is_string())
        return false;
    policy = std::string(value->as_string());
    return policy == "auto" || policy == "legacy" || policy == "frame_v1" || policy == "multinomial_v1";
}

// Counts from compiled reference frames, under the rule MaestroExecution::
// SampleCircuit applies: frame_v1 samples any circuit frames compile, auto only
// a Clifford circuit. The network must admit the QCSim stabilizer (a fixed Stabilizer method, or a
// candidate set that includes it) and hold the circuit on its single host.
static std::optional<Network::INetwork<>::ExecuteResults> LegacyFrameCounts(Network::INetwork<> &network, const std::shared_ptr<Circuits::Circuit<>> &circuit,
                                                                            size_t shots, const std::string &policy, const boost::json::value &config)
{
    if (policy == "legacy" || policy == "multinomial_v1" || !shots || !circuit)
        return std::nullopt;
    std::optional<uint64_t> seed;
    if (const auto *value = config.is_object() ? config.as_object().if_contains("seed") : nullptr)
        seed = value->is_uint64() ? value->as_uint64() : static_cast<uint64_t>(value->as_int64());
    if (policy == "auto" && !circuit->IsClifford())
        return std::nullopt;
    const auto simulator = network.GetSimulator();
    if (!simulator || simulator->GetType() != Simulators::SimulatorType::kQCSim || network.GetNumHosts() != 1)
        return std::nullopt;
    const bool allowsStabilizer = network.GetOptimizeSimulator()
                                      ? network.OptimizationSimulatorExists(Simulators::SimulatorType::kQCSim, Simulators::SimulationType::kStabilizer)
                                      : simulator->GetSimulationType() == Simulators::SimulationType::kStabilizer;
    if (!allowsStabilizer)
        return std::nullopt;
    const auto bits = circuit->GetBits();
    const size_t qubits = std::max<size_t>(1, circuit->GetMaxQubitIndex() + 1);
    if (bits.empty() || qubits > network.GetNumQubitsForHost(0))
        return std::nullopt;
    const size_t width = std::max(network.GetNumClassicalBits(), *bits.rbegin() + 1);
    const auto plan = MaestroExecution::CompileReferenceSampler(circuit, qubits, width);
    if (!plan)
        return std::nullopt;
    auto outcomes = plan->SampleCounts(shots, seed ? *seed : Utils::RandomStream::FreshSeed());
    Network::INetwork<>::ExecuteResults counts;
    counts.reserve(outcomes.size());
    for (auto &[outcome, count] : outcomes)
        counts.emplace(std::move(outcome), count);
    return counts;
}

template <int Dimension> static Eigen::Matrix<std::complex<double>, Dimension, Dimension> ReadGateMatrix(const double *buffer)
{
    if (!buffer)
        throw std::invalid_argument("Null generic gate matrix");
    Eigen::Matrix<std::complex<double>, Dimension, Dimension> matrix;
    for (int row = 0; row < Dimension; ++row)
        for (int col = 0; col < Dimension; ++col)
        {
            const auto index = 2 * (row * Dimension + col);
            matrix(row, col) = {buffer[index], buffer[index + 1]};
        }
    return matrix;
}

extern "C"
{
    int MaestroGetStateVector(void *sim, double *interleaved, size_t capacity)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            const auto n = state.GetNumberOfQubits();
            const auto count = n ? Simulators::TensorQueries::DenseSize(n) : 0;
            if (capacity < count || (count && !interleaved))
                return 0;
            const auto values = state.GetStateVector();
            if (values.size() != count)
                return 0;
            for (size_t i = 0; i < count; ++i)
            {
                interleaved[2 * i] = values[i].real();
                interleaved[2 * i + 1] = values[i].imag();
            }
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroExpectationValueOperators(void *sim, const unsigned long int *qubits, size_t count, const double *matrices, double *real, double *imag)
    {
        if (!sim || !real || !imag || (count && (!qubits || !matrices)))
            return 0;
        try
        {
            Simulators::TensorQueries::Count(count);
            if (count > std::numeric_limits<size_t>::max() / 8)
                return 0;
            Types::qubits_vector targets;
            std::vector<Eigen::MatrixXcd> operators;
            targets.reserve(count);
            operators.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                targets.push_back(qubits[i]);
                operators.emplace_back(ReadGateMatrix<2>(matrices + 8 * i));
            }
            const auto value = static_cast<Simulators::ISimulator *>(sim)->ExpectationValueOperators(targets, operators);
            *real = value.real();
            *imag = value.imag();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroExpectationValues(void *sim, const char *const *paulis, size_t count, double *values, size_t capacity)
    {
        if (!sim || capacity < count || (count && (!paulis || !values)))
            return 0;
        try
        {
            std::vector<std::string> observables;
            observables.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                if (!paulis[i])
                    return 0;
                observables.emplace_back(paulis[i]);
            }
            const auto result = static_cast<Simulators::ISimulator *>(sim)->ExpectationValues(observables);
            if (result.size() != count)
                return 0;
            if (count)
                std::copy(result.begin(), result.end(), values);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroExpectationValuesComplex(void *sim, const char *const *paulis, size_t count, int normalized, double *real, double *imag, size_t capacity)
    {
        if (!sim || capacity < count || (count && (!paulis || !real || !imag)))
            return 0;
        try
        {
            std::vector<std::string> observables;
            observables.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                if (!paulis[i])
                    return 0;
                observables.emplace_back(paulis[i]);
            }
            const auto result = static_cast<Simulators::ISimulator *>(sim)->ExpectationValuesComplex(observables, normalized != 0);
            if (result.size() != count)
                return 0;
            for (size_t i = 0; i < count; ++i)
            {
                real[i] = result[i].real();
                imag[i] = result[i].imag();
            }
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroProbabilityBits(void *sim, const unsigned char *bits, size_t width, double *result)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!bits || !result || width != state.GetNumberOfQubits())
                return 0;
            *result = state.ProbabilityBits(std::vector<bool>(bits, bits + width));
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroDensityMatrixElementBits(void *sim, const unsigned char *row, const unsigned char *col, size_t width, double *real, double *imag)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!row || !col || !real || !imag || width != state.GetNumberOfQubits())
                return 0;
            const auto value = state.DensityMatrixElementBits(std::vector<bool>(row, row + width), std::vector<bool>(col, col + width));
            *real = value.real();
            *imag = value.imag();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroDensityMatrixTrace(void *sim, double *real, double *imag)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!real || !imag)
                return 0;
            const auto value = state.DensityMatrixTrace();
            *real = value.real();
            *imag = value.imag();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroExpectationValueComplex(void *sim, const char *pauli, int normalized, double *real, double *imag)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!pauli || !real || !imag)
                return 0;
            const auto value = state.ExpectationValueComplex(pauli, normalized != 0);
            *real = value.real();
            *imag = value.imag();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroGetDensityMatrix(void *sim, int normalized, double *interleaved, size_t capacity)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!interleaved)
                return 0;
            const auto n = state.GetNumberOfQubits();
            if (n > 13 || capacity < (size_t{2} << (2 * n)))
                return 0;
            const auto matrix = state.GetDensityMatrix(normalized != 0);
            for (Eigen::Index i = 0; i < matrix.size(); ++i)
            {
                interleaved[2 * i] = matrix.data()[i].real();
                interleaved[2 * i + 1] = matrix.data()[i].imag();
            }
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroApplyOperator(void *sim, const unsigned long int *qubits, size_t count, const double *interleaved, int normalize)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!qubits || !interleaved || count < 1 || count > 2)
                return 0;
            const size_t dim = size_t{1} << count;
            Eigen::MatrixXcd matrix(dim, dim);
            for (size_t i = 0; i < dim * dim; ++i)
                matrix.data()[i] = {interleaved[2 * i], interleaved[2 * i + 1]};
            state.ApplyOperator(Types::qubits_vector(qubits, qubits + count), matrix, normalize != 0);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroApplyKrausChannel(void *sim, const unsigned long int *qubits, size_t count, const double *interleaved, size_t operators)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!qubits || !interleaved || count < 1 || count > 2 || operators == 0)
                return 0;
            const size_t dim = size_t{1} << count;
            Simulators::QuantumChannel::KrausOperators kraus;
            kraus.reserve(operators);
            for (size_t k = 0; k < operators; ++k)
            {
                const double *entries = interleaved + 2 * dim * dim * k;
                Eigen::MatrixXcd matrix(dim, dim);
                for (size_t row = 0; row < dim; ++row)
                    for (size_t column = 0; column < dim; ++column)
                        matrix(row, column) = {entries[2 * (row * dim + column)], entries[2 * (row * dim + column) + 1]};
                kraus.push_back(std::move(matrix));
            }
            state.ApplyQuantumChannel(Types::qubits_vector(qubits, qubits + count), Simulators::QuantumChannel(kraus));
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroSupportsQuantumChannels(void *sim)
    {
        try
        {
            return sim && static_cast<Simulators::ISimulator *>(sim)->SupportsQuantumChannels() ? 1 : 0;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroSamplesQuantumChannels(void *sim)
    {
        try
        {
            return sim && static_cast<Simulators::ISimulator *>(sim)->SamplesQuantumChannels() ? 1 : 0;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroGetTrajectoryBlockStatistics(void *sim, uint64_t *unreadBlocks, uint64_t *rereadBlocks)
    {
        if (!sim || !unreadBlocks || !rereadBlocks)
            return 0;
        try
        {
            const auto value = static_cast<Simulators::ISimulator *>(sim)->GetGateFusionStatistics();
            *unreadBlocks = value.unreadBlocks;
            *rereadBlocks = value.rereadBlocks;
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroMoveAtBeginningOfChain(void *sim, const unsigned long int *qubits, size_t count)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (count && !qubits)
                return 0;
            Types::qubits_vector targets;
            if (count)
                targets.assign(qubits, qubits + count);
            state.MoveAtBeginningOfChain(targets);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroSampleCountsBits(void *sim, const unsigned long int *qubits, size_t width, size_t shots, unsigned char *outcomes, unsigned long long *counts,
                                size_t capacity, size_t *written)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!written)
                return 0;
            *written = 0;
            if (!shots || !width)
                return 1;
            if (!qubits || !outcomes || !counts || width > std::numeric_limits<size_t>::max() / shots || capacity < shots)
                return 0;
            const auto result = state.SampleCountsMany(Types::qubits_vector(qubits, qubits + width), shots);
            for (const auto &entry : result)
            {
                for (size_t i = 0; i < width; ++i)
                    outcomes[*written * width + i] = entry.first[i];
                counts[*written] = entry.second;
                ++*written;
            }
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroMeasureBits(void *sim, const unsigned long int *qubits, size_t width, unsigned char *outcomes)
    {
        if (!sim)
            return 0;
        try
        {
            auto &state = *static_cast<Simulators::ISimulator *>(sim);
            if (!qubits || !outcomes || !width)
                return 0;
            const auto result = state.MeasureMany(Types::qubits_vector(qubits, qubits + width));
            for (size_t i = 0; i < width; ++i)
                outcomes[i] = result[i];
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    unsigned GetGateFusionMaxQubits(void *sim)
    {
        if (!sim)
            return 0;
        try
        {
            return static_cast<Simulators::ISimulator *>(sim)->GetGateFusionMaxQubits();
        }
        catch (...)
        {
            return 0;
        }
    }

    int IsGateFusionEnabled(void *sim)
    {
        if (!sim)
            return 0;
        try
        {
            return static_cast<Simulators::ISimulator *>(sim)->IsGateFusionEnabled();
        }
        catch (...)
        {
            return 0;
        }
    }

    int MaestroGetTensorStatistics(void *sim, MaestroTensorStatistics *statistics)
    {
        if (!sim || !statistics)
            return 0;
        try
        {
            const auto &state = *static_cast<Simulators::ISimulator *>(sim);
            const auto stats = state.GetTensorStatistics();
            const auto peak = state.GetCurrentMaxBondDimension();
            MaestroTensorStatistics result{};
            result.batchedGates = stats.batchedGates;
            result.hasSquaredNorm = stats.squaredNorm.has_value();
            result.squaredNorm = stats.squaredNorm.value_or(0.);
            result.hasSamplingExcursion = stats.samplingExcursion.has_value();
            result.samplingExcursion = stats.samplingExcursion.value_or(0.);
            result.hasCacheUsageBytes = stats.cacheUsageBytes.has_value();
            result.cacheUsageBytes = stats.cacheUsageBytes.value_or(0);
            result.hasLastSvdAlgorithm = stats.lastSvdAlgorithm.has_value();
            result.lastSvdAlgorithm = stats.lastSvdAlgorithm.value_or(0);
            result.observingCuts = stats.observingCuts;
            if (stats.observingCuts)
            {
                result.cuts = stats.cuts;
                result.truncatedCuts = stats.truncatedCuts;
                result.incompleteCuts = stats.incompleteCuts;
                result.sumDiscardedWeight = stats.sumDiscardedWeight;
                result.maxDiscardedWeight = stats.maxDiscardedWeight;
            }
            result.hasPeakBond = peak != 0;
            result.peakBond = peak;
            *statistics = result;
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int GetGateFusionStatistics(void *sim, MaestroGateFusionStatistics *statistics)
    {
        if (!sim || !statistics)
            return 0;
        try
        {
            const auto value = static_cast<Simulators::ISimulator *>(sim)->GetGateFusionStatistics();
            *statistics = {value.submittedGates, value.backendGates, value.fusedBlocks};
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int ApplyGenericOneQubitGate(void *sim, unsigned long q0, const double *buffer)
    {
        if (!sim || !buffer)
            return 0;
        try
        {
            auto &simulator = *static_cast<Simulators::ISimulator *>(sim);
            const auto matrix = ReadGateMatrix<2>(buffer);
            Simulators::ValidateGenericGate(simulator, {q0}, matrix);
            simulator.ApplyGenericOneQubitGate(q0, matrix);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int ApplyGenericTwoQubitGate(void *sim, unsigned long q0, unsigned long q1, const double *buffer)
    {
        if (!sim || !buffer)
            return 0;
        try
        {
            auto &simulator = *static_cast<Simulators::ISimulator *>(sim);
            const auto matrix = ReadGateMatrix<4>(buffer);
            Simulators::ValidateGenericGate(simulator, {q0, q1}, matrix);
            simulator.ApplyGenericTwoQubitGate(q0, q1, matrix);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

    int ApplyGenericThreeQubitGate(void *sim, unsigned long q0, unsigned long q1, unsigned long q2, const double *buffer)
    {
        if (!sim || !buffer)
            return 0;
        try
        {
            auto &simulator = *static_cast<Simulators::ISimulator *>(sim);
            const auto matrix = ReadGateMatrix<8>(buffer);
            Simulators::ValidateGenericGate(simulator, {q0, q1, q2}, matrix);
            simulator.ApplyGenericThreeQubitGate(q0, q1, q2, matrix);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void *GetMaestroObject()
    {
        return InitializeMaestro(false);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void *GetMaestroObjectWithMute()
    {
        return InitializeMaestro(true);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long int CreateSimpleSimulator(int nrQubits)
    {
        if (!maestroInstance)
            return 0;

        return maestroInstance->CreateSimpleSimulator(nrQubits);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void DestroySimpleSimulator(unsigned long int simHandle)
    {
        if (!maestroInstance || simHandle == 0)
            return;

        maestroInstance->DestroySimpleSimulator(simHandle);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int RemoveAllOptimizationSimulatorsAndAdd(unsigned long int simHandle, int simType, int simExecType)
    {
        if (!maestroInstance || simHandle == 0)
            return 0;

        return maestroInstance->RemoveAllOptimizationSimulatorsAndAdd(simHandle, static_cast<Simulators::SimulatorType>(simType),
                                                                      static_cast<Simulators::SimulationType>(simExecType));
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int AddOptimizationSimulator(unsigned long int simHandle, int simType, int simExecType)
    {
        if (!maestroInstance || simHandle == 0)
            return 0;

        return maestroInstance->AddOptimizationSimulator(simHandle, static_cast<Simulators::SimulatorType>(simType),
                                                         static_cast<Simulators::SimulationType>(simExecType));
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        char *SimpleExecute(unsigned long int simpleSim, const char *circuitStr, const char *jsonConfig)
    {
        if (simpleSim == 0 || !circuitStr || !jsonConfig || !maestroInstance)
            return nullptr;

        auto network = maestroInstance->GetSimpleSimulator(simpleSim);

        // step 1: Parse the JSON circuit and configuration strings
        // convert the JSON circuit into a Circuit object

        // I'm unsure here on how it deals with the classical registers, more
        // precisely with stuff like "other_measure_name" and "meas" (see below) since
        // in the example it seems to just use the cbit number

        // This is the json format:
        // {"instructions":
        // [{"name": "h", "qubits": [0], "params": []},
        // {"name": "cx", "qubits": [0, 1], "params": []},
        // {"name": "rx", "qubits": [0], "params": [0.39528385768119634]},
        // {"name": "measure", "qubits": [0], "memory": [0]}],
        //
        // "num_qubits": 2, "num_clbits": 4,
        // "quantum_registers": {"q": [0, 1]},
        // "classical_registers": {"c": [0, 1], "other_measure_name": [2], "meas":
        // [3]}}

        auto circuit = ParseLegacyCircuit(circuitStr);
        if (!circuit)
            return nullptr;

        const auto configJson = Json::JsonParserMaestro<>::ParseString(jsonConfig);
        if (!ConfigureLegacyTrajectories(*network, configJson))
            return nullptr;
        if (!ConfigureLegacyRouting(*network, configJson))
            return nullptr;
        if (!ConfigureLegacySeed(*network, configJson))
            return nullptr;
        std::string countsPolicy;
        if (!ParseLegacyCountsPolicy(configJson, countsPolicy))
            return nullptr;

        size_t nrShots = 1;
        if (configJson.is_object())
        {
            const auto configObject = configJson.as_object();
            // get whatever else is needed from the configuration
            // maybe simulator type, allowed simulator types, bond dimension limit, etc.

            // execute the circuit in the network object
            if (configObject.contains("shots") && configObject.at("shots").is_number())
            {
                auto number = configObject.at("shots");
                nrShots = number.is_int64() ? (size_t)number.as_int64() : (size_t)number.as_uint64();
            }
        }

        bool configured = false;
        const std::string gpuDevice = Json::JsonParserMaestro<>::GetConfigString("gpu_device", configJson);
        if (!gpuDevice.empty())
        {
            Simulators::Configuration::ParseGpuDevice(gpuDevice);
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("gpu_device", gpuDevice.c_str());
        }

        const std::string maxBondDim = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_max_bond_dimension", configJson);
        if (!maxBondDim.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_max_bond_dimension", maxBondDim.c_str());
        }

        const std::string singularValueThreshold = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_truncation_threshold", configJson);
        if (!singularValueThreshold.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_truncation_threshold", singularValueThreshold.c_str());
        }

        const std::string truncationMode = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_truncation_mode", configJson);
        if (!truncationMode.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_truncation_mode", truncationMode.c_str());
        }

        const std::string mpsSample = Json::JsonParserMaestro<>::GetConfigString("mps_sample_measure_algorithm", configJson);
        if (!mpsSample.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("mps_sample_measure_algorithm", mpsSample.c_str());
        }

        if (!ConfigureLegacyTuning(*network, configJson, configured) || !ConfigureLegacyExtendedStabilizer(*network, configJson, configured))
            return nullptr;

        if (configured || !network->GetSimulator())
        {
            const auto current = network->GetSimulator();
            if (current && !network->GetOptimizeSimulator())
                network->CreateSimulator(current->GetType(), current->GetSimulationType());
            else
                network->CreateSimulator();
        }

        // TODO: get from config the allowed simulators types and so on, if set
        auto start = std::chrono::high_resolution_clock::now();
        auto frames = LegacyFrameCounts(*network, circuit, nrShots, countsPolicy, configJson);
        network->Configure("counts_policy", countsPolicy.c_str());
        auto results = frames ? std::move(*frames) : network->RepeatedExecuteOnHost(circuit, 0, nrShots);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> duration = end - start;
        double time_taken = duration.count();
        std::string timeStr = std::to_string(time_taken);

        // convert the results into a JSON string
        // allocate memory for the result string and copy the JSON result into it
        // return the result string

        boost::json::object jsonResult;
        jsonResult.reserve(results.size());

        for (auto &result : results)
        {
            boost::json::string bits;
            bits.reserve(result.first.size());
            for (const auto bit : result.first)
                bits.append(bit ? "1" : "0");

            jsonResult.emplace(std::move(bits), std::move(result.second));
        }

        boost::json::object response;
        response.reserve(4);

        response.emplace("counts", std::move(jsonResult));
        const auto trajectory = network->GetSimulator() ? network->GetSimulator()->GetConfiguration("trajectory_policy") : std::string();
        response.emplace("trajectory_policy", trajectory.empty() ? "shot_v1" : trajectory);
        response.emplace("time_taken", timeStr);
        // Frames run no simulator: report the stabilizer they stand in for.
        response.emplace("gate_fusion", boost::json::object{{"enabled", frames ? false : network->WasGateFusionEnabled()},
                                                            {"max_qubits", frames ? 0 : network->GetLastGateFusionMaxQubits()}});
        if (frames)
            response.emplace("sampling_strategy", "reference_frame_v1");

        auto simulatorType = frames ? Simulators::SimulatorType::kQCSim : network->GetLastSimulatorType();

        switch (simulatorType)
        {
#ifndef NO_QISKIT_AER
        case Simulators::SimulatorType::kQiskitAer:
            response.emplace("simulator", "aer");
            break;
#endif
        case Simulators::SimulatorType::kQCSim:
            response.emplace("simulator", "qcsim");
            break;
#ifndef NO_QISKIT_AER
        case Simulators::SimulatorType::kCompositeQiskitAer:
            response.emplace("simulator", "composite_aer");
            break;
#endif
        case Simulators::SimulatorType::kCompositeQCSim:
            response.emplace("simulator", "composite_qcsim");
            break;
        case Simulators::SimulatorType::kQuestSim:
            response.emplace("simulator", "quest");
            break;
#ifdef __linux__
        case Simulators::SimulatorType::kDistGpuSim:
            response.emplace("simulator", "distributed_gpu_simulator");
            break;
        case Simulators::SimulatorType::kDistMpiGpuSim:
            response.emplace("simulator", "distributed_mpi_gpu_simulator");
            break;
        case Simulators::SimulatorType::kGpuSim:
            response.emplace("simulator", "gpu_simulator");
            response.emplace("gpu_device", network->GetLastGpuDevice());
            break;
#endif
        default:
            response.emplace("simulator", "unknown");
            break;
        }

        auto simulationType = frames ? Simulators::SimulationType::kStabilizer : network->GetLastSimulationType();
        switch (simulationType)
        {
        case Simulators::SimulationType::kStatevector:
            response.emplace("method", "statevector");
            break;
        case Simulators::SimulationType::kMatrixProductState:
            response.emplace("method", "matrix_product_state");
            break;
        case Simulators::SimulationType::kStabilizer:
            response.emplace("method", "stabilizer");
            break;
        case Simulators::SimulationType::kTensorNetwork:
            response.emplace("method", "tensor_network");
            break;
        case Simulators::SimulationType::kPauliPropagator:
            response.emplace("method", "pauli_propagation");
            break;
        case Simulators::SimulationType::kExtendedStabilizer:
            response.emplace("method", "extended_stabilizer");
            break;
        case Simulators::SimulationType::kPathIntegral:
            response.emplace("method", "path_integral");
            break;
        case Simulators::SimulationType::kDensityMatrix:
            response.emplace("method", "density_matrix");
            break;
        default:
            response.emplace("method", "unknown");
            break;
        }

        const std::string responseStr = boost::json::serialize(response);
        const size_t responseSize = responseStr.length();
        char *result = new char[responseSize + 1];

        const char *responseData = responseStr.c_str();
        std::copy(responseData, responseData + responseSize, result);

        result[responseSize] = 0; // ensure null-termination

        return result;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        char *SimpleEstimate(unsigned long int simpleSim, const char *circuitStr, const char *observableStr, const char *jsonConfig)
    {
        if (simpleSim == 0 || !circuitStr || !observableStr || !jsonConfig || !maestroInstance)
            return nullptr;

        auto network = maestroInstance->GetSimpleSimulator(simpleSim);

        auto circuit = ParseLegacyCircuit(circuitStr);
        if (!circuit)
            return nullptr;

        const auto configJson = Json::JsonParserMaestro<>::ParseString(jsonConfig);
        if (!ConfigureLegacyTrajectories(*network, configJson))
            return nullptr;
        if (!ConfigureLegacyRouting(*network, configJson))
            return nullptr;
        if (!ConfigureLegacySeed(*network, configJson))
            return nullptr;

        bool configured = false;
        const std::string gpuDevice = Json::JsonParserMaestro<>::GetConfigString("gpu_device", configJson);
        if (!gpuDevice.empty())
        {
            Simulators::Configuration::ParseGpuDevice(gpuDevice);
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("gpu_device", gpuDevice.c_str());
        }

        const std::string maxBondDim = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_max_bond_dimension", configJson);
        if (!maxBondDim.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_max_bond_dimension", maxBondDim.c_str());
        }

        const std::string singularValueThreshold = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_truncation_threshold", configJson);
        if (!singularValueThreshold.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_truncation_threshold", singularValueThreshold.c_str());
        }

        const std::string truncationMode = Json::JsonParserMaestro<>::GetConfigString("matrix_product_state_truncation_mode", configJson);
        if (!truncationMode.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("matrix_product_state_truncation_mode", truncationMode.c_str());
        }

        const std::string mpsSample = Json::JsonParserMaestro<>::GetConfigString("mps_sample_measure_algorithm", configJson);
        if (!mpsSample.empty())
        {
            configured = true;
            if (network->GetSimulator())
                network->GetSimulator()->Clear();
            network->Configure("mps_sample_measure_algorithm", mpsSample.c_str());
        }

        if (!ConfigureLegacyTuning(*network, configJson, configured) || !ConfigureLegacyExtendedStabilizer(*network, configJson, configured))
            return nullptr;

        if (configured || !network->GetSimulator())
        {
            const auto current = network->GetSimulator();
            if (current && !network->GetOptimizeSimulator())
                network->CreateSimulator(current->GetType(), current->GetSimulationType());
            else
                network->CreateSimulator();
        }

        // Split observableStr by ';'
        std::vector<std::string> paulis;
        std::string obsStr(observableStr);
        std::stringstream ss(obsStr);
        std::string item;
        while (std::getline(ss, item, ';'))
        {
            if (!item.empty())
                paulis.push_back(item);
        }

        auto start = std::chrono::high_resolution_clock::now();
        std::vector<double> expectations;
        try
        {
            expectations = network->ExecuteOnHostExpectations(circuit, 0, paulis);
        }
        catch (const std::exception &)
        {
            return nullptr;
        }
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> duration = end - start;
        double time_taken = duration.count();
        std::string timeStr = std::to_string(time_taken);

        boost::json::object response;
        response.reserve(4);

        boost::json::array jsonExpectations;
        jsonExpectations.reserve(expectations.size());
        for (double val : expectations)
        {
            jsonExpectations.push_back(val);
        }

        response.emplace("expectation_values", std::move(jsonExpectations));
        response.emplace("time_taken", timeStr);
        response.emplace("gate_fusion",
                         boost::json::object{{"enabled", network->WasGateFusionEnabled()}, {"max_qubits", network->GetLastGateFusionMaxQubits()}});

        auto simulatorType = network->GetLastSimulatorType();

        switch (simulatorType)
        {
#ifndef NO_QISKIT_AER
        case Simulators::SimulatorType::kQiskitAer:
            response.emplace("simulator", "aer");
            break;
#endif
        case Simulators::SimulatorType::kQCSim:
            response.emplace("simulator", "qcsim");
            break;
        case Simulators::SimulatorType::kQuestSim:
            response.emplace("simulator", "quest");
            break;
#ifndef NO_QISKIT_AER
        case Simulators::SimulatorType::kCompositeQiskitAer:
            response.emplace("simulator", "composite_aer");
            break;
#endif
        case Simulators::SimulatorType::kCompositeQCSim:
            response.emplace("simulator", "composite_qcsim");
            break;
#ifdef __linux__
        case Simulators::SimulatorType::kDistGpuSim:
            response.emplace("simulator", "distributed_gpu_simulator");
            break;
        case Simulators::SimulatorType::kDistMpiGpuSim:
            response.emplace("simulator", "distributed_mpi_gpu_simulator");
            break;
        case Simulators::SimulatorType::kGpuSim:
            response.emplace("simulator", "gpu_simulator");
            response.emplace("gpu_device", network->GetLastGpuDevice());
            break;
#endif
        default:
            response.emplace("simulator", "unknown");
            break;
        }

        auto simulationType = network->GetLastSimulationType();
        switch (simulationType)
        {
        case Simulators::SimulationType::kStatevector:
            response.emplace("method", "statevector");
            break;
        case Simulators::SimulationType::kMatrixProductState:
            response.emplace("method", "matrix_product_state");
            break;
        case Simulators::SimulationType::kStabilizer:
            response.emplace("method", "stabilizer");
            break;
        case Simulators::SimulationType::kTensorNetwork:
            response.emplace("method", "tensor_network");
            break;
        case Simulators::SimulationType::kPauliPropagator:
            response.emplace("method", "pauli_propagation");
            break;
        case Simulators::SimulationType::kExtendedStabilizer:
            response.emplace("method", "extended_stabilizer");
            break;
        case Simulators::SimulationType::kPathIntegral:
            response.emplace("method", "path_integral");
            break;
        case Simulators::SimulationType::kDensityMatrix:
            response.emplace("method", "density_matrix");
            break;
        default:
            response.emplace("method", "unknown");
            break;
        }

        const std::string responseStr = boost::json::serialize(response);
        const size_t responseSize = responseStr.length();
        char *result = new char[responseSize + 1];

        const char *responseData = responseStr.c_str();
        std::copy(responseData, responseData + responseSize, result);

        result[responseSize] = 0; // ensure null-termination

        return result;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void FreeResult(char *result)
    {
        if (result)
            delete[] result;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long int CreateSimulator(int simType, int simExecType)
    {
        if (!maestroInstance)
            return 0;

        return maestroInstance->CreateSimulator(static_cast<Simulators::SimulatorType>(simType), static_cast<Simulators::SimulationType>(simExecType));
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void *GetSimulator(unsigned long int simHandle)
    {
        if (!maestroInstance || simHandle == 0)
            return nullptr;
        return maestroInstance->GetSimulator(simHandle);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void DestroySimulator(unsigned long int simHandle)
    {
        if (!maestroInstance || simHandle == 0)
            return;
        maestroInstance->DestroySimulator(simHandle);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyX(void *sim, int qubit)
    {
        if (!sim)
            return 0;

        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyX(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyY(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyY(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyZ(void *sim, int qubit)
    {
        if (!sim)
            return 0;

        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyZ(qubit);
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyH(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyH(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyS(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyS(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplySDG(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplySDG(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyT(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyT(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyTDG(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyTDG(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplySX(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplySx(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplySXDG(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplySxDAG(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyK(void *sim, int qubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyK(qubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyP(void *sim, int qubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyP(qubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyRx(void *sim, int qubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyRx(qubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyRy(void *sim, int qubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyRy(qubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyRz(void *sim, int qubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyRz(qubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyU(void *sim, int qubit, double theta, double phi, double lambda, double gamma)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyU(qubit, theta, phi, lambda, gamma);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCX(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCX(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCY(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCY(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCZ(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCZ(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCH(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCH(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCSX(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCSx(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCSXDG(void *sim, int controlQubit, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCSxDAG(controlQubit, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCP(void *sim, int controlQubit, int targetQubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCP(controlQubit, targetQubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCRx(void *sim, int controlQubit, int targetQubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCRx(controlQubit, targetQubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCRy(void *sim, int controlQubit, int targetQubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCRy(controlQubit, targetQubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCRz(void *sim, int controlQubit, int targetQubit, double theta)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCRz(controlQubit, targetQubit, theta);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCCX(void *sim, int controlQubit1, int controlQubit2, int targetQubit)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCCX(controlQubit1, controlQubit2, targetQubit);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplySwap(void *sim, int qubit1, int qubit2)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplySwap(qubit1, qubit2);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCSwap(void *sim, int controlQubit, int qubit1, int qubit2)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCSwap(controlQubit, qubit1, qubit2);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyCU(void *sim, int controlQubit, int targetQubit, double theta, double phi, double lambda, double gamma)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->ApplyCU(controlQubit, targetQubit, theta, phi, lambda, gamma);

        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int InitializeSimulator(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->Initialize();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ResetSimulator(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->Reset();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ConfigureSimulator(void *sim, const char *key, const char *value)
    {
        if (!sim || !key || !value)
            return 0;
        try
        {
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            if (const auto *option = Simulators::FindTuningOption(key))
            {
                if (!option->Applies(simulator->GetType(), simulator->GetSimulationType()))
                    return 0;
                option->Validate(value);
            }
            simulator->Configure(key, value);
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        char *GetConfiguration(void *sim, const char *key)
    {
        if (!sim || !key)
            return nullptr;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        std::string value = simulator->GetConfiguration(key);
        if (value.empty())
            return nullptr;
        // allocate memory for the result string and copy the configuration value into
        // it
        const size_t valueSize = value.length();
        char *result = new char[valueSize + 1];
        std::copy(value.c_str(), value.c_str() + valueSize, result);
        result[valueSize] = 0; // ensure null-termination
        return result;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long int AllocateQubits(void *sim, unsigned long int nrQubits)
    {
        if (!sim || nrQubits == 0)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        const size_t res = simulator->AllocateQubits(nrQubits);

        return static_cast<unsigned long int>(res);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long int GetNumberOfQubits(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        const size_t res = simulator->GetNumberOfQubits();
        return static_cast<unsigned long int>(res);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ClearSimulator(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->Clear();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long long int Measure(void *sim, const unsigned long int *qubits, unsigned long int nrQubits)
    {
        if (!sim || !qubits || nrQubits == 0)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        Types::qubits_vector qubitVector(qubits, qubits + nrQubits);
        const size_t res = simulator->Measure(qubitVector);
        return static_cast<unsigned long long int>(res);
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int ApplyReset(void *sim, const unsigned long int *qubits, unsigned long int nrQubits)
    {
        if (!sim || !qubits || nrQubits == 0)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        Types::qubits_vector qubitVector(qubits, qubits + nrQubits);
        simulator->ApplyReset(qubitVector);
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        double Probability(void *sim, unsigned long long int outcome)
    {
        try
        {
            if (!sim)
                return 0.0;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            const double res = simulator->Probability(outcome);
            return res;
        }
        catch (...)
        {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void FreeDoubleVector(double *vec)
    {
        if (vec)
            delete[] vec;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        void FreeULLIVector(unsigned long long int *vec)
    {
        if (vec)
            delete[] vec;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        double *Amplitude(void *sim, unsigned long long int outcome)
    {
        try
        {
            if (!sim)
                return nullptr;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            const std::complex<double> amp = simulator->Amplitude(outcome);

            double *result = new double[2];
            result[0] = amp.real();
            result[1] = amp.imag();
            return result;
        }
        catch (...)
        {
            return nullptr;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        double *AllProbabilities(void *sim)
    {
        try
        {
            if (!sim)
                return nullptr;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            const auto probabilities = simulator->AllProbabilities();

            double *result = new double[probabilities.size()];
            std::copy(probabilities.begin(), probabilities.end(), result);
            return result;
        }
        catch (...)
        {
            return nullptr;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        double *Probabilities(void *sim, const unsigned long long int *qubits, unsigned long int nrQubits)
    {
        try
        {
            if (!sim || !qubits || nrQubits == 0)
                return nullptr;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            Types::qubits_vector qubitVector(qubits, qubits + nrQubits);
            const auto probabilities = simulator->Probabilities(qubitVector);

            double *result = new double[probabilities.size()];
            std::copy(probabilities.begin(), probabilities.end(), result);
            return result;
        }
        catch (...)
        {
            return nullptr;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        double *MarginalProbabilities(void *sim, const unsigned long long int *qubits, unsigned long int nrQubits)
    {
        try
        {
            // No qubits is a selection too: its one value is the total probability of the state.
            if (!sim || (!qubits && nrQubits != 0))
                return nullptr;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            Types::qubits_vector qubitVector;
            if (nrQubits != 0)
                qubitVector.assign(qubits, qubits + nrQubits);
            const auto probabilities = simulator->MarginalProbabilities(qubitVector);

            double *result = new double[probabilities.size()];
            std::copy(probabilities.begin(), probabilities.end(), result);
            return result;
        }
        catch (...)
        {
            return nullptr;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long long int *SampleCounts(void *sim, const unsigned long long int *qubits, unsigned long int nrQubits, unsigned long int shots)
    {
        try
        {
            if (!sim || !qubits || nrQubits == 0 || shots == 0)
                return nullptr;

            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            Types::qubits_vector qubitVector(qubits, qubits + nrQubits);
            const auto counts = simulator->SampleCounts(qubitVector, shots);

            unsigned long long int *result = new unsigned long long int[counts.size() * 2];
            size_t index = 0;
            for (const auto &count : counts)
            {
                result[index] = count.first; // outcome
                ++index;
                result[index] = count.second; // count
                ++index;
            }
            return result;
        }
        catch (...)
        {
            return nullptr;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int GetSimulatorType(void *sim)
    {
        if (!sim)
            return -1;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        return static_cast<int>(simulator->GetType());
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int GetSimulationType(void *sim)
    {
        if (!sim)
            return -1;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        return static_cast<int>(simulator->GetSimulationType());
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int FlushSimulator(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->Flush();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int SaveStateToInternalDestructive(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->SaveStateToInternalDestructive();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int RestoreInternalDestructiveSavedState(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->RestoreInternalDestructiveSavedState();
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int SaveState(void *sim)
    {
        try
        {
            if (!sim)
                return 0;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            simulator->SaveState();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int RestoreState(void *sim)
    {
        try
        {
            if (!sim)
                return 0;
            auto simulator = static_cast<Simulators::ISimulator *>(sim);
            simulator->RestoreState();
            return 1;
        }
        catch (...)
        {
            return 0;
        }
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int SetMultithreading(void *sim, int multithreading)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        simulator->SetMultithreading(multithreading != 0);
        return 1;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int GetMultithreading(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        return simulator->GetMultithreading() ? 1 : 0;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        int IsQcsim(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        return simulator->IsQcsim() ? 1 : 0;
    }

#ifdef _WIN32
    __declspec(dllexport)
#endif
        unsigned long long int MeasureNoCollapse(void *sim)
    {
        if (!sim)
            return 0;
        auto simulator = static_cast<Simulators::ISimulator *>(sim);
        return static_cast<unsigned long long int>(simulator->MeasureNoCollapse());
    }
}
