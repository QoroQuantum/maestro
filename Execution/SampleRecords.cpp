#include "SampleRecords.h"
#include "ExtendedFrameSampler.h"
#include "NetworkTerminal.h"
#include "TerminalPopulations.h"
#include "TerminalSampling.h"

#include "../Utils/Threads/RealizationWorkers.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace MaestroExecution
{
namespace
{
// A worker's simulator for direct rows: one register, allocated exactly once,
// on which every realization runs without per-realization network setup.
class RawSamplingSession
{
  public:
    // qubits is the register a circuit may touch, including noise spectators.
    RawSamplingSession(size_t qubits, const SimulatorConfig &config, bool multithreading)
        : registerQubits(std::max<size_t>(1, qubits)), optimizeCircuit(EffectiveOptimizeCircuit(config) && MergingChangesResults(config.simulation_type))
    {
        if (registerQubits > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Circuit width exceeds the simulator limit");
        GetMaestroObjectWithMute();
        handle = CreateSimpleSimulator(static_cast<int>(registerQubits));
        if (!handle)
            throw std::runtime_error("Failed to create sampling simulator");
        try
        {
            auto fixed = config;
            fixed.fixed_backend = true;
            // A default network simulator also allocates each host's entangled
            // qubit: one idle qubit doubles statevector and quadruples density-
            // matrix work. Allocate the circuit's register exactly, once.
            auto network = ConfigureNetwork(handle, fixed, registerQubits);
            if (!network || !(simulator = network->GetSimulator()))
                throw std::runtime_error("Requested sampling backend is unavailable");
            simulator->SetMultithreading(multithreading);
        }
        catch (...)
        {
            DestroySimpleSimulator(handle);
            throw;
        }
    }

    ~RawSamplingSession()
    {
        // The network owns the simulator; release ours before the handle.
        simulator.reset();
        if (handle)
            DestroySimpleSimulator(handle);
    }

    RawSamplingSession(const RawSamplingSession &) = delete;
    RawSamplingSession &operator=(const RawSamplingSession &) = delete;

    void Sample(const RecordCircuitPtr &circuit, size_t shots, std::optional<uint64_t> seed, uint8_t *output, size_t width)
    {
        if (seed)
            simulator->SetSeed(*seed);
        // Classical Random operations own mutable generators, including nested
        // and conditional operations. Never mutate generators in the input.
        auto execution_circuit = CloneSamplingCircuitForExecution(circuit, seed);
        // The network executor runs an optimized copy of every circuit. Merging
        // gates can change more than rounding (MergingChangesResults); there,
        // run the same circuit. Optimize replaces operations rather than
        // editing them and never enters nested circuits, so a new container
        // suffices to leave the caller's circuit unchanged.
        if (optimizeCircuit)
        {
            auto optimized = std::make_shared<Circuits::Circuit<double>>(execution_circuit->GetOperations());
            optimized->OptimizeForSampling(simulator->GetShotPrefixPolicy().writtenMeasurements);
            execution_circuit = std::move(optimized);
        }
        // Nested circuits share the enclosing classical state, so inlining them
        // changes no result; their terminal measurements and gates then take
        // part in terminal sampling and prefix sharing (after optimization,
        // which never entered them).
        if (execution_circuit->HasCompositeOperations())
            execution_circuit = execution_circuit->InlinedComposites();
        if (!execution_circuit->GetOperations().empty() && execution_circuit->GetMaxQubitIndex() >= registerQubits)
            throw std::runtime_error("Sampling circuit touches qubit " + std::to_string(execution_circuit->GetMaxQubitIndex()) + " outside its " +
                                     std::to_string(registerQubits) + "-qubit register");
        Circuits::OperationState state(width);
        // A single shot keeps its trajectory, so one-shot noisy realizations
        // retain their seeded rows.
        if (shots > 1 && CanSampleTerminal(*execution_circuit, *simulator, width, true))
        {
            simulator->Reset();
            SamplePreparedTerminal(
                *execution_circuit, simulator, shots, state, seed,
                [&](size_t row, const Circuits::OperationState &sample) {
                    const auto &bits = sample.GetAllBits();
                    for (size_t bit = 0; bit < width; ++bit)
                        output[row * width + bit] = bit < bits.size() && bits[bit];
                },
                &maxBondDimension, true);
            ++terminalCalls;
            return;
        }
        // ExecuteNonMeasurements shares only deterministic work from this fresh
        // zero register. A pure-state reset after its wire was used stays in
        // the per-shot suffix, together with operations depending on it.
        bool reusePrefix = shots > 1;
        auto suffix = execution_circuit;
        if (reusePrefix)
        {
            simulator->Reset();
            simulator->SetGatesCounter(0);
            auto executed = execution_circuit->ExecuteNonMeasurements(simulator, state, &maxBondDimension);
            const size_t prefix_operations =
                execution_circuit->GetOperations().size() - executed.size() + static_cast<size_t>(std::count(executed.begin(), executed.end(), true));
            if (prefix_operations == 0)
                reusePrefix = false; // nothing to share: a saved |0> only adds a state copy per shot
            else
            {
                suffix = execution_circuit->RemoveExecutedOperations(executed);
                simulator->SaveState();
            }
        }
        for (size_t shot = 0; shot < shots; ++shot)
        {
            if (reusePrefix)
                simulator->RestoreState();
            else
                simulator->Reset();
            simulator->SetGatesCounter(0);
            state.Reset();
            suffix->ExecutePhysicalOperations(simulator, state, &maxBondDimension);
            const auto &bits = state.GetAllBits();
            for (size_t bit = 0; bit < width; ++bit)
                output[shot * width + bit] = bit < bits.size() && bits[bit];
        }
        ++trajectoryCalls;
    }

    size_t MaxBondDimension() const
    {
        return maxBondDimension;
    }

    // Calls sampled from one prepared state, and calls replayed shot by shot.
    size_t TerminalCalls() const
    {
        return terminalCalls;
    }

    size_t TrajectoryCalls() const
    {
        return trajectoryCalls;
    }

    const std::shared_ptr<Simulators::ISimulator> &Simulator() const
    {
        return simulator;
    }

  private:
    // Circuit optimization merges and cancels gates. On the exact dense
    // methods that changes only floating-point rounding, so their direct
    // sessions skip its cost (about 40 us per realization of a 400-gate
    // circuit). Elsewhere it changes results or admissibility: path-integral
    // pruning and MPS/MPO truncation act per gate, extended-stabilizer cost
    // follows the T count, and T;T becomes a Clifford S the stabilizer accepts.
    static bool MergingChangesResults(Simulators::SimulationType method)
    {
        return method != Simulators::SimulationType::kStatevector && method != Simulators::SimulationType::kDensityMatrix;
    }

    unsigned long handle = 0;
    size_t registerQubits;
    bool optimizeCircuit;
    std::shared_ptr<Simulators::ISimulator> simulator;
    size_t maxBondDimension = 0;
    size_t terminalCalls = 0;
    size_t trajectoryCalls = 0;
};

// Expand a stable outcome order into independently permuted complete rows.
// This preserves the sampled multiset and correlations without allocating a
// second matrix. Each prefix is a uniform subsample of this realization.
void CopyCountSamples(const SamplingResult &result, uint8_t *output, size_t shots, size_t width, std::optional<uint64_t> seed)
{
    const auto order = SampleRowOrder::Permutation(shots, seed, SampleRowOrder::kHistogramStream);
    using Outcome = Network::INetwork<double>::ExecuteResults::value_type;
    std::vector<const Outcome *> outcomes;
    outcomes.reserve(result.counts.size());
    for (const auto &outcome : result.counts)
        outcomes.push_back(&outcome);
    std::sort(outcomes.begin(), outcomes.end(), [](const Outcome *a, const Outcome *b) { return a->first < b->first; });
    size_t row = 0;
    for (const auto *outcome : outcomes)
        for (size_t copy = 0; copy < outcome->second; ++copy)
        {
            if (row >= shots)
                throw std::runtime_error("Sampling returned too many shots");
            const auto &bits = outcome->first;
            for (size_t bit = 0; bit < width; ++bit)
                output[order[row] * width + bit] = bit < bits.size() && bits[bit];
            ++row;
        }
    if (row != shots)
        throw std::runtime_error("Sampling returned an incomplete shot matrix");
}

// Runs batched extended-stabilizer frames under the realization schedule.
// The scalar backend has no bounded state size, so its realizations run on one
// worker; a frame batch is bounded by its amplitude budget, which lets batches
// share the realization memory budget across workers (at most 16 by default,
// as for realization workers). The budget is soft, as for scalar
// trajectories: a shot that alone exceeds it runs by itself beyond it rather
// than on scalar trajectories, which would draw it again (and only the shots
// whose outcomes made them large).
bool RunExtendedFrames(const ExtendedFrameSampler &plan, const SimulatorConfig &config, size_t shots, size_t realizations, ExtendedFrameSampler::Seeds seeds,
                       bool rows, std::vector<uint8_t> &samples, FrameOutcomes &counts)
{
    return plan.SampleWithin(shots, realizations, seeds, rows, EffectiveMaxSimulators(config).value_or(0), RealizationBudgetMB(config), samples, counts, true);
}

void RecordFusion(ShotRecords &records, const Simulators::ISimulator &simulator)
{
    records.gate_fusion = records.gate_fusion || simulator.IsGateFusionEnabled();
    records.gate_fusion_max_qubits = std::max<size_t>(records.gate_fusion_max_qubits, simulator.GetGateFusionMaxQubits());
}

void RecordFusion(ShotRecords &records, const SamplingResult &result)
{
    records.gate_fusion = records.gate_fusion || result.gate_fusion;
    records.gate_fusion_max_qubits = std::max(records.gate_fusion_max_qubits, result.gate_fusion_max_qubits);
    if (result.gpu_device >= 0)
        records.gpu_device = result.gpu_device;
}

TerminalChannels FindTerminalPopulationLayer(const RecordCircuitPtr &circuit, bool written, bool fresh_register = true)
{
    auto layer = SplitTerminalChannels(circuit, written);
    size_t measured = 0;
    if (!layer.prefix || layer.prefix->HasOpsAfterMeasurementsWithWidth(false, measured, written) || !measured ||
        HasStochasticEvolution(layer.prefix, false, fresh_register) ||
        std::all_of(layer.channels.begin(), layer.channels.end(), [](const auto &op) { return op->IsDeterministic(); }))
        return {};
    return layer;
}

bool CompileTerminalPopulations(const TerminalChannels &layer, bool written, TerminalPopulations &populations)
{
    Circuits::OperationState dry;
    const auto mask = layer.prefix->ExecuteNonMeasurements(nullptr, dry);
    const auto measurements = layer.prefix->GetTerminalReadout(mask, false, written);
    return populations.Compile(layer, measurements->GetQubits());
}

TerminalSampler TerminalPopulationSampler(const TerminalPopulations &populations, Simulators::ISimulator &simulator, size_t shots, uint64_t seed,
                                          std::optional<uint64_t> noise_seed = std::nullopt)
{
    if (populations.IsIdentity())
        return [&simulator, shots](const Types::qubits_vector &qubits) {
            return Simulators::FactoryBackends::SamplePreparedStatevector(simulator, qubits, shots);
        };
    const uint64_t channel_seed = Utils::RandomStream::Derive(noise_seed ? JoinNoiseSeed(seed, *noise_seed) : seed, 0x5445524d4348414eULL);
    return [&populations, &simulator, shots, channel_seed](const Types::qubits_vector &qubits) {
        return populations.Sample(simulator, qubits, shots, channel_seed);
    };
}
} // namespace

bool HasCheckpointTerminalPopulations(const RecordCircuitPtr &circuit, const Simulators::ISimulator &simulator, size_t classical_width)
{
    const bool written = simulator.GetShotPrefixPolicy().writtenMeasurements;
    auto layer = FindTerminalPopulationLayer(circuit, written, false);
    TerminalPopulations populations;
    return layer.prefix && CanSampleTerminal(*layer.prefix, simulator, classical_width, false) && CompileTerminalPopulations(layer, written, populations);
}

bool SampleCheckpointTerminal(const RecordCircuitPtr &circuit, const std::shared_ptr<Simulators::ISimulator> &simulator, const SimulatorConfig &config,
                              size_t shots, Circuits::OperationState &state, std::optional<uint64_t> seed, const TerminalRowSink &write,
                              size_t *maxBondDimension, const TerminalCountSink &writeCounts)
{
    if (shots < 2 || !PreservesSavedStateWhileSampling(*simulator, EffectiveCountsPolicy(config) == "legacy"))
        return false;
    if (SamplePreparedTerminal(*circuit, simulator, shots, state, seed, write, maxBondDimension, false, writeCounts))
        return true;
    if (!AllowsTerminalPopulationSampling(config))
        return false;
    const bool written = UsesWrittenMeasurementOrder(config);
    auto layer = FindTerminalPopulationLayer(circuit, written, false);
    TerminalPopulations populations;
    if (!layer.prefix || !CompileTerminalPopulations(layer, written, populations))
        return false;
    const uint64_t stream = seed ? *seed : Utils::RandomStream::FreshSeed();
    return SamplePreparedTerminal(*layer.prefix, simulator, shots, state, seed, write, maxBondDimension, false, writeCounts,
                                  TerminalPopulationSampler(populations, *simulator, shots, stream));
}

bool SampleNetworkTerminalChannels(const RecordCircuitPtr &circuit, const std::shared_ptr<Simulators::ISimulator> &simulator, size_t shots,
                                   size_t classical_width, size_t result_width, std::optional<uint64_t> seed, const std::function<void()> &prepare,
                                   Circuits::Circuit<double>::ExecuteResults &counts)
{
    return SampleNetworkTerminalChannels(circuit, simulator, shots, classical_width, result_width, seed, prepare, counts,
                                         simulator->GetShotPrefixPolicy().writtenMeasurements);
}

bool SampleNetworkTerminalChannels(const RecordCircuitPtr &circuit, const std::shared_ptr<Simulators::ISimulator> &simulator, size_t shots,
                                   size_t classical_width, size_t result_width, std::optional<uint64_t> seed, const std::function<void()> &prepare,
                                   Circuits::Circuit<double>::ExecuteResults &counts, bool writtenOrder)
{
    auto layer = FindTerminalPopulationLayer(circuit, writtenOrder);
    TerminalPopulations populations;
    if (!layer.prefix || !CanSampleTerminal(*layer.prefix, *simulator, classical_width, true) || !CompileTerminalPopulations(layer, writtenOrder, populations))
        return false;
    prepare();
    const uint64_t stream = seed ? *seed : Utils::RandomStream::FreshSeed();
    simulator->SetSeed(stream);
    Circuits::OperationState state(classical_width);
    const auto count = [&](size_t n, const Circuits::OperationState &outcome) {
        auto bits = outcome.GetAllBits();
        bits.resize(result_width, false);
        counts[bits] += n;
    };
    return SamplePreparedTerminal(
        *layer.prefix, simulator, shots, state, stream, [](size_t, const Circuits::OperationState &) {}, nullptr, true, count,
        TerminalPopulationSampler(populations, *simulator, shots, stream));
}

std::optional<ShotRecords> SampleTerminalChannels(const RecordCircuitPtr &circuit, const SimulatorConfig &config, size_t shots, bool rows,
                                                  std::optional<uint64_t> noise_seed, bool identity_only)
{
    if (shots < 2 || !AllowsTerminalPopulationSampling(config))
        return std::nullopt;
    const auto start = std::chrono::steady_clock::now();
    const bool written = UsesWrittenMeasurementOrder(config);
    auto layer = FindTerminalPopulationLayer(circuit, written);
    if (!layer.prefix)
        return std::nullopt;

    // A terminal channel can involve an unmeasured wire. Keep the register and its target ordering together.
    const QubitCompaction compaction(*circuit);
    if (compaction.Sparse())
        layer = SplitTerminalChannels(compaction.Apply(circuit), written);
    // The network optimizes the circuit before executing a fixed Aer or composite register. In a composite,
    // eliminating cancelling entanglers can also avoid joining otherwise independent components.
    if (EffectiveOptimizeCircuit(config) && config.simulator_type != Simulators::SimulatorType::kQCSim)
        layer.prefix->OptimizeForSampling(written);
    TerminalPopulations populations;
    if (!CompileTerminalPopulations(layer, written, populations) || (identity_only && !populations.IsIdentity()))
        return std::nullopt;

    ShotRecords result;
    result.shots = shots;
    result.width = ClassicalWidth(*circuit);
    result.components = 1;
    result.largest_component = std::max(size_t{1}, circuit->GetMaxQubitIndex() + 1);
    result.sampling_strategy = "terminal_v1";
    if (rows)
        result.rows.resize(SampleStorageSize(shots, result.width));
    RawSamplingSession session(compaction.Width(), config, true);
    const auto &simulator = session.Simulator();
    result.simulator = simulator->GetType();
    result.method = simulator->GetSimulationType();
    const auto configured_seed = EffectiveSamplingSeed(config);
    const uint64_t seed = configured_seed ? *configured_seed : noise_seed ? *noise_seed : Utils::RandomStream::FreshSeed();
    simulator->SetSeed(seed);
    const auto sample = TerminalPopulationSampler(populations, *simulator, shots, seed, noise_seed);
    TerminalHistogram counts;
    TerminalCountSink sink;
    if (!rows)
        sink = [&](size_t count, const Circuits::OperationState &state) { counts[state.GetAllBits()] += count; };
    Circuits::OperationState state(result.width);
    if (!SamplePreparedTerminal(
            *layer.prefix, simulator, shots, state, seed,
            [&](size_t row, const Circuits::OperationState &outcome) {
                const auto &bits = outcome.GetAllBits();
                std::copy_n(bits.begin(), result.width, result.rows.begin() + row * result.width);
            },
            nullptr, true, sink, sample))
        return std::nullopt;
    result.counts.reserve(counts.size());
    for (const auto &[bits, count] : counts)
        result.counts.emplace_back(bits, count);
    RecordFusion(result, *simulator);
    result.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

std::optional<ShotRecords> SampleNoisyTerminalChannels(const noise::NoiseInjectionPlan &plan, const RecordCircuitPtr &runtime_circuit, NoiseLayer layer,
                                                       const SimulatorConfig &config, size_t shots, size_t realizations, bool rows,
                                                       std::optional<uint64_t> noise_seed)
{
    if (shots < 2 || !AllowsTerminalPopulationSampling(config))
        return std::nullopt;
    // The ordinary executor treats crosstalk spectators beyond the circuit specially for register size and count-key padding.
    if (plan.model().has_crosstalk())
        return std::nullopt;
    auto circuit = runtime_circuit;
    if (!circuit)
    {
        // Coherent signs and time-correlated disturbances must keep their realization schedule.
        if (plan.model().has_coherent() || plan.model().has_correlated() || (!plan.model().has_non_readout_noise() && !plan.circuit()->HasQuantumChannels()))
            return std::nullopt;
        circuit = RecoverTerminalNoise(plan, layer);
        if (!circuit)
            return std::nullopt;
    }
    // The injection seed fixes the pre-drawn errors of a realization even when its shot count changes.
    // A basis-invisible channel (such as dephasing) can be omitted for any realization schedule.
    auto result = SampleTerminalChannels(circuit, config, shots, rows, noise_seed, !runtime_circuit);
    if (result)
        result->realizations = runtime_circuit ? shots : realizations;
    return result;
}

ShotRecords SampleCircuitRows(const RecordCircuitPtr &circuit, const SimulatorConfig &config, size_t shots)
{
    if (!circuit)
        throw std::invalid_argument("Sampling requires a non-null circuit");
    config.Validate();
    ShotRecords records;
    records.shots = shots;
    records.width = ClassicalWidth(*circuit);
    const auto seed = EffectiveSamplingSeed(config);
    SampleStorageSize(shots, records.width);
    bool reference = false, terminal = false;
    records.simulator = config.simulator_type;
    records.method = config.simulation_type;
    records.components = 1;
    records.largest_component = std::max(size_t{1}, circuit->GetMaxQubitIndex() + 1);
    const auto start = std::chrono::steady_clock::now();
    // Sampling reduction keeps the network executor, as for counts: it splits
    // disjoint measurement cones.
    if (AdmitsReferenceFrames(config) && !config.enable_sampling_reduction)
    {
        if (auto plan = CompileReferenceSampler(circuit, std::max(size_t{1}, circuit->GetMaxQubitIndex() + 1), records.width))
        {
            records.rows = plan->Sample(shots, seed ? *seed : Utils::RandomStream::FreshSeed());
            reference = true;
        }
    }
    if (!reference && shots)
    {
        if (auto sampled = SampleTerminalChannels(circuit, config, shots, true))
            return std::move(*sampled);
        records.rows.resize(SampleStorageSize(shots, records.width));
        if (SupportsDirectSamples(config))
        {
            // Simulate only the qubits the circuit touches, as the network executor does.
            const QubitCompaction compaction(*circuit);
            RawSamplingSession session(compaction.Width(), config, true);
            session.Sample(compaction.Apply(circuit), shots, seed, records.rows.data(), records.width);
            records.max_bond_dimension = session.MaxBondDimension();
            terminal = session.TerminalCalls() != 0;
            RecordFusion(records, *session.Simulator());
        }
        else
        {
            // A seeded permutation turns the histogram into exchangeable rows.
            // Keep the requested sampler and the network's worker policy.
            const auto result = SampleCircuit(circuit, config, shots);
            CopyCountSamples(result, records.rows.data(), shots, records.width, seed);
            records.max_bond_dimension = result.max_bond_dimension;
            // Different components can use different samplers. Report the plans that ran.
            records.sampling_strategy = result.sampling_strategy;
            if (result.network_terminal && result.network_trajectory)
                records.sampling_strategy = "mixed_v1";
            terminal = result.network_terminal;
            RecordFusion(records, result);
            // Automatic selection may have chosen another backend.
            records.simulator = result.simulator;
            records.method = result.method;
            records.components = result.components;
            records.largest_component = result.largest_component;
        }
    }
    if (reference)
        std::tie(records.simulator, records.method) = std::pair{Simulators::SimulatorType::kQCSim, Simulators::SimulationType::kStabilizer};
    if (records.sampling_strategy.empty())
        records.sampling_strategy = reference ? "reference_frame_v1" : terminal ? "terminal_v1" : "trajectory_v1";
    records.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return records;
}

bool SampleExtendedFrames(const RecordCircuitPtr &circuit, const noise::NoiseModel &noise_model, const SimulatorConfig &config, size_t qubits, size_t width,
                          size_t shots, size_t realizations, uint64_t noise_seed, uint64_t measurement_seed, bool rows, std::vector<uint8_t> &samples,
                          FrameOutcomes &counts, const RecordCircuitPtr &prefix)
{
    if (!circuit)
        throw std::invalid_argument("Circuit is null.");
    if (!noise_model.inject_noise_covers_model())
        return false;
    // Frames run exactly; a pruned extended stabilizer keeps scalar trajectories.
    if (SetsExtendedStabilizerApproximation(config))
        return false;
    // Sampled execution realizes relaxation as a reset drawn once per
    // realization. Frames would draw a Pauli instead: the same channel for
    // each shot, but other correlations between the shots that share a
    // realization. In the T2 > T1 window sampled execution also clamps T2,
    // which the exact channel would not. Both keep scalar trajectories.
    if (noise_model.has_thermal_in_sampled_overdephasing_regime_on(*circuit) || (realizations < shots && noise_model.has_sampled_resets_on(*circuit)))
        return false;
    auto channels = noise::inject_exact_noise(circuit, noise_model);
    noise::attach_readout_error(channels, noise_model);
    if (prefix && !prefix->GetOperations().empty())
    {
        // The sampler evolves a gate-only prefix once (its cached head).
        auto operations = prefix->GetOperations();
        const auto &suffix = channels->GetOperations();
        operations.insert(operations.end(), suffix.begin(), suffix.end());
        channels = std::make_shared<Circuits::Circuit<double>>(operations);
    }
    auto plan = CompileExtendedFrameSampler(channels, qubits, width);
    if (!plan)
        return false;
    return RunExtendedFrames(*plan, config, shots, realizations, ExtendedFrameSampler::Seeds{noise_seed, measurement_seed}, rows, samples, counts);
}

ShotRecords ExecuteNoisy(const RecordCircuitPtr &circuit, const noise::NoiseModel &noise_model, const SimulatorConfig &requested_config, size_t shots,
                         std::optional<size_t> noise_realizations, std::optional<uint64_t> noise_seed, const NoisyExecutionOptions &options)
{
    if (!circuit)
        throw std::invalid_argument("Circuit is null.");
    if (shots < 1)
        throw std::invalid_argument("shots must be >= 1.");
    auto config = requested_config;
    config.Validate();
    if (!options.allow_terminal_channels)
        config.terminal_channel_policy = "trajectories";
    const bool return_samples = options.rows;
    const auto configured_seed = EffectiveSamplingSeed(config);
    const bool exact = options.exact_channels ? *options.exact_channels : InjectsExactChannels(config, noise_model, *circuit);
    const NoiseLayer layer = options.layer;
    auto rng = MakeNoiseRng(config, noise_seed);
    if (exact && SamplesQuantumChannels(config))
        throw std::invalid_argument("Exact noise requires a density-matrix or MPO backend, or the QCSim or GPU Pauli propagator: this backend takes a "
                                    "channel as one sampled trajectory");
    auto policy = ResolveNoiseRealizations(noise_realizations, noise_model, config, layer, 64, circuit, false, exact);
    // A backend that samples channels draws all the noise as each shot runs
    // (ResolveRuntimeNoise): every shot is then a realization of its own.
    std::unique_ptr<noise::NoiseInjectionPlan> plan;
    RecordCircuitPtr runtime_circuit, first_realization;
    if (InjectsRuntimeChannels(config, exact))
    {
        plan = std::make_unique<noise::NoiseInjectionPlan>(circuit, noise_model, true, policy.chain_order);
        ResolveRuntimeNoise(layer, *plan, rng, runtime_circuit, first_realization);
    }
    if (runtime_circuit)
        policy.realizations = shots;
    policy.realizations = std::min(shots, policy.realizations);
    const size_t batches = CanReusePauliEvolution(config, policy) ? 1 : policy.realizations;
    const size_t base_batch = shots / batches;
    const size_t leftover = shots % batches;

    const size_t qubits = std::max(size_t{1}, circuit->GetMaxQubitIndex() + 1);
    const size_t width = ClassicalWidth(*circuit);
    // Independent one-shot realizations may skip per-realization network setup;
    // shared-realization counts keep their existing executor. So do
    // circuits without measurements: the network keys their records by its own
    // rule, not by the padded classical width used here.
    const bool direct_counts = !return_samples && batches == shots && PreferDirectTrajectoryCounts(config) && HasMeasurements(circuit);
    const bool direct = return_samples || direct_counts;
    const bool direct_sessions = direct && SupportsDirectSamples(config);
    const uint64_t unseeded_measurements = direct && !config.seed && !noise_seed ? Utils::RandomStream::FreshSeed() : 0;
    // Direct sessions simulate only the qubits the circuit touches, compacted
    // in increasing order as the network executor does (QubitCompaction).
    // Crosstalk can rotate spectators the circuit never touches, at any index:
    // they stay in |0>, so their rotations are a global phase and the direct
    // sessions drop them (drop_spectator_phases_if) instead of allocating
    // them. Frames never apply here: they reject crosstalk.
    //
    // The network executor keeps the spectators. As in 0.3.13, its host spans
    // the noisy register (RegisterWidth) and its count keys are padded to it;
    // direct counts pad theirs the same way. It compacts each realization to
    // the circuit's qubits plus the untouched spectators, which is what its
    // workers' memory budget counts.
    const QubitCompaction compaction(*circuit);
    bool trim_spectators = false;
    size_t host_qubits = qubits, untouched_spectators = 0;
    if (noise_model.has_crosstalk())
    {
        if (!plan)
            plan = std::make_unique<noise::NoiseInjectionPlan>(circuit, noise_model, policy.runtime_channels, policy.chain_order);
        trim_spectators = compaction.Sparse() || plan->RegisterWidth() > qubits;
        host_qubits = std::max(qubits, plan->RegisterWidth());
        for (const auto spectator : plan->Spectators())
            untouched_spectators += !compaction.Contains(spectator);
    }
    const size_t count_width = std::max(width, host_qubits);
    // The ordinary executor cannot create a host beyond the simulator's
    // register limit (0.3.13 failed there too). Padded count keys would be as
    // wide; raw samples keep the circuit's classical width and still run.
    if (!return_samples && host_qubits > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Circuit width exceeds the simulator limit: a crosstalk spectator lies beyond it; use return_samples=True");
    const size_t budget_qubits = compaction.Width() + (direct_sessions ? 0 : untouched_spectators);
    // Noise that the backend draws as the circuit runs leaves one circuit for
    // every shot. Realization workers are budgeted by the size of a state, and
    // a matrix product state without a bond limit has none: its shots ran one
    // after another on a single worker. The network then executes the circuit
    // once for all the shots, as a request and NoiseAdd do, and its shot
    // workers run the trajectories. Where the size is known the realization
    // workers keep the shots, within the memory budget.
    // The GPU executor already runs every trajectory on one device. Reuse its
    // prepared prefix and register just as native execute does. Keep candidate
    // selection and disjoint-cone planning on their own per-realization paths.
    const bool gpu_channels = config.simulator_type == Simulators::SimulatorType::kGpuSim && policy.runtime_channels &&
                              !HasCandidateList(config) && !config.enable_sampling_reduction;
    const bool shared_execution = runtime_circuit && !direct_sessions &&
                                  (gpu_channels || (RunsOnlyQCSim(config) && !(MaxRealizationBytes(config, budget_qubits) > 0)));
    // A session owns its counts policy. Uneven batches straddling one shot
    // switch between legacy and batched sampling and need separate setup.
    const bool reuse_gpu_session = gpu_channels && !shared_execution && batches > 1 && (base_batch > 1 || leftover == 0);
    // Each realization has its own derived seed. Batches sampled from one
    // prepared state run single-threaded in the network, so realization workers
    // supply parallelism without duplicating their deterministic preparation.
    using Method = Simulators::SimulationType;
    // Asked of the circuit before its noise is injected: a realization holds the gates drawn from a Pauli channel,
    // and on a backend that samples no channels those drawn from a one-qubit mixture of unitaries too.
    const auto prefix = ConfiguredShotPrefix(config, config.simulator_type, config.simulation_type);
    const bool prepared_batches = !circuit->HasOpsAfterMeasurementsWith(InjectedChannelDraws(InjectsRuntimeChannels(config, exact)),
                                                                        UsesExactQuantumChannels(config), prefix.contiguous) &&
                                  (config.simulation_type == Method::kStatevector || config.simulation_type == Method::kDensityMatrix ||
                                   config.simulation_type == Method::kMatrixProductOperator || config.simulation_type == Method::kPathIntegral);
    // Network trajectories retain their prepared source and checkpoint plus
    // execution clones and any clone-owned snapshots. Direct sessions need
    // only their register and save slot.
    // The other methods run the shots of a batch on shot workers inside the
    // network, so the batches run one after another. That only pays while a
    // batch has more shots than there are batches: 64 realizations of three
    // shots each fill the workers far better as 64 batches than as three shots.
    const bool many_batches = batches >= base_batch;
    const size_t workers = shared_execution ? 1
                           : (return_samples || batches == shots || prepared_batches || many_batches)
                               ? SamplingWorkers(config, batches, budget_qubits, direct_sessions ? 2 : NetworkRealizationCopies(config, batches != shots))
                               : 1;
    std::vector<SamplingResult> results(workers);
    std::vector<std::unique_ptr<SamplingSession>> sessions(workers);
    std::vector<std::unique_ptr<RawSamplingSession>> raw_sessions(workers);
    std::vector<std::vector<uint8_t>> worker_rows(workers);
    // Direct counts key records packed 64 bits per word (FrameDetail::PackedRowHash).
    using PackedCounts = std::unordered_map<std::vector<uint64_t>, size_t, FrameDetail::PackedRowHash>;
    std::vector<PackedCounts> packed_counts(workers);
    std::vector<size_t> network_terminal(workers), network_trajectory(workers);
    // The backend the network executor ran each worker's realizations on:
    // automatic selection may choose another than the requested one.
    using Backend = std::pair<Simulators::SimulatorType, Simulators::SimulationType>;

    struct ExecutedBackend
    {
        std::optional<Backend> backend;
        bool mixed = false;
    };

    std::vector<ExecutedBackend> executed(workers);
    ShotRecords records;
    records.policy = policy;
    records.shots = shots;
    records.width = width;
    FrameOutcomes frame_counts;
    bool reference = false;
    if (return_samples)
        SampleStorageSize(shots, width);
    const auto start = std::chrono::steady_clock::now();
    // This opt-in policy represents independent Pauli errors per shot. A
    // shared-noise realization (multiple shots) must keep its old meaning.
    // Sampling reduction keeps the network executor, as for counts.
    // Exact channels would keep a calibrated T2 that sampled execution clamps
    // to T1 (and reports clamped), so that window keeps trajectories.
    if ((return_samples || PreferFrameCounts(config)) && batches == shots && AdmitsReferenceFrames(config) && !config.enable_sampling_reduction &&
        noise_model.inject_noise_covers_model() && layer != NoiseLayer::kCoherent && !noise_model.has_thermal_in_sampled_overdephasing_regime_on(*circuit))
    {
        auto channels = noise::inject_exact_noise(circuit, noise_model);
        noise::attach_readout_error(channels, noise_model);
        if (auto frames = CompileReferenceSampler(channels, qubits, width))
        {
            // The scalar path's seed rules, as for extended frames below.
            const uint64_t fresh = !configured_seed && !noise_seed ? Utils::RandomStream::FreshSeed() : 0;
            const uint64_t injection_seed = noise_seed ? *noise_seed : configured_seed ? (*configured_seed & UINT32_MAX) : fresh;
            const uint64_t measurement_seed = configured_seed ? *configured_seed : noise_seed ? *noise_seed : fresh;
            const ReferenceFrameSampler::Seeds seeds{injection_seed, measurement_seed};
            if (return_samples)
                records.rows = frames->Sample(shots, seeds);
            else
                frame_counts = frames->SampleCounts(shots, seeds);
            reference = true;
        }
    }
    // Batched extended-stabilizer frames keep the realization schedule: shots
    // of one realization share its errors. Exact channels would instead ask
    // for the channel itself, which one shared realization is not.
    bool extended = false;
    if (!reference && !exact && PreferExtendedFrames(config) && layer != NoiseLayer::kCoherent)
    {
        // The scalar path's seed rules: noise_seed (else the config seed)
        // drives circuit errors, the config seed (else noise_seed) the
        // measurements and readout, so each can change alone.
        const uint64_t fresh = !configured_seed && !noise_seed ? Utils::RandomStream::FreshSeed() : 0;
        const uint64_t injection_seed = noise_seed ? *noise_seed : configured_seed ? (*configured_seed & UINT32_MAX) : fresh;
        const uint64_t measurement_seed = configured_seed ? *configured_seed : noise_seed ? *noise_seed : fresh;
        extended = SampleExtendedFrames(circuit, noise_model, config, qubits, width, shots, batches, injection_seed, measurement_seed, return_samples,
                                        records.rows, frame_counts);
    }
    if (!reference && !extended)
    {
        if (!exact && plan && options.allow_terminal_channels)
            if (auto sampled = SampleNoisyTerminalChannels(*plan, runtime_circuit, layer, config, shots, batches, return_samples, noise_seed))
            {
                sampled->policy = policy;
                return std::move(*sampled);
            }
        if (return_samples)
            records.rows.resize(SampleStorageSize(shots, width));
        uint8_t *samples = records.rows.data();
        // Resolved once; each realization draws from the noise RNG in order.
        if (!plan)
            plan = std::make_unique<noise::NoiseInjectionPlan>(circuit, noise_model, policy.runtime_channels, policy.chain_order);
        // `auto` may reach a QCSim composite: its components then sample a
        // batch of counts at their own crossover, as they do for a native
        // request. A fixed composite takes no frames and no request-level
        // sampler. In a candidate list it may stand beside fallbacks: none of
        // them reads the policy (the samplers that do make
        // PreferMultinomialCounts choose multinomial_v1), so one that runs
        // instead behaves as under `legacy`.
        const auto composite = [](Simulators::SimulatorType backend) { return backend == Simulators::SimulatorType::kCompositeQCSim; };
        const bool composite_listed = HasCandidateList(config) ? std::any_of(config.optimization_candidates.begin(), config.optimization_candidates.end(),
                                                                             [&](const auto &candidate) { return composite(candidate.first); })
                                                               : composite(config.simulator_type);
        const bool composite_auto = EffectiveCountsPolicy(config) == "auto" && composite_listed;
        const bool multinomial = PreferMultinomialCounts(config);
        // Whether the executions draw channel branches, shared circuit or not: the noise seed then joins their seeds.
        RuntimeDraws draws(plan.get(), runtime_circuit, first_realization);
        Utils::RunRealizations(
            shared_execution ? 1 : batches, workers,
            [&](size_t) -> RecordCircuitPtr {
                // Realizations are prepared in order: the one drawn to decide is the first.
                RecordCircuitPtr noisy = runtime_circuit     ? runtime_circuit
                                         : first_realization ? std::exchange(first_realization, nullptr)
                                                             : InjectPlanned(layer, *plan, rng, exact);
                draws.See(noisy);
                return noisy;
            },
            [&](size_t worker, size_t batch, RecordCircuitPtr noisy) {
                // One execution holds every shot of a shared circuit.
                const size_t count = shared_execution ? shots : base_batch + (batch < leftover ? 1 : 0);
                const size_t first = batch * base_batch + std::min(batch, leftover);
                auto execution_config = draws ? RuntimeNoiseExecutionConfig(config, noise_seed, batch) : NoiseExecutionConfig(config, noise_seed, batch);
                // Frames are selected for the entire request. Terminal counts
                // may be batched only within this realization's distribution.
                const bool batched = count > 1;
                const bool automatic = batched && !multinomial && composite_auto;
                SetCountsPolicy(execution_config, batched && multinomial ? "multinomial_v1" : automatic ? "auto" : "legacy");
                // Under `auto` the executor itself takes frames for a
                // Clifford circuit when the stabilizer is admitted (SampleCircuit).
                // Such a realization keeps `legacy`: it then runs on that
                // stabilizer, which does not read the policy.
                if (automatic && PreferFrameCounts(execution_config) && noisy->IsClifford())
                    SetCountsPolicy(execution_config, "legacy");
                if (direct && !execution_config.seed)
                    execution_config.seed = Simulators::IState::DeriveSeed(unseeded_measurements, batch);
                // Outer realization workers own the CPU and memory budget;
                // do not multiply them by an inner pool of shot workers.
                if (workers > 1 && !direct_sessions)
                    execution_config.max_simulators = 1;
                if (direct_sessions)
                {
                    if (trim_spectators)
                        noisy = noise::drop_spectator_phases_if(
                            noisy, [&compaction](Types::qubit_t q) { return compaction.Contains(q); },
                            [](Types::qubit_t q) { return "Noise acts on qubit " + std::to_string(q) + ", which the circuit does not use"; });
                    noisy = compaction.Apply(noisy);
                    if (!raw_sessions[worker])
                        raw_sessions[worker] = std::make_unique<RawSamplingSession>(compaction.Width(), execution_config, workers == 1);
                    if (return_samples)
                        raw_sessions[worker]->Sample(noisy, count, execution_config.seed, samples + first * width, width);
                    else
                    {
                        auto &rows = worker_rows[worker];
                        rows.resize(count * width);
                        raw_sessions[worker]->Sample(noisy, count, execution_config.seed, rows.data(), width);
                        std::vector<uint64_t> key((width + 63) / 64);
                        for (size_t shot = 0; shot < count; ++shot)
                        {
                            std::fill(key.begin(), key.end(), 0);
                            for (size_t bit = 0; bit < width; ++bit)
                                key[bit / 64] |= static_cast<uint64_t>(rows[shot * width + bit] != 0) << (bit % 64);
                            ++packed_counts[worker][key];
                        }
                        auto &local = results[worker];
                        local.components = 1;
                        local.largest_component = qubits;
                    }
                }
                else
                {
                    SamplingResult result;
                    if (reuse_gpu_session ||
                        (batches == shots && (config.simulator_type == Simulators::SimulatorType::kQCSim || IsAerTrajectoryBackend(config)) &&
                         !config.enable_sampling_reduction))
                    {
                        if (!sessions[worker])
                            sessions[worker] = std::make_unique<SamplingSession>(host_qubits, execution_config);
                        result = sessions[worker]->Sample(noisy, count, execution_config.seed);
                    }
                    else
                        result = SampleCircuit(noisy, execution_config, count);
                    if (return_samples)
                    {
                        CopyCountSamples(result, samples + first * width, count, width, execution_config.seed);
                        const bool terminal = result.network_terminal || result.sampling_strategy == "terminal_v1";
                        network_terminal[worker] += terminal;
                        network_trajectory[worker] += result.network_trajectory || !terminal;
                    }
                    else
                        for (const auto &[bits, n] : result.counts)
                            results[worker].counts[bits] += n;
                    auto &seen = executed[worker];
                    const Backend ran{result.simulator, result.method};
                    seen.mixed = seen.mixed || (seen.backend && *seen.backend != ran);
                    seen.backend = ran;
                    auto &local = results[worker];
                    local.components = std::max(local.components, result.components);
                    local.largest_component = std::max(local.largest_component, result.largest_component);
                    local.max_bond_dimension = std::max(local.max_bond_dimension, result.max_bond_dimension);
                    local.gate_fusion = local.gate_fusion || result.gate_fusion;
                    local.gate_fusion_max_qubits = std::max(local.gate_fusion_max_qubits, result.gate_fusion_max_qubits);
                    if (result.gpu_device >= 0)
                        local.gpu_device = result.gpu_device;
                }
            });
    }
    records.time_taken = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const auto &session : raw_sessions)
        if (session)
            RecordFusion(records, *session->Simulator());
    for (const auto &result : results)
        RecordFusion(records, result);

    records.simulator = config.simulator_type;
    records.method = config.simulation_type;
    std::optional<Backend> ran;
    bool mixed = false;
    for (const auto &seen : executed)
        if (seen.backend)
        {
            mixed = mixed || seen.mixed || (ran && *ran != *seen.backend);
            ran = seen.backend;
        }
    // Report a selected backend only when every realization ran on it.
    if (ran && !mixed)
        std::tie(records.simulator, records.method) = *ran;
    if (reference)
        std::tie(records.simulator, records.method) = std::pair{Simulators::SimulatorType::kQCSim, Simulators::SimulationType::kStabilizer};
    records.realizations = policy.realizations;
    // Frames draw every shot themselves: the workers sized above for the realizations never ran.
    records.realization_workers = reference || extended ? 0 : workers;
    if (return_samples)
    {
        records.components = 1;
        records.largest_component = qubits;
        // Realizations on the network executor report its partition: sampling
        // reduction can split them into disjoint measurement cones.
        if (!reference && !extended && !direct_sessions)
        {
            records.components = 0;
            records.largest_component = 0;
            for (const auto &result : results)
            {
                records.components = std::max(records.components, result.components);
                records.largest_component = std::max(records.largest_component, result.largest_component);
            }
            records.components = std::max<size_t>(1, records.components);
            if (!records.largest_component)
                records.largest_component = qubits;
        }
        size_t terminal_calls = 0, trajectory_calls = 0;
        for (const auto &session : raw_sessions)
            if (session)
            {
                records.max_bond_dimension = std::max(records.max_bond_dimension, session->MaxBondDimension());
                terminal_calls += session->TerminalCalls();
                trajectory_calls += session->TrajectoryCalls();
            }
        // Methods without a direct session (MPS, MPO) ran on the network executor.
        for (const auto &result : results)
            records.max_bond_dimension = std::max(records.max_bond_dimension, result.max_bond_dimension);
        for (size_t worker = 0; worker < workers; ++worker)
        {
            terminal_calls += network_terminal[worker];
            trajectory_calls += network_trajectory[worker];
        }
        // terminal_v1 only when every realization was drawn from one prepared
        // state; mixed_v1 when some were (e.g. uneven splits leave one-shot
        // realizations, which keep their trajectory), as checkpoints report.
        records.sampling_strategy = reference                             ? "reference_frame_v1"
                                    : extended                            ? "extended_frame_v1"
                                    : terminal_calls && !trajectory_calls ? "terminal_v1"
                                    : terminal_calls                      ? "mixed_v1"
                                                                          : "trajectory_v1";
        return records;
    }

    Network::INetwork<double>::ExecuteResults combined;
    for (const auto &result : results)
    {
        for (const auto &[bits, n] : result.counts)
            combined[bits] += n;
        records.components = std::max(records.components, result.components);
        records.largest_component = std::max(records.largest_component, result.largest_component);
        records.max_bond_dimension = std::max(records.max_bond_dimension, result.max_bond_dimension);
    }
    for (const auto &session : raw_sessions)
        if (session)
            records.max_bond_dimension = std::max(records.max_bond_dimension, session->MaxBondDimension());
    if (reference || extended)
    {
        records.components = 1;
        records.largest_component = qubits;
        records.sampling_strategy = reference ? "reference_frame_v1" : "extended_frame_v1";
    }
    else if (direct_counts)
        records.sampling_strategy = "trajectory_v1";
    // Exactly one source holds counts: frame outcomes (already distinct),
    // direct packed records (keys padded to count_width), or the network
    // executor's histograms.
    for (size_t worker = 1; worker < packed_counts.size(); ++worker)
        for (const auto &[row, count] : packed_counts[worker])
            packed_counts[0][row] += count;
    records.counts.reserve(frame_counts.size() + (packed_counts.empty() ? 0 : packed_counts[0].size()) + combined.size());
    for (auto &entry : frame_counts)
    {
        // Extended frames replace executors whose keys span count_width.
        if (extended)
            entry.first.resize(count_width, false);
        records.counts.push_back(std::move(entry));
    }
    if (!packed_counts.empty())
        for (const auto &[row, count] : packed_counts[0])
        {
            std::vector<bool> bits(count_width, false);
            for (size_t bit = 0; bit < width; ++bit)
                bits[bit] = (row[bit / 64] >> (bit % 64)) & 1U;
            records.counts.emplace_back(std::move(bits), count);
        }
    for (const auto &[bits, count] : combined)
        records.counts.emplace_back(bits, count);
    return records;
}
} // namespace MaestroExecution
