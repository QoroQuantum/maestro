#include "Execution/ExtendedFrameSampler.h"
#include "Execution/ReferenceFrameSampler.h"
#include "core.h"
#include "module.h"
#include "qasm/BatchParsing.h"
#include "qasm/QasmCirc.h"
#include "samples.h"
#include <exception>

namespace maestro_bindings
{
namespace
{
CircuitPtr ParseQasmCircuit(const std::string &source)
{
    nb::gil_scoped_release release;
    return qasm::ParseCircuit(source);
}

struct EstimationBatch
{
    std::vector<CircuitPtr> circuits;
    std::vector<std::vector<std::string>> terms;
};

EstimationBatch ParseEstimationBatch(const nb::object &circuits, const nb::object &observables, const nb::object &parameter_sets, size_t max_workers)
{
    const bool sweep = !parameter_sets.is_none();
    if (sweep && !nb::isinstance<nb::str>(circuits))
        throw nb::value_error("parameter_sets requires one QASM template string.");
    if (!sweep && !nb::isinstance<nb::list>(circuits))
        throw nb::value_error("circuits must be a list, or a QASM template with parameter_sets.");

    std::vector<nb::object> inputs;
    if (!nb::try_cast(sweep ? parameter_sets : circuits, inputs))
        throw nb::type_error("parameter_sets must be a sequence of dictionaries mapping QASM input names to numbers.");
    const bool per_circuit =
        nb::isinstance<nb::list>(observables) && nb::len(observables) > 0 && !nb::isinstance<nb::str>(nb::borrow<nb::list>(observables)[0]);
    if (per_circuit && nb::len(observables) != inputs.size())
        throw nb::value_error("observables needs one list of Pauli strings per circuit.");

    EstimationBatch batch;
    batch.circuits.resize(inputs.size());
    if (!per_circuit)
        batch.terms.assign(inputs.size(), ParseObservables(observables));
    const auto source = sweep ? nb::cast<std::string>(circuits) : std::string{};
    std::vector<qasm::ParameterBindings> bindings;
    std::vector<std::string> sources;
    std::vector<size_t> positions;
    std::exception_ptr conversion_error;
    size_t row = 0;
    try
    {
        for (; row < inputs.size(); ++row)
        {
            const auto &item = inputs[row];
            if (sweep)
            {
                qasm::ParameterBindings params;
                if (!nb::try_cast(item, params))
                    throw nb::type_error("parameter_sets must be a sequence of dictionaries mapping QASM input names to numbers.");
                bindings.push_back(std::move(params));
            }
            else if (nb::isinstance<nb::str>(item))
            {
                sources.push_back(nb::cast<std::string>(item));
                positions.push_back(row);
            }
            else if (!nb::try_cast(item, batch.circuits[row]) || !batch.circuits[row])
                throw nb::type_error("Expected a circuit or QASM string");

            if (per_circuit)
            {
                const nb::object entry = observables[row];
                if (!nb::isinstance<nb::list>(entry))
                    throw nb::type_error("Per-circuit observables must be lists of Pauli strings.");
                batch.terms.push_back(ParseObservables(entry));
            }
        }
    }
    catch (...)
    {
        conversion_error = std::current_exception();
    }

    // A native parse error in the extracted prefix takes precedence over a
    // later Python conversion error. Workers only see owned C++ data.
    {
        nb::gil_scoped_release release;
        if (sweep)
            batch.circuits = qasm::ParseCircuits(source, bindings, max_workers);
        else
        {
            auto translated = qasm::ParseCircuits(sources, max_workers, positions);
            for (size_t i = 0; i < positions.size(); ++i)
                batch.circuits[positions[i]] = std::move(translated[i]);
        }
    }
    if (conversion_error)
    {
        const auto prefix = "At batch index " + std::to_string(row) + ": ";
        try
        {
            std::rethrow_exception(conversion_error);
        }
        catch (const nb::builtin_exception &error)
        {
            throw nb::builtin_exception(error.type(), (prefix + error.what()).c_str());
        }
        catch (const std::invalid_argument &error)
        {
            throw std::invalid_argument(prefix + error.what());
        }
    }
    return batch;
}
} // namespace

void bind_api(nb::module_ &m)
{
    using MaestroExecution::ReferenceFrameSampler;
    const auto resolve_seed = [](std::optional<uint64_t> seed) { return seed ? *seed : Utils::RandomStream::FreshSeed(); };
    const auto require_shots = [](int shots) {
        if (shots < 0)
            throw nb::value_error("shots must be nonnegative");
        return static_cast<size_t>(shots);
    };
    nb::class_<ReferenceFrameSampler>(m, "ReferenceFrameSampler",
                                      "A noisy Clifford circuit compiled to reference frames (see compile_reference_sampler).\n\n"
                                      "Every call draws independent shots from the compiled plan without re-simulating the "
                                      "tableau, which suits repeated QEC batches. Equal seeds give equal rows.")
        .def(
            "sample",
            [resolve_seed, require_shots](const ReferenceFrameSampler &plan, int shots, std::optional<uint64_t> seed) {
                const size_t count = require_shots(shots);
                const auto start = std::chrono::steady_clock::now();
                std::vector<uint8_t> samples;
                {
                    nb::gil_scoped_release release;
                    samples = plan.Sample(count, resolve_seed(seed));
                }
                nb::dict out;
                out["samples"] = MakeSamples(std::move(samples), count, plan.Width());
                out["sampling_strategy"] = "reference_frame_v1";
                out["simulator"] = Simulators::SimulatorType::kQCSim;
                out["method"] = Simulators::SimulationType::kStabilizer;
                out["time_taken"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                return out;
            },
            "shots"_a, "seed"_a = nb::none(),
            "Draw shots rows. Returns a dict with 'samples', a (shots, num_clbits) uint8 array in classical-bit order, "
            "and 'sampling_strategy' 'reference_frame_v1'. An omitted seed draws fresh entropy.")
        .def(
            "sample_counts",
            [resolve_seed, require_shots](const ReferenceFrameSampler &plan, int shots, std::optional<uint64_t> seed) {
                const size_t count = require_shots(shots);
                const auto start = std::chrono::steady_clock::now();
                MaestroExecution::FrameOutcomes outcomes;
                {
                    nb::gil_scoped_release release;
                    outcomes = plan.SampleCounts(count, resolve_seed(seed));
                }
                nb::dict out;
                out["counts"] = CountsDict(outcomes);
                out["sampling_strategy"] = "reference_frame_v1";
                out["simulator"] = Simulators::SimulatorType::kQCSim;
                out["method"] = Simulators::SimulationType::kStabilizer;
                out["time_taken"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                return out;
            },
            "shots"_a, "seed"_a = nb::none(),
            "The histogram of exactly the rows sample(shots, seed) draws: 'counts' maps classical-bit-0-first bitstrings "
            "to counts.")
        .def_prop_ro("num_qubits", &ReferenceFrameSampler::Qubits, "Qubits of the compiled register.")
        .def_prop_ro("num_clbits", &ReferenceFrameSampler::Width, "Columns of each row: the classical register width.");
    m.attr("_ReferenceFrameSampler") = m.attr("ReferenceFrameSampler");

    // Batched extended-stabilizer frames behind the same interface. Workers
    // and the amplitude memory budget come from the compiling config.
    struct ExtendedFramePlan
    {
        MaestroExecution::ExtendedFrameSampler plan;
        size_t workers = 16;
        size_t budget_mb = 1024;
        // noisy_execute realizes T1 relaxation as a reset drawn once per
        // realization; frames draw a Pauli per shot instead, which changes the
        // correlations between the shots that share a realization. Set when
        // the compiled circuit's noise can draw such a reset.
        bool sampled_resets = false;

        size_t Realizations(size_t shots, std::optional<int> realizations) const
        {
            if (realizations && *realizations < 1)
                throw nb::value_error("noise_realizations must be >= 1.");
            const size_t count = realizations ? std::min(shots, static_cast<size_t>(*realizations)) : shots;
            if (count < shots && sampled_resets)
                throw nb::value_error("noise_realizations below shots is not supported with finite-T1 relaxation on the circuit's qubits: "
                                      "noisy_execute shares a sampled reset within each realization, which frames cannot represent. Omit "
                                      "noise_realizations, or use noisy_execute.");
            return count;
        }
    };

    nb::class_<ExtendedFramePlan>(m, "ExtendedFrameSampler",
                                  "A noisy extended_stabilizer circuit compiled to batched Pauli frames (see compile_reference_sampler).\n\n"
                                  "Every call draws shots in batches that share one Clifford basis, with a Pauli frame and amplitudes per "
                                  "shot. By default every shot has independent noise; noise_realizations shares one draw of the circuit's "
                                  "errors among the shots of each realization, as noisy_execute does, and raises ValueError when the circuit's "
                                  "noise includes finite-T1 relaxation, which noisy_execute realizes as a shared reset. Equal seeds give equal "
                                  "rows, whatever the worker count or memory budget. The budget is soft, as noisy_execute's: a shot that alone "
                                  "exceeds it runs by itself beyond it.")
        .def(
            "sample",
            [resolve_seed, require_shots](const ExtendedFramePlan &self, int shots, std::optional<uint64_t> seed, std::optional<int> noise_realizations) {
                const size_t count = require_shots(shots);
                const size_t realizations = self.Realizations(count, noise_realizations);
                const auto start = std::chrono::steady_clock::now();
                std::vector<uint8_t> samples;
                MaestroExecution::FrameOutcomes unused;
                {
                    // A soft budget, as noisy_execute's: a shot that alone exceeds it
                    // runs by itself beyond it. A strict one would fail calls by their
                    // outcomes, and a caller's retry elsewhere would redraw those.
                    nb::gil_scoped_release release;
                    const uint64_t drawn = resolve_seed(seed);
                    self.plan.SampleWithin(count, realizations, {drawn, drawn}, true, self.workers, self.budget_mb, samples, unused, true);
                }
                samples.resize(count * self.plan.Width());
                nb::dict out;
                out["samples"] = MakeSamples(std::move(samples), count, self.plan.Width());
                out["sampling_strategy"] = "extended_frame_v1";
                out["simulator"] = Simulators::SimulatorType::kQCSim;
                out["method"] = Simulators::SimulationType::kExtendedStabilizer;
                out["noise_realizations"] = realizations;
                out["time_taken"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                return out;
            },
            "shots"_a, "seed"_a = nb::none(), "noise_realizations"_a = nb::none(),
            "Draw shots rows. Returns a dict with 'samples', a (shots, num_clbits) uint8 array in classical-bit order, "
            "and 'sampling_strategy' 'extended_frame_v1'. An omitted seed draws fresh entropy.")
        .def(
            "sample_counts",
            [resolve_seed, require_shots](const ExtendedFramePlan &self, int shots, std::optional<uint64_t> seed, std::optional<int> noise_realizations) {
                const size_t count = require_shots(shots);
                const size_t realizations = self.Realizations(count, noise_realizations);
                const auto start = std::chrono::steady_clock::now();
                std::vector<uint8_t> unused;
                MaestroExecution::FrameOutcomes outcomes;
                {
                    nb::gil_scoped_release release;
                    const uint64_t drawn = resolve_seed(seed);
                    self.plan.SampleWithin(count, realizations, {drawn, drawn}, false, self.workers, self.budget_mb, unused, outcomes, true);
                }
                nb::dict out;
                out["counts"] = CountsDict(outcomes);
                out["sampling_strategy"] = "extended_frame_v1";
                out["simulator"] = Simulators::SimulatorType::kQCSim;
                out["method"] = Simulators::SimulationType::kExtendedStabilizer;
                out["noise_realizations"] = realizations;
                out["time_taken"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                return out;
            },
            "shots"_a, "seed"_a = nb::none(), "noise_realizations"_a = nb::none(),
            "The histogram of exactly the rows sample(shots, seed, noise_realizations) draws: 'counts' maps "
            "classical-bit-0-first bitstrings to counts.")
        .def_prop_ro(
            "num_qubits", [](const ExtendedFramePlan &self) { return self.plan.Qubits(); }, "Qubits of the compiled register.")
        .def_prop_ro(
            "num_clbits", [](const ExtendedFramePlan &self) { return self.plan.Width(); }, "Columns of each row: the classical register width.");
    const auto compile_reference = [](const CircuitPtr &circuit, const noise::NoiseModel *model, const SimulatorConfig &config) -> nb::object {
        require_circuit(circuit);
        config.Validate();
        static const noise::NoiseModel no_noise;
        if (!model)
            model = &no_noise;
        if (!model->inject_noise_covers_model())
            return nb::none();
        const size_t qubits = std::max(size_t{1}, circuit->GetMaxQubitIndex() + 1);
        const size_t width = ClassicalWidth(circuit);
        // The QCSim extended stabilizer runs its whole gate set on batched
        // frames, exactly: a pruned one keeps scalar trajectories.
        if (config.simulator_type == Simulators::SimulatorType::kQCSim && config.simulation_type == Simulators::SimulationType::kExtendedStabilizer &&
            !MaestroExecution::HasCandidateList(config) && !config.enable_sampling_reduction && !MaestroExecution::SetsExtendedStabilizerApproximation(config))
        {
            std::optional<MaestroExecution::ExtendedFrameSampler> plan;
            {
                nb::gil_scoped_release release;
                auto channels = noise::inject_exact_noise(circuit, *model);
                noise::attach_readout_error(channels, *model);
                plan = MaestroExecution::CompileExtendedFrameSampler(channels, qubits, width);
            }
            if (!plan)
                return nb::none();
            return nb::cast(ExtendedFramePlan{std::move(*plan), MaestroExecution::EffectiveMaxSimulators(config).value_or(0),
                                              MaestroExecution::RealizationBudgetMB(config), model->has_sampled_resets_on(*circuit)});
        }
        if (!MaestroExecution::AdmitsReferenceFrames(config))
            return nb::none();
        std::optional<ReferenceFrameSampler> plan;
        {
            nb::gil_scoped_release release;
            auto channels = noise::inject_exact_noise(circuit, *model);
            noise::attach_readout_error(channels, *model);
            plan = MaestroExecution::CompileReferenceSampler(channels, qubits, width);
        }
        if (plan)
            return nb::cast(std::move(*plan));
        return nb::none();
    };
    m.def("compile_reference_sampler", compile_reference, "circuit"_a, "noise_model"_a.none() = nb::none(), "config"_a = SimulatorConfig{},
          "Compile a Clifford circuit, with the incoherent channels of noise_model as independent per-shot channels, into a "
          "reusable ReferenceFrameSampler. The channels must be Pauli mixtures: Pauli and depolarizing noise, phase damping, "
          "dephasing with T1 infinite, and readout errors qualify; amplitude damping and finite-T1 relaxation do not, except "
          "at excited population 0.5, where relaxation is a Pauli mixture. Channels apply exactly: where noisy_execute "
          "clamps T2 to T1 (T1 < T2 <= 2 T1 on the methods that hold no channels, with a ThermalApproximationWarning), "
          "compiled samplers keep T2. "
          "With a QCSim ExtendedStabilizer config (no candidate list or sampling reduction), any circuit of its gates "
          "compiles instead into an ExtendedFrameSampler: batched Pauli frames sharing one Clifford basis, with the same "
          "sample/sample_counts interface and an optional noise_realizations. "
          "Returns None when frames do not apply: non-Clifford gates (except on ExtendedStabilizer), classical control, other "
          "channels, no measurements, coherent/correlated/crosstalk noise, or a config that excludes the QCSim stabilizer "
          "(another backend, or a fixed method other than Stabilizer and ExtendedStabilizer).");
    m.def("_compile_reference_sampler", compile_reference, "circuit"_a, "noise_model"_a.none() = nb::none(), "config"_a = SimulatorConfig{});

    // --- QASM Tools ---
    nb::class_<qasm::QasmToCirc<double>>(m, "QasmToCirc")
        .def(nb::init<>())
        .def(
            "parse_and_translate",
            [](qasm::QasmToCirc<double> &self, const std::string &qasm_str, const std::unordered_map<std::string, double> &params) {
                auto circuit = self.ParseAndTranslateWithParams(qasm_str, params);
                if (self.Failed() || !circuit)
                {
                    throw nb::value_error(("Failed to parse QASM string: " + self.GetErrorMessage()).c_str());
                }
                return circuit;
            },
            "qasm_str"_a, "params"_a = std::unordered_map<std::string, double>{},
            "Parse an OpenQASM string and translate it into a circuit.\n\n"
            "Args:\n"
            "    qasm_str: The QASM program text.\n"
            "    params: Optional dict binding QASM3 `input` declarations "
            "(str -> float) at parse time.")
        .def("failed", &qasm::QasmToCirc<double>::Failed)
        .def("get_error_message", &qasm::QasmToCirc<double>::GetErrorMessage)
        .def("get_inputs", &qasm::QasmToCirc<double>::GetInputs,
             "The names declared by QASM3 `input` statements, in declaration "
             "order.");

    // --- Module Level Convenience Functions ---

    // 1. simple_execute (Overloaded)
    // Variant A: Circuit Object
    m.def("simple_execute", &execute_core, "circuit"_a, "config"_a = SimulatorConfig{}, "shots"_a = 1024, "return_samples"_a = false);

    // Variant B: QASM String
    m.def(
        "simple_execute",
        [](const std::string &qasm, const SimulatorConfig &config, int shots, bool return_samples) {
            auto circuit = ParseQasmCircuit(qasm);
            return execute_core(circuit, config, shots, return_samples);
        },
        "qasm_circuit"_a, "config"_a = SimulatorConfig{}, "shots"_a = 1024, "return_samples"_a = false);

    // 2. simple_estimate (Overloaded)
    // Variant A: Circuit Object
    m.def(
        "simple_estimate",
        [](std::shared_ptr<Circuits::Circuit<double>> circuit, const nb::object &obs, const SimulatorConfig &config) {
            return estimate_core(circuit, ParseObservables(obs), config);
        },
        "circuit"_a, "observables"_a, "config"_a = SimulatorConfig{});

    // Variant B: QASM String
    m.def(
        "simple_estimate",
        [](const std::string &qasm, const nb::object &obs, const SimulatorConfig &config) {
            auto circuit = ParseQasmCircuit(qasm);
            return estimate_core(circuit, ParseObservables(obs), config);
        },
        "qasm_circuit"_a, "observables"_a, "config"_a = SimulatorConfig{});

    // 2b. batch_estimate
    m.def(
        "batch_estimate",
        [](const nb::object &circuits, const nb::object &observables, const SimulatorConfig &config, const std::string &execution_mode, size_t max_workers,
           std::optional<size_t> memory_budget_mb, const nb::object &parameter_sets, const nb::object &seeds) {
            const MaestroExecution::BatchEstimationOptions options{execution_mode, max_workers,
                                                                   memory_budget_mb ? *memory_budget_mb : Utils::MachineTrajectoryBudgetMB()};
            options.Validate();
            config.Validate();
            const auto batch = ParseEstimationBatch(circuits, observables, parameter_sets, max_workers);
            std::vector<std::optional<uint64_t>> row_seeds;
            if (!seeds.is_none())
            {
                row_seeds = nb::cast<std::vector<std::optional<uint64_t>>>(seeds);
                if (row_seeds.size() != batch.circuits.size())
                    throw nb::value_error("seeds needs one entry per circuit.");
            }

            MaestroExecution::BatchEstimationResult result;
            {
                nb::gil_scoped_release release;
                result = MaestroExecution::EstimateCircuitBatch(batch.circuits, batch.terms, config, options, row_seeds);
            }
            nb::dict out;
            out["expectation_values"] = nb::cast(result.values);
            out["time_taken"] = result.time_taken;
            out["batched_jobs"] = result.batched_jobs;
            out["batched_terms"] = result.batched_terms;
            out["fallback_circuits"] = result.fallback_circuits;
            out["max_cone_qubits"] = result.max_cone_qubits;
            out["fallback_workers"] = result.fallback_workers;
            out["backend"] = result.backend;
            return out;
        },
        "circuits"_a, "observables"_a, "config"_a = SimulatorConfig{}, nb::kw_only(), "execution_mode"_a = "auto", "max_workers"_a = 0,
        "memory_budget_mb"_a = nb::none(), "parameter_sets"_a = nb::none(), "seeds"_a = nb::none(),
        "Expectation values of independent circuits, returned in input order.\n\n"
        "Eligible QCSim CPU circuits share a pool of exact statevector cone jobs. "
        "Other work uses the ordinary estimator with bounded concurrency and its configured accuracy. "
        "Automatic mode preserves a fixed MPS method; cones explicitly permits exact statevector decomposition.\n\n"
        "Args:\n"
        "    circuits: List of QASM strings or circuits; or a QASM3 input template with parameter_sets.\n"
        "    observables: Shared Pauli strings (list or ';'-separated), or one list per circuit.\n"
        "    config: SimulatorConfig, including causal-cone and method settings.\n"
        "    execution_mode: auto respects the config. whole disables cones. cones explicitly enables "
        "per-term cones for eligible circuits, including when config disables causal-cone reduction.\n"
        "    max_workers: Upper bound on workers. Zero selects automatic concurrency. Fallback runs serially "
        "when a possible method has no memory estimate. MPS and MPO use the register width and any configured bond cap.\n"
        "    memory_budget_mb: State/workspace budget in MiB (default half the machine's memory), capped by an explicit "
        "trajectory_max_memory_mb. "
        "A planned dense statevector or density matrix must fit even with one worker. Workspace and non-dense estimates "
        "can limit concurrency to one. Actual process memory can exceed the budget.\n"
        "    parameter_sets: Dictionaries binding QASM3 input names, in result order.\n"
        "    seeds: Optional per-circuit simulation seeds, in result order. Each entry replaces config.seed; "
        "None requests fresh randomness for that circuit.\n\n"
        "Returns:\n"
        "    dict with expectation_values (one list per circuit), time_taken (native estimation seconds), "
        "batched_jobs (distinct cone executions), batched_terms (observable entries evaluated by those jobs), "
        "fallback_circuits, fallback_workers, max_cone_qubits, "
        "and backend ('cpu_batched' or 'per_circuit').");

    // 3. incremental_evolve
    // Runs time evolution incrementally: executes init_circuit once, then
    // applies trotter_step repeatedly, computing expectation values at
    // specified measurement steps. Uses the simulator's persistent state
    // to avoid re-simulating from scratch at each measurement point.
    m.def(
        "incremental_evolve",
        [](std::shared_ptr<Circuits::Circuit<double>> init_circuit, std::shared_ptr<Circuits::Circuit<double>> trotter_step,
           const std::vector<int> &measure_at_steps, const nb::object &observables, const SimulatorConfig &config) {
            return incremental_evolve_core(init_circuit, trotter_step, measure_at_steps, ParseObservables(observables), config);
        },
        "init_circuit"_a, "trotter_step"_a, "measure_at_steps"_a, "observables"_a, "config"_a = SimulatorConfig{},
        "Incremental time evolution with persistent simulator state.\n\n"
        "Creates a single simulator, executes init_circuit once, then applies\n"
        "trotter_step incrementally, carrying classical bits across steps. Each\n"
        "observation precedes the fragment's terminal readout. A later step executes\n"
        "that readout only if it consumes the classical result. Mid-circuit\n"
        "measurements and sampled channels select one trajectory. At each requested step, computes\n"
        "expectation values for the given observables without re-simulating\n"
        "from scratch. Cost: O(total_steps) instead of O(sum of step "
        "indices).\n\n"
        "Args:\n"
        "    init_circuit: Circuit preparing the initial state.\n"
        "    trotter_step: Circuit for one Trotter step.\n"
        "    measure_at_steps: List of step indices at which to measure.\n"
        "    observables: Pauli strings to measure (list or ';'-separated).\n"
        "    config: SimulatorConfig for backend selection.\n\n"
        "Returns:\n"
        "    dict with 'expectation_values' (list of lists), 'steps', "
        "'time_taken'. 'estimate_evaluation' is 'single_trajectory' when\n"
        "    branches can be sampled, or 'deterministic' for deterministic evolution.");

    // --- QuEST Library Management ---
    m.def(
        "init_quest", []() { return Simulators::SimulatorsFactory::InitQuestLibrary(); }, "Initialize the QuEST simulation library. Returns True on success.");

    m.def(
        "is_quest_available", []() { return Simulators::SimulatorsFactory::IsQuestLibraryAvailable(); },
        "Check whether the QuEST simulation library is loaded and available.");

#ifdef __linux__
    m.def(
        "finalize_distributed_mpi_gpu", []() { Simulators::SimulatorsFactory::FinalizeDistributedMpiGpuBackend(); },
        "Terminal shutdown after all MPI GPU states are destroyed, before "
        "MPI.Finalize().");
    m.def(
        "is_distributed_gpu_available", []() { return Simulators::SimulatorsFactory::IsDistributedGpuAvailable(); },
        "Non-throwing probe of the local distributed plugin and devices, without "
        "license admission or state allocation. Returns False for missing or "
        "incompatible plugins.");
#endif
    // --- GPU Library Management ---
    m.def(
        "init_gpu", []() { return Simulators::SimulatorsFactory::InitGpuLibrary(); }, "Initialize the GPU simulation library. Returns True on success.");

    m.def(
        "is_gpu_available", []() { return Simulators::SimulatorsFactory::IsGpuLibraryAvailable(); },
        "Check availability of the default GPU, initializing it lazily.");

    m.def(
        "select_gpu_device", [](int deviceId) { Simulators::SimulatorsFactory::SelectGpuDevice(deviceId); },
        "Select the default CUDA device for future simulators and init_gpu(). "
        "SimulatorConfig.gpu_device overrides this default; existing simulators "
        "keep their device.");

    m.def(
        "get_gpu_device_count", []() { return Simulators::SimulatorsFactory::GetGpuDeviceCount(); },
        "Number of CUDA-capable devices visible to the process, or 0 if the "
        "GPU library cannot be loaded or none are visible; -1 on CUDA discovery "
        "errors. "
        "Does not initialize a simulator.");

    m.def(
        "_capabilities_json",
        []() {
            char *raw = MaestroGetCapabilitiesJson();
            const std::string text(raw ? raw : "{}");
            FreeResult(raw);
            return text;
        },
        "The capabilities of the native request API as JSON, with the build's identity (see build_info).");

    // --- Probability / Amplitude Access ---
    m.def(
        "get_probabilities",
        [](std::shared_ptr<Circuits::Circuit<double>> circuit, const SimulatorConfig &config) -> nb::list {
            const auto probabilities = probabilities_core(circuit, config);
            nb::list probs;
            for (const double probability : probabilities)
                probs.append(probability);
            return probs;
        },
        "circuit"_a, "config"_a = SimulatorConfig{},
        "Get the full probability distribution after executing a circuit.\n\n"
        "A backend that evolves channels exactly returns the ensemble distribution. A backend that samples "
        "channels, including QCSim PathIntegral, returns the probabilities of one trajectory. "
        "End measurements are not executed.");

    m.def(
        "get_statevector", [](std::shared_ptr<Circuits::Circuit<double>> circuit, const SimulatorConfig &config) { return statevector_core(circuit, config); },
        "circuit"_a, "config"_a = SimulatorConfig{},
        "Get the full statevector (complex amplitudes) after executing a circuit. "
        "On a backend that samples channels, this is the state of one trajectory.");

    m.def(
        "mirror_fidelity",
        [](std::shared_ptr<Circuits::Circuit<double>> circuit, const SimulatorConfig &config, int shots, bool full_amplitude,
           std::optional<nb::object> observables) { return mirror_fidelity_core(circuit, config, shots, full_amplitude, observables); },
        "circuit"_a, "config"_a = SimulatorConfig{}, "shots"_a = 1024, "full_amplitude"_a = false, "observables"_a = nb::none(),
        "Compute mirror fidelity: run a circuit forward then its adjoint in "
        "reverse, returning ``P(|0...0>)``. Uses shot-based sampling by "
        "default. Set full_amplitude=True for exact statevector "
        "computation (small circuits only). Pass observables (a Pauli "
        "string, ';'-separated string or list) to instead return the "
        "expectation of each observable on the mirror circuit: a float "
        "for a single string, otherwise a list. " MAESTRO_UNITARY_PREPARATION_DOC);

    m.def(
        "inner_product",
        [](const std::shared_ptr<Circuits::Circuit<double>> &circuit_1, const std::shared_ptr<Circuits::Circuit<double>> &circuit_2,
           const SimulatorConfig &config) { return inner_product_core(circuit_1, circuit_2, config); },
        "circuit_1"_a, "circuit_2"_a, "config"_a = SimulatorConfig{},
        "Compute the inner product ``<psi_1|psi_2> = <0|U1^dag U2|0>`` between "
        "two circuits' output states, using ProjectOnZero. " MAESTRO_UNITARY_PREPARATION_DOC);

    // =========================================================================
    // Path Integral: Single-State Probability
    // =========================================================================

    m.def("state_probability", &state_probability_core, "circuit"_a, "target_state"_a,
          "Compute the probability of a specific output state using the Pauli "
          "path integral simulator.\n\n"
          "This is the path integral's key advantage: it computes a single "
          "amplitude ``<target_state|U|0...0>`` without building the full "
          "statevector, making it efficient for large circuits with few "
          "branching gates. " MAESTRO_UNITARY_PREPARATION_DOC "\n\n"
          "Args:\n"
          "    circuit: The QuantumCircuit to evaluate. Any measurements must be unconditional and terminal on their respective qubits.\n"
          "    target_state: A bitstring like '10001001' (qubit 0 is leftmost).\n\n"
          "Returns:\n"
          "    dict with 'probability', 'amplitude', 'target_state', "
          "'time_taken'.");

    // QASM variant
    m.def(
        "state_probability",
        [](const std::string &qasm, const std::string &target_state) -> nb::dict {
            if (target_state.empty())
                throw nb::value_error("target_state must be a non-empty bitstring.");

            auto circuit = ParseQasmCircuit(qasm);

            return state_probability_core(circuit, target_state);
        },
        "qasm_circuit"_a, "target_state"_a,
        "Compute the probability of a specific output state from a QASM "
        "circuit using the Pauli path integral simulator. " MAESTRO_UNITARY_PREPARATION_DOC);
}

} // namespace maestro_bindings
