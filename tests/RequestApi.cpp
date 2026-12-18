// Small, independent checks of the public C ABI; no Python or GPU is required.
#include "../Utils/Threads/RealizationWorkers.h"
#include "../maestrolib/Interface.h"
#include "NativeTestSuites.h"
#include <algorithm>
#include <boost/json.hpp>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace j = boost::json;
extern "C" int maestro_request_c_header_test(void);
static unsigned checks = 0;
void TestRequestNoiseAndOptions();
void TestRequestSeedParsing();
void TestNetworkBondDefaults();
void TestGateFusionConfiguration();
void TestVirtualRoutingConfiguration();
void TestTypedTrajectoryConfiguration();
void TestFrameCountPolicy();
void TestFusionPublicInterfaces();
void TestPauliPropagatorDedupDefault();
void TestPauliTuningForwarding();
void TestExtendedStabilizerConfiguration();
void TestAutomaticGpuMixedStateFallback();
void TestFixedBackendShotReuse();
void TestNetworkSimulatorPlaceholders();
void TestCandidateWorkerBudget();
void TestMixedStateExecution();
void TestNativeExtensions(const j::object &capabilities);

void Check(bool condition, const char *message)
{
    ++checks;
    if (!condition)
        throw std::runtime_error(message);
}

j::object Request(const char *operation, size_t n, const std::string &body, const char *method = "statevector", size_t bits = 0)
{
    j::object execution{{"seed", 123}};
    if (std::string(operation) == "execute" || std::string(operation) == "checkpoint_batch")
        execution["shots"] = 80;
    return {{"schema_version", 2},
            {"operation", operation},
            {"circuit", j::object{{"format", "openqasm"},
                                  {"num_qubits", n},
                                  {"num_clbits", bits ? bits : n},
                                  {"source", "OPENQASM 2.0;\n// this newline must survive\nqreg q[" + std::to_string(n) + "]; creg c[" +
                                                 std::to_string(bits ? bits : n) + "];\n" + body}}},
            {"simulator", j::object{{"backend", "qcsim"}, {"method", method}}},
            {"execution", execution}};
}

j::object Call(const j::object &request, bool success = true, bool validate = false)
{
    const auto input = j::serialize(request);
    char *result = validate ? MaestroValidateRequestJson(input.c_str()) : MaestroRunRequestJson(input.c_str());
    Check(result != nullptr, "Null native result");
    const std::string output(result);
    FreeResult(result);
    auto parsed = j::parse(output).as_object();
    if (parsed.at("ok").as_bool() != success)
        throw std::runtime_error(input + "\n" + output);
    ++checks;
    return parsed;
}

void TestFrameCountRequests()
{
    auto request = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q -> c;", "stabilizer");
    request["execution"].as_object()["seed"] = 0;
    request["simulator"].as_object()["options"] = j::object{{"counts_policy", "auto"}};
    const auto seededAuto = Call(request);
    Check(seededAuto.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1", "Seeded automatic native counts did not select frames");
    Check(Call(request).at("counts") == seededAuto.at("counts"), "Seeded automatic native counts did not replay");
    request["simulator"].as_object()["options"] = j::object{{"counts_policy", "frame_v1"}};
    const auto framed = Call(request);
    Check(framed.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1", "Explicit native frame counts did not select frames");
    Check(Call(request).at("counts") == framed.at("counts"), "Seeded native frame counts did not replay");
    request["execution"].as_object().erase("seed");
    request["simulator"].as_object()["options"] = j::object{{"counts_policy", "auto"}};
    const auto automatic = Call(request);
    Check(automatic.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1", "Unseeded native counts did not select frames");
    const auto resolved = automatic.at("execution_metadata").at("configured_options").at("counts_policy");
    Check(resolved == "frame_v1", "Native metadata did not record the resolved count policy");
    request["execution"].as_object()["seed"] = automatic.at("seed");
    request["simulator"].as_object()["options"] = j::object{{"counts_policy", resolved}};
    Check(Call(request).at("counts") == automatic.at("counts"), "Native frame seed and resolved policy did not replay");

    auto noisy = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q[0]->c[0]; h q[1]; measure q[1]->c[3];", "stabilizer", 5);
    noisy["execution"].as_object().erase("seed");
    noisy["execution"].as_object()["shots"] = 137;
    noisy["noise"] =
        j::object{{"mode", "pauli"},
                  {"evaluation", "trajectories"},
                  {"realizations", 137},
                  {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.13}},
                                        j::object{{"kind", "readout"}, {"targets", j::array{1}}, {"p_meas1_prep0", 0.17}, {"p_meas0_prep1", 0.29}}}}};
    noisy["simulator"].as_object()["options"] = j::object{{"counts_policy", "auto"}};
    const auto noisyAutomatic = Call(noisy);
    Check(noisyAutomatic.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1", "Unseeded noisy native counts did not select frames");
    Check(noisyAutomatic.at("noise").at("realizations").to_number<size_t>() == 137, "Noisy frame metadata lost independent realizations");
    const auto noisyPolicy = noisyAutomatic.at("execution_metadata").at("configured_options").at("counts_policy");
    Check(noisyPolicy == "frame_v1", "Noisy native metadata did not record the resolved count policy");
    // Frames draw every shot themselves: no realization worker runs, so none is reported, for counts or for rows.
    Check(!noisyAutomatic.at("execution_metadata").as_object().contains("realization_workers"),
          "Counts drawn by frames reported realization workers that never ran");
    auto noisyRows = noisy;
    noisyRows["execution"].as_object()["return_samples"] = true;
    noisyRows["simulator"].as_object()["options"] = j::object{{"counts_policy", "auto"}, {"max_simulators", 4}};
    const auto rowFrames = Call(noisyRows).at("execution_metadata").as_object();
    Check(rowFrames.at("sampling_strategy") == "reference_frame_v1", "Unseeded noisy native rows did not select frames");
    Check(!rowFrames.contains("realization_workers"), "Rows drawn by frames reported realization workers that never ran");
    uint64_t total = 0;
    for (const auto &entry : noisyAutomatic.at("counts").as_object())
    {
        Check(entry.key().size() == 5, "Noisy native frame counts changed declared classical width");
        total += entry.value().to_number<uint64_t>();
    }
    Check(total == 137, "Noisy native frame counts lost shots");

    auto replay = noisy;
    replay["execution"].as_object()["seed"] = noisyAutomatic.at("seed");
    replay["noise"].as_object()["seed"] = noisyAutomatic.at("noise").at("seed");
    replay["simulator"].as_object()["options"] = j::object{{"counts_policy", noisyPolicy}};
    const auto noisyReplay = Call(replay);
    Check(noisyReplay.at("counts") == noisyAutomatic.at("counts"), "Returned noisy frame seeds and resolved policy did not replay");
    Check(noisyReplay.at("seed") == noisyAutomatic.at("seed") && noisyReplay.at("noise").at("seed") == noisyAutomatic.at("noise").at("seed"),
          "Noisy native replay changed its returned seeds");

    // An explicit candidate list without the stabilizer binds both frame
    // policies, even for a requested Stabilizer method: the listed backend runs.
    for (const char *policy : {"auto", "frame_v1"})
    {
        auto restricted = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q -> c;", "stabilizer");
        restricted["execution"].as_object().erase("seed");
        auto &simulator = restricted["simulator"].as_object();
        simulator["selection"] = "automatic";
        simulator["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "statevector"}}};
        simulator["options"] = j::object{{"counts_policy", policy}};
        const auto result = Call(restricted);
        const auto &metadata = result.at("execution_metadata").as_object();
        const auto *strategy = metadata.if_contains("sampling_strategy");
        Check(!(strategy && *strategy == "reference_frame_v1") && metadata.at("method") == "statevector",
              "A frame policy replaced the backend an explicit candidate list allows");
    }

    // auto keeps a requested non-Stabilizer method, also under automatic
    // selection, unless the request's candidate list admits the stabilizer.
    for (const char *selection : {"fixed", "automatic", "candidates"})
    {
        const std::string mode(selection);
        auto statevector = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q -> c;", "statevector");
        statevector["execution"].as_object().erase("seed");
        auto &simulator = statevector["simulator"].as_object();
        simulator["selection"] = mode == "fixed" ? "fixed" : "automatic";
        if (mode == "candidates")
            simulator["candidates"] =
                j::array{j::object{{"backend", "qcsim"}, {"method", "statevector"}}, j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}};
        const auto result = Call(statevector);
        const auto *strategy = result.at("execution_metadata").as_object().if_contains("sampling_strategy");
        const bool framed = strategy && *strategy == "reference_frame_v1";
        Check(framed == (mode == "candidates"), "Automatic native counts replaced a method the ordinary executor would honor");
        uint64_t total = 0;
        for (const auto &entry : result.at("counts").as_object())
        {
            Check(entry.key() == "00" || entry.key() == "11", "Native Bell counts left the Bell support");
            total += entry.value().to_number<uint64_t>();
        }
        Check(total == 80 && result.at("shots").to_number<uint64_t>() == 80, "Native Bell counts lost shots");
    }

    // Both seed sources, including zero, retain the automatic frame path.
    // The noise seed also seeds measurements when there is no execution seed.
    for (const bool simulatorSeed : {false, true})
    {
        auto seeded = noisy;
        if (simulatorSeed)
            seeded["execution"].as_object()["seed"] = 0;
        else
            seeded["noise"].as_object()["seed"] = 0;
        seeded["simulator"].as_object()["options"] = j::object{{"counts_policy", "auto"}};
        const auto seededAutomatic = Call(seeded);
        Check(seededAutomatic.at("seed").to_number<uint64_t>() == 0, "Native automatic counts lost explicit seed zero");
        Check(seededAutomatic.at("counts") == Call(seeded).at("counts"), "Native noisy seed zero did not replay");
        const auto *strategy = seededAutomatic.at("execution_metadata").as_object().if_contains("sampling_strategy");
        Check(strategy && *strategy == "reference_frame_v1", "Explicit native seed zero disabled automatic frames");
    }

    auto terminal = noisy;
    terminal["simulator"].as_object()["method"] = "statevector";
    terminal["execution"].as_object()["shots"] = 512;
    terminal["noise"].as_object()["realizations"] = 1;
    terminal["noise"].as_object()["seed"] = 0;
    auto &options = terminal["simulator"].as_object()["options"].as_object();
    const auto automaticCounts = Call(terminal);
    Check(automaticCounts.at("seed").to_number<uint64_t>() == 0 &&
              automaticCounts.at("execution_metadata").at("configured_options").at("counts_policy") == "multinomial_v1",
          "A noise-only seed disabled automatic terminal counts");
    options["counts_policy"] = "multinomial_v1";
    Check(Call(terminal).at("counts") == automaticCounts.at("counts"), "Noise-seeded automatic counts did not replay");

    // Shots that share a noise realization are batched like one terminal
    // request: two realizations resolve to the adaptive policy as one does.
    auto shared = terminal;
    shared["execution"].as_object()["shots"] = 2048;
    shared["noise"].as_object()["realizations"] = 2;
    auto &sharedOptions = shared["simulator"].as_object()["options"].as_object();
    sharedOptions["counts_policy"] = "auto";
    const auto sharedCounts = Call(shared);
    Check(sharedCounts.at("noise").at("realizations").to_number<size_t>() == 2 &&
              sharedCounts.at("execution_metadata").at("configured_options").at("counts_policy") == "multinomial_v1",
          "Shared noise realizations did not resolve to adaptive terminal counts");
    sharedOptions["counts_policy"] = "multinomial_v1";
    Check(Call(shared).at("counts") == sharedCounts.at("counts"), "Shared-realization automatic counts differ from the explicit policy");

    terminal["execution"].as_object()["return_samples"] = true;
    for (const char *policy : {"auto", "multinomial_v1"})
    {
        options["counts_policy"] = policy;
        const auto seededRows = Call(terminal).at("samples");
        Check(Call(terminal).at("samples") == seededRows, "Adaptive ordered noise-seeded rows did not replay");
    }
}

void TestSeededSharedRealizationWorkers()
{
    // More than one shot shares each sampled noisy circuit. Outer workers
    // must execute the whole batch, with stable realization seeds, rather
    // than silently running one shot or falling back because a seed is set.
    for (const char *method : {"statevector", "density_matrix", "matrix_product_state"})
        for (const bool dynamic : {false, true})
        {
            auto request =
                Request("execute", 2,
                        dynamic ? "h q[0]; cx q[0],q[1]; measure q[0]->c[0]; h q[0]; measure q->c;" : "h q[0]; cx q[0],q[1]; h q[1]; measure q->c;", method);
            request["execution"].as_object()["shots"] = 257;
            request["execution"].as_object()["seed"] = 0;
            request["noise"] = j::object{{"mode", "pauli"},
                                         {"evaluation", "trajectories"},
                                         {"realizations", 19},
                                         {"seed", 7},
                                         {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.17}}}}};
            auto &simulator = request["simulator"].as_object();
            simulator["selection"] = "fixed";
            simulator["options"] = j::object{{"counts_policy", "multinomial_v1"}, {"trajectory_policy", "shot_v1"}, {"max_simulators", 1}};
            if (std::string(method) == "matrix_product_state")
                simulator["options"].as_object()["max_bond_dimension"] = 4;
            const auto serial = Call(request);
            Check(serial.at("execution_metadata").at("realization_workers").to_number<size_t>() == 1,
                  "Native max_simulators=1 did not constrain realization workers");
            simulator["options"].as_object()["max_simulators"] = 4;
            const auto parallel = Call(request);
            Check(parallel.at("shots").to_number<size_t>() == 257 && parallel.at("counts") == serial.at("counts"),
                  "Parallel shared realizations changed their logical seeds or lost shots");
            Check(Call(request).at("counts") == parallel.at("counts"), "Seeded shared realizations did not replay");
            const auto workers = parallel.at("execution_metadata").at("realization_workers").to_number<size_t>();
            const auto expectedWorkers = Utils::RealizationWorkerCount(19, 4);
            const auto workerMessage = "Multi-shot native worker budget for " + std::string(method) + (dynamic ? " dynamic" : " terminal") + ": got " +
                                       std::to_string(workers) + ", expected " + std::to_string(expectedWorkers);
            Check(workers == expectedWorkers, workerMessage.c_str());
        }

    // A 15-qubit SV occupies 0.5 MiB. Three MiB hold one reserved source
    // plus only one worker's three retained states, not two such workers.
    auto bounded = Request("execute", 15, "h q; measure q[0]->c[0]; h q[0]; measure q->c;");
    bounded["execution"].as_object()["shots"] = 12;
    bounded["noise"] = j::object{{"mode", "pauli"},
                                 {"evaluation", "trajectories"},
                                 {"realizations", 4},
                                 {"seed", 7},
                                 {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.17}}}}};
    bounded["simulator"].as_object()["selection"] = "fixed";
    bounded["simulator"].as_object()["options"] =
        j::object{{"counts_policy", "multinomial_v1"}, {"trajectory_policy", "shot_v1"}, {"max_simulators", 4}, {"trajectory_max_memory_mb", 3}};
    const auto limited = Call(bounded);
    Check(limited.at("execution_metadata").at("realization_workers").to_number<size_t>() == 1,
          "Dynamic realization workers exceeded the three-state memory budget");
    Check(limited.at("shots").to_number<size_t>() == 12 && Call(bounded).at("counts") == limited.at("counts"),
          "Memory-limited shared realizations lost shots or reproducibility");

    // A two-qubit MPS with bond cap 4 is budgeted at just over 1 MiB per
    // state. Eight MiB leave six slots after the reserved source: enough for
    // only one four-copy dynamic worker, not two three-copy workers.
    auto tensor = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q[0]->c[0]; h q[0]; measure q->c;", "matrix_product_state");
    tensor["execution"].as_object()["shots"] = 12;
    tensor["execution"].as_object()["seed"] = 0;
    tensor["noise"] = bounded.at("noise");
    tensor["simulator"].as_object()["selection"] = "fixed";
    tensor["simulator"].as_object()["options"] =
        j::object{{"counts_policy", "multinomial_v1"}, {"max_simulators", 4}, {"max_bond_dimension", 4}, {"trajectory_max_memory_mb", 8}};
    const auto tensorLimited = Call(tensor);
    Check(tensorLimited.at("execution_metadata").at("realization_workers").to_number<size_t>() == 1,
          "Dynamic MPS realization workers omitted their clone-owned saved state");
    Check(tensorLimited.at("shots").to_number<size_t>() == 12 && Call(tensor).at("counts") == tensorLimited.at("counts"),
          "Memory-limited MPS shared realizations lost shots or reproducibility");

    // A noisy fidelity runs its realizations one after another on the request's
    // simulator, and reports that one worker as execute reports its own.
    {
        auto request = Request("noisy_fidelity", 2, "h q[0]; cx q[0],q[1];");
        request["execution"].as_object()["seed"] = 3;
        request["noise"] = bounded.at("noise");
        const auto metadata = Call(request).at("execution_metadata").as_object();
        Check(metadata.contains("realization_workers") && metadata.at("realization_workers").to_number<size_t>() == 1,
              "A noisy fidelity did not report the worker its realizations ran on");
    }
    // A noisy estimate runs its realizations on workers, within max_simulators,
    // and sums them in realization order: the values do not depend on how many ran.
    {
        auto estimate = Request("estimate", 2, "h q[0]; cx q[0],q[1];");
        estimate["execution"].as_object()["seed"] = 3;
        estimate["noise"] = bounded.at("noise");
        estimate["observables"] = j::array{"ZZ", "XX"};
        estimate["simulator"].as_object()["selection"] = "fixed";
        estimate["simulator"].as_object()["options"] = j::object{{"max_simulators", 1}};
        const auto serial = Call(estimate);
        estimate["simulator"].as_object()["options"] = j::object{{"max_simulators", 2}};
        const auto parallel = Call(estimate);
        Check(serial.at("execution_metadata").at("realization_workers").to_number<size_t>() == 1, "A noisy estimate ignored max_simulators=1");
        const auto workers = parallel.at("execution_metadata").at("realization_workers").to_number<size_t>();
        Check(workers >= 1 && workers <= 2, "A noisy estimate did not report the workers its realizations ran on");
        Check(serial.at("expectation_values") == parallel.at("expectation_values") &&
                  serial.at("realization_standard_errors") == parallel.at("realization_standard_errors"),
              "A noisy estimate depended on the number of its realization workers");
    }
    // Two realizations run one after the other whatever the workers: the first warms the
    // estimation cache alone, and one is left. The estimate reports the workers available to it.
    {
        auto estimate = Request("estimate", 2, "h q[0]; cx q[0],q[1];");
        estimate["execution"].as_object()["seed"] = 3;
        estimate["noise"] = bounded.at("noise");
        estimate["noise"].as_object()["realizations"] = 2;
        estimate["observables"] = j::array{"ZZ"};
        estimate["simulator"].as_object()["selection"] = "fixed";
        estimate["simulator"].as_object()["options"] = j::object{{"max_simulators", 4}};
        Check(Call(estimate).at("execution_metadata").at("realization_workers").to_number<size_t>() == 1,
              "A two-realization estimate reported more workers than its one remaining realization could use");
    }
#ifndef NO_QISKIT_AER
    // The trajectory memory budget applies to the CPU Aer statevector and matrix product state,
    // so a request may set it there; Aer's density matrix runs no trajectories and rejects it.
    for (const char *method : {"statevector", "matrix_product_state", "density_matrix"})
    {
        auto request = Request("execute", 3, "h q[0]; cx q[0],q[1]; cx q[1],q[2]; measure q->c;", method);
        request["execution"].as_object()["shots"] = 8;
        request["execution"].as_object()["seed"] = 3;
        request["simulator"].as_object()["backend"] = "aer";
        request["simulator"].as_object()["selection"] = "fixed";
        request["simulator"].as_object()["options"] = j::object{{"trajectory_max_memory_mb", 64}};
        // Call throws unless the request succeeds or fails as stated.
        const auto response = Call(request, std::string(method) != "density_matrix");
        if (std::string(method) == "density_matrix")
            Check(response.at("error").at("code").as_string() == "unsupported_capability",
                  "trajectory_max_memory_mb on Aer's density matrix failed for another reason");
    }
#endif

    // Shot rows whose realizations ran on realization workers report them too, within max_simulators.
    auto rows = Request("execute", 2, "h q[0]; t q[0]; cx q[0],q[1]; measure q->c;");
    rows["execution"].as_object()["shots"] = 12;
    rows["execution"].as_object()["seed"] = 3;
    rows["execution"].as_object()["return_samples"] = true;
    rows["noise"] = bounded.at("noise");
    rows["simulator"].as_object()["selection"] = "fixed";
    rows["simulator"].as_object()["options"] = j::object{{"max_simulators", 2}};
    const auto rowMetadata = Call(rows).at("execution_metadata").as_object();
    Check(rowMetadata.contains("realization_workers") && rowMetadata.at("realization_workers").to_number<size_t>() >= 1 &&
              rowMetadata.at("realization_workers").to_number<size_t>() <= 2,
          "Noisy shot rows did not report the workers their realizations ran on");
}

double Real(const j::value &value)
{
    return value.to_number<double>();
}

void Near(double actual, double expected)
{
    Check(std::abs(actual - expected) < 1e-9, "Numerical mismatch");
}

void TestBatchEstimateRequests(const j::object &capabilities)
{
    const auto &operations = capabilities.at("operations").as_array();
    Check(std::find(operations.begin(), operations.end(), "batch_estimate") != operations.end(), "Missing batch_estimate operation");
    Check(capabilities.at("batch_estimate").at("parameter_sets").as_bool(), "Missing batch_estimate parameter sets");
    const j::object flip{{"format", "instructions"}, {"num_qubits", 1}, {"source", j::array{j::object{{"name", "x"}, {"qubits", j::array{0}}}}}};
    j::object batch{{"schema_version", 2},
                    {"operation", "batch_estimate"},
                    {"circuits", j::array{flip, Request("estimate", 2, "h q[1];").at("circuit")}},
                    {"observables", j::array{j::array{"Z", "Z", "I"}, j::array{"IX", "IZ"}}},
                    {"execution", j::object{{"execution_mode", "cones"}, {"max_workers", 2}, {"memory_budget_mb", 16}, {"seed", 3}}}};
    Check(Call(batch, true, true).at("valid").as_bool(), "Could not validate a batch estimate");
    batch["simulator"] = j::object{{"options", j::object{{"enable_causal_cone_reduction", false}}}};
    const auto result = Call(batch);
    const auto &rows = result.at("expectation_values").as_array();
    Check(rows.size() == 2 && rows[0].as_array().size() == 3 && rows[1].as_array().size() == 2, "Wrong per-circuit observable shape");
    Near(Real(rows[0].at(0)), -1.);
    Near(Real(rows[0].at(1)), -1.);
    Near(Real(rows[0].at(2)), 1.);
    Near(Real(rows[1].at(0)), 1.);
    Near(Real(rows[1].at(1)), 0.);
    Check(result.at("backend") == "cpu_batched" && Real(result.at("batched_jobs")) < Real(result.at("batched_terms")), "Batch estimate did not reuse cones");
    Check(result.at("seed") == 3, "Missing batch estimate seed");

    auto tuned = batch;
    tuned["simulator"] = j::object{{"backend", "qcsim"},
                                   {"method", "matrix_product_state"},
                                   {"options", j::object{{"tensor_track_peak_bond", false}, {"mps_environment_cache_bytes", 0}}}};
    const auto tensor = Call(tuned);
    Check(tensor.at("backend") == "cpu_batched" && tensor.at("expectation_values") == result.at("expectation_values"),
          "Tensor tuning changed the dense cone results");

    auto sweep = batch;
    sweep.erase("circuits");
    sweep["circuit"] = j::object{{"num_qubits", 1}, {"source", "OPENQASM 3.0; input float theta; qubit q; ry(theta) q;"}};
    sweep["parameter_sets"] = j::array{j::object{{"theta", 0.}}, j::object{{"theta", std::acos(-1.)}}};
    sweep["observables"] = j::array{"Z"};
    sweep["execution"].as_object()["execution_mode"] = "whole";
    const auto whole = Call(sweep);
    Near(Real(whole.at("expectation_values").at(0).at(0)), 1.);
    Near(Real(whole.at("expectation_values").at(1).at(0)), -1.);
    Check(whole.at("backend") == "per_circuit" && Real(whole.at("fallback_circuits")) == 2., "Whole-circuit batch execution mode was ignored");

    auto empty = sweep;
    empty["parameter_sets"] = j::array{};
    Check(Call(empty).at("expectation_values").as_array().empty(), "Empty parameter sweep returned rows");
    empty["observables"] = j::array{"ZZ"};
    Call(empty, false, true);
    empty.erase("parameter_sets");
    empty.erase("circuit");
    empty["circuits"] = j::array{};
    Check(Call(empty).at("expectation_values").as_array().empty(), "Empty circuit batch returned rows");
    empty["observables"] = j::array{"?"};
    Call(empty, false, true);

    for (const auto &invalid : std::vector<j::object>{{{"observables", j::array{j::array{"Z"}}}},
                                                      {{"observables", j::array{j::array{"XX"}, j::array{"IX"}}}},
                                                      {{"circuit", flip}},
                                                      {{"noise", j::object{}}},
                                                      {{"max_output_elements", 4}},
                                                      {{"execution", j::object{{"execution_mode", "typo"}}}},
                                                      {{"execution", j::object{{"max_workers", 1025}}}},
                                                      {{"execution", j::object{{"memory_budget_mb", 0}}}},
                                                      {{"execution", j::object{{"shots", 5}}}}})
    {
        auto bad = batch;
        const auto &field = *invalid.begin();
        bad[field.key()] = field.value();
        Check(Call(bad, false, true).at("error").at("code") == "invalid_input", "Batch validation accepted invalid input");
    }
    sweep["parameter_sets"].as_array()[1] = j::object{{"typo", 1.}};
    for (const bool validate : {true, false})
    {
        const auto error = Call(sweep, false, validate).at("error").as_object();
        Check(error.at("code") == "invalid_input" && error.at("message").as_string().find("batch index 1") != j::string::npos, "Missing failing sweep index");
    }

    std::string body;
    for (size_t i = 0; i < 1000; ++i)
        body += "h q[0];";
    batch["circuits"] = j::array{flip, Request("estimate", 1, body + "bad_first q[0];").at("circuit"), j::object{}};
    batch["observables"] = j::array{"Z"};
    for (const bool validate : {true, false})
    {
        const auto error = Call(batch, false, validate).at("error").as_object();
        Check(error.at("message").as_string().find("batch index 1:") != j::string::npos, "Parallel parsing must report the first invalid row");
    }
    batch["circuits"] = j::array{Request("estimate", 1, "bad_first q[0];").at("circuit"), flip};
    batch["observables"] = j::array{j::array{"Z"}, false};
    for (const bool validate : {true, false})
    {
        const auto error = Call(batch, false, validate).at("error").as_object();
        Check(error.at("message").as_string().find("batch index 0:") != j::string::npos, "An earlier QASM error must precede a later observable shape error");
        auto validFirst = batch;
        validFirst["circuits"].as_array()[0] = flip;
        const auto laterError = Call(validFirst, false, validate).at("error").as_object();
        Check(laterError.at("message").as_string().find("batch index 1:") != j::string::npos, "Malformed observable row must include its index");
    }
    batch["observables"].as_array()[1] = j::array{"Z"};
    batch["max_output_elements"] = 1;
    const auto limitError = Call(batch, false, true).at("error").as_object();
    Check(limitError.at("message").as_string().find("max_output_elements") != j::string::npos, "Check the output limit before parsing invalid circuits");
}

j::object StabilizerEstimate(const std::string &selection, const std::string &body, const std::string &observable)
{
    const bool fixed = selection == "fixed";
    auto request = Request("estimate", observable.size(), body, fixed ? "stabilizer" : "statevector");
    request["observables"] = j::array{observable};
    auto &simulator = request["simulator"].as_object();
    simulator["selection"] = fixed ? "fixed" : "automatic";
    if (!fixed)
        simulator["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}};
    if (selection == "mixed")
        simulator["candidates"].as_array().emplace_back(j::object{{"backend", "qcsim"}, {"method", "statevector"}});
    return request;
}

void TestCliffordParityEstimation()
{
    for (const std::string selection : {"fixed", "candidate", "mixed"})
        for (const auto &[body, observable] : {std::pair{"x q[0]; cx q[0],q[1];", "ZI"}, std::pair{"x q[0];", "ZZ"}})
        {
            auto request = StabilizerEstimate(selection, body, observable);
            auto &simulator = request["simulator"].as_object();
            for (bool reduce : {false, true})
            {
                simulator["options"] = j::object{{"auto_reduce", reduce}, {"enable_causal_cone_reduction", false}};
                const auto result = Call(request);
                Near(Real(result.at("expectation_values").at(0)), -1.);
                Check(result.at("auto_reduced").as_bool() == reduce && result.at("qubits_after").to_number<int>() == (reduce ? 1 : 2),
                      "Stabilizer parity estimate used the wrong register");
                const auto &metadata = result.at("execution_metadata").as_object();
                const auto &method = metadata.at("method");
                Check(metadata.at("backend") == "qcsim" && (method == "stabilizer" || (selection == "mixed" && method == "statevector")),
                      "Clifford parity estimate used a simulator outside the requested selection");
            }
        }

    // Even Rx(pi) is a parameterized source gate, unlike a named X.
    for (const auto &[angle, value] : {std::pair{"pi", std::acos(-1.)}, std::pair{"3.141592653590293", 3.141592653590293}})
    {
        auto rotation = StabilizerEstimate("mixed", std::string("rx(") + angle + ") q[0];", "YZ");
        auto &simulator = rotation["simulator"].as_object();
        for (bool reduce : {false, true})
        {
            simulator["options"] = j::object{{"auto_reduce", reduce}, {"enable_causal_cone_reduction", false}};
            const auto result = Call(rotation);
            Check(result.at("execution_metadata").at("method") == "statevector", "Mixed candidates selected a stabilizer for a parameterized rotation");
            Check(result.at("auto_reduced").as_bool() == reduce, "Mixed candidates skipped parity reduction for a statevector rotation");
            Check(std::abs(Real(result.at("expectation_values").at(0)) + std::sin(value)) < 1e-14, "Parity reduction rounded a near-Clifford rotation");
        }
    }
}

void TestNonCliffordParityEstimation()
{
    for (const auto &selection : {"fixed", "candidate"})
    {
        for (const auto &[body, observable] : {std::pair{"h q; t q[0]; t q[0];", "YI"}, std::pair{"h q; s q[0]; t q[1];", "YII"}})
        {
            const auto result = Call(StabilizerEstimate(selection, body, observable));
            Check(result.at("execution_metadata").at("method") == "stabilizer", "A simplified Clifford did not run on the available stabilizer");
            Near(Real(result.at("expectation_values").at(0)), 1.);
        }

        auto unmerged = StabilizerEstimate(selection, "h q; t q[0]; t q[0];", "YI");
        unmerged["simulator"].as_object()["options"] = j::object{{"optimize_circuit", false}};
        Call(unmerged, false);

        auto zero = StabilizerEstimate(selection, "h q; t q[0];", "XZ");
        for (const bool causalCones : {false, true})
        {
            zero["simulator"].as_object()["options"] = j::object{{"enable_causal_cone_reduction", causalCones}};
            const auto result = Call(zero);
            Check(result.at("auto_reduced").as_bool() && result.at("qubits_after").to_number<int>() == 0,
                  "Parity reduction did not resolve an out-of-span observable");
            Near(Real(result.at("expectation_values").at(0)), 0.);
        }
    }

    for (const auto &[gate, diagnostic] : {std::pair{"t", "ApplyT"}, std::pair{"p(pi/4)", "ApplyP"}})
    {
        const std::string body = std::string("h q; ") + gate + " q[0];";
        const auto fixed = Call(StabilizerEstimate("fixed", body, "YI"), false);
        Check(fixed.at("error").at("message").as_string().find(diagnostic) != j::string::npos, "Fixed stabilizer error did not identify the original gate");
        Call(StabilizerEstimate("candidate", body, "YI"), false);
        const auto mixed = Call(StabilizerEstimate("mixed", body, "YI"));
        Check(mixed.at("execution_metadata").at("method") == "statevector", "Mixed candidates did not select a statevector for a non-Clifford estimate");
        Near(Real(mixed.at("expectation_values").at(0)), std::sqrt(0.5));
    }
}

void TestLightconeEstimation()
{
    auto request = Request("estimate", 80, "x q[0]; h q[79];");
    request["observables"] = j::array{std::string("Z") + std::string(79, 'I')};
    auto r = Call(request);
    Near(Real(r.at("expectation_values").as_array()[0]), -1);
    Check(r.at("qubits_after").to_number<size_t>() == 1 && r.at("clusters_count").to_number<size_t>() == 1, "Native estimate did not reduce before allocation");
    request = Request("estimate", 3, "h q[0]; h q[1]; cx q[0],q[1]; rz(0.7) q[1]; cx q[0],q[1]; rx(0.2) q[0]; rx(-0.3) q[1]; ry(0.2) q[2];");
    request["observables"] = j::array{"ZZI"};
    r = Call(request);
    Check(r.at("auto_reduced").as_bool() && r.at("qubits_after").to_number<size_t>() == 1, "Native local parity retry failed");
    Near(Real(r.at("expectation_values").as_array()[0]), std::sin(0.7) * std::sin(-0.1));
    request["simulator"].as_object()["options"] = j::object{{"auto_reduce", false}, {"enable_causal_cone_reduction", false}};
    r = Call(request);
    Check(!r.at("auto_reduced").as_bool() && r.at("qubits_after").to_number<size_t>() == 3, "Native reduction options ignored");
    Near(Real(r.at("expectation_values").as_array()[0]), std::sin(0.7) * std::sin(-0.1));
    request = Request("execute", 80, "x q[0]; x q[79]; measure q[0]->c[2]; measure q[79]->c[0];", "statevector", 3);
    request["simulator"].as_object()["options"] = j::object{{"enable_sampling_reduction", true}};
    r = Call(request);
    Check(r.at("counts") == j::object{{"101", 80}} && r.at("sampling_components").to_number<size_t>() == 2 &&
              r.at("largest_component_qubits").to_number<size_t>() == 1,
          "Native disjoint sampling failed");
    request = Request("estimate", 1, "rx(0.2) q[0]; rx(0.2) q[0]; rx(0.2) q[0];", "density_matrix");
    request["observables"] = j::array{"Z", "I"};
    request["noise"] = j::object{{"channels", j::array{j::object{{"kind", "depolarizing"}, {"targets", j::array{0}}, {"probability", 0.75}}}}, {"seed", 8}};
    request["simulator"].as_object()["options"] = j::object{{"observable_error_tolerance", 0.001}};
    r = Call(request);
    Check(r.at("bounded_observables").to_number<size_t>() == 2 && r.at("clusters_count").to_number<size_t>() == 0,
          "Native bounded noisy evaluation was bypassed");
    Near(Real(r.at("expectation_values").as_array()[0]), 0);
    Near(Real(r.at("expectation_values").as_array()[1]), 1);
    auto *catalog_text = MaestroGetCapabilitiesJson();
    auto catalog = j::parse(catalog_text);
    FreeResult(catalog_text);
    bool found_tolerance = false, found_resets = false;
    for (const auto &option : catalog.at("options").as_array())
    {
        if (option.at("name") == "observable_error_tolerance")
        {
            found_tolerance = true;
            Check(option.at("type") == "positive_probability" && option.at("exclusiveMinimum").to_number<int>() == 0 &&
                      option.at("maximum").to_number<int>() == 1,
                  "Tolerance discovery disagrees with validation");
        }
        if (option.at("name") == "allow_reset_marginalization")
            found_resets = option.at("type") == "boolean";
    }
    Check(found_tolerance && found_resets, "Missing reduction option metadata");
    request["simulator"].as_object()["options"] = j::object{{"observable_error_tolerance", 1}};
    Call(request, true, true);
    for (const auto &options : {j::object{{"observable_error_tolerance", 0}}, j::object{{"observable_error_tolerance", 1.1}},
                                j::object{{"min_cluster_qubits", 5}, {"max_cluster_qubits", 4}}})
    {
        request["simulator"].as_object()["options"] = options;
        Check(Call(request, false, true).at("error").at("code") == "invalid_input", "Native validation accepted invalid reduction options");
    }
    request = Request("estimate", 2, "h q[0]; cx q[0],q[1]; reset q[1];");
    request["observables"] = j::array{"ZI"};
    r = Call(request);
    Check(r.at("qubits_after").to_number<size_t>() == 2, "Default reset trajectory policy changed");
    request["simulator"].as_object()["options"] = j::object{{"allow_reset_marginalization", true}};
    r = Call(request);
    Near(Real(r.at("expectation_values").as_array()[0]), 0);
    Check(r.at("qubits_after").to_number<size_t>() == 1, "Native reset marginalization option ignored");
}

void TestLegacySeeds()
{
    GetMaestroObjectWithMute();
    auto *capabilities = MaestroGetCapabilitiesJson();
    Check(capabilities != nullptr, "Cannot discover legacy backend ID");
    const auto catalog = j::parse(capabilities);
    FreeResult(capabilities);
    int backend = -1;
    for (const auto &entry : catalog.at("backends").as_array())
        if (entry.at("name") == "qcsim")
            backend = entry.at("legacy_id").to_number<int>();
    Check(backend >= 0, "Missing QCSim backend");
    const char *circuit = "OPENQASM 2.0; qreg q[2]; creg c[2]; "
                          "h q[0]; h q[1]; measure q->c;";
    for (int method : {0, 1})
    {
        struct Simulator
        {
            unsigned long handle = CreateSimpleSimulator(2);

            ~Simulator()
            {
                DestroySimpleSimulator(handle);
            }
        } simulator;

        Check(simulator.handle != 0, "Cannot create legacy simulator");
        Check(RemoveAllOptimizationSimulatorsAndAdd(simulator.handle, backend, method) == 1, "Cannot configure legacy simulator");
        auto run = [&](const j::value &seed) {
            const auto options = j::serialize(j::object{{"shots", 512}, {"seed", seed}});
            auto *raw = SimpleExecute(simulator.handle, circuit, options.c_str());
            Check(raw != nullptr, "Legacy seeded execution failed");
            const auto result = j::parse(raw);
            FreeResult(raw);
            return result.at("counts");
        };
        for (uint64_t seed : {uint64_t{0}, uint64_t{123}, UINT64_MAX})
        {
            const auto counts = run(seed);
            Check(counts == run(seed), "Legacy execution ignored config.seed");
            Check(counts != run(seed ^ 1), "Different legacy seeds reused one stream");
            Check(counts == run(seed), "Legacy reseeding failed on an existing handle");
        }
        for (const auto &seed : j::array{-1, 1.5, "123", true, nullptr})
        {
            const auto options = j::serialize(j::object{{"shots", 10}, {"seed", seed}});
            auto *result = SimpleExecute(simulator.handle, circuit, options.c_str());
            const bool rejected = result == nullptr;
            if (result)
                FreeResult(result);
            Check(rejected, "Malformed legacy seed was accepted");
            result = SimpleEstimate(simulator.handle, circuit, "ZI", options.c_str());
            const bool estimateRejected = result == nullptr;
            if (result)
                FreeResult(result);
            Check(estimateRejected, "Legacy estimator accepted a malformed seed");
        }
        const auto seeded = run(123);

        // Omitting the seed on a reused handle restores unseeded execution.
        auto unseeded = [&] {
            auto *raw = SimpleExecute(simulator.handle, circuit, "{\"shots\":512}");
            Check(raw != nullptr, "Legacy unseeded execution failed");
            const auto result = j::parse(raw);
            FreeResult(raw);
            return result.at("counts");
        };
        const auto first = unseeded();
        const auto second = unseeded();
        const auto third = unseeded();
        Check(first != second || second != third, "Omitted legacy seed kept the previous seed");
        Check(run(123) == seeded, "Legacy seed stopped reproducing after unseeded execution");
    }
}

void TestTrajectoryOptions()
{
    GetMaestroObjectWithMute();
    char *catalogRaw = MaestroGetCapabilitiesJson();
    const auto catalog = j::parse(catalogRaw);
    FreeResult(catalogRaw);
    int backend = -1;
    for (const auto &entry : catalog.at("backends").as_array())
        if (entry.at("name") == "qcsim")
            backend = entry.at("legacy_id").to_number<int>();
    for (const auto &entry : catalog.at("options").as_array())
        if (entry.at("name") == "trajectory_policy")
            Check(entry.at("default") == "shot_v1", "Discovery advertised the wrong trajectory default");
    const char *body = "ry(0.71) q[0]; measure q[0]->c[0]; if(c==1) x q[1]; "
                       "h q[0]; measure q[0]->c[1]; measure q[1]->c[2];";
    const std::string circuit = std::string("OPENQASM 2.0; qreg q[2]; creg c[3]; ") + body;
    const auto handle = CreateSimpleSimulator(2);
    Check(RemoveAllOptimizationSimulatorsAndAdd(handle, backend, 0) == 1, "Cannot configure trajectory test");
    j::value reference;
    for (int workers : {1, 4, 1})
    {
        const auto config = j::serialize(j::object{{"shots", 257}, {"seed", 123}, {"max_simulators", workers}, {"trajectory_policy", "shot_v1"}});
        auto *raw = SimpleExecute(handle, circuit.c_str(), config.c_str());
        Check(raw != nullptr, "Legacy per-shot execution failed");
        const auto result = j::parse(raw);
        FreeResult(raw);
        Check(result.at("trajectory_policy") == "shot_v1", "Legacy API ignored trajectory policy");
        if (reference.is_null())
            reference = result.at("counts");
        Check(reference == result.at("counts"), "Legacy per-shot results changed with worker count");
    }
    auto *oldPolicy = SimpleExecute(handle, circuit.c_str(), "{\"shots\":257,\"seed\":123,\"trajectory_policy\":\"block_v1\"}");
    Check(oldPolicy != nullptr, "Legacy block replay failed");
    const auto oldResult = j::parse(oldPolicy);
    FreeResult(oldPolicy);
    Check(oldResult.at("trajectory_policy") == "block_v1" && oldResult.at("counts") != reference, "Explicit block replay was ignored");
    auto *defaults = SimpleExecute(handle, circuit.c_str(), "{\"shots\":257,\"seed\":123}");
    Check(defaults != nullptr, "Legacy default trajectory failed");
    const auto result = j::parse(defaults);
    FreeResult(defaults);
    Check(result.at("trajectory_policy") == "shot_v1" && result.at("counts") == reference, "Missing policy did not restore shot_v1");
    for (const char *invalid :
         {"{\"trajectory_policy\":\"typo\"}", "{\"trajectory_policy\":true}", "{\"max_simulators\":0}", "{\"trajectory_max_memory_mb\":0}",
          "{\"trajectory_max_memory_mb\":-1}", "{\"trajectory_max_memory_mb\":\"16\"}", "{\"trajectory_max_memory_mb\":18446744073709551615}"})
    {
        auto *raw = SimpleExecute(handle, circuit.c_str(), invalid);
        const bool rejected = !raw;
        if (raw)
            FreeResult(raw);
        Check(rejected, "Legacy trajectory option validation failed");
    }
    DestroySimpleSimulator(handle);
    auto request = Request("execute", 2, body, "statevector", 3);
    request["execution"].as_object()["shots"] = 257;
    request["simulator"].as_object()["options"] = j::object{{"trajectory_policy", "shot_v1"}, {"max_simulators", 1}};
    const auto first = Call(request).at("counts");
    request["simulator"].as_object()["options"].as_object()["max_simulators"] = 4;
    Check(first == Call(request).at("counts"), "Native per-shot results changed with worker count");
    request["simulator"].as_object()["options"].as_object().erase("trajectory_policy");
    Check(first == Call(request).at("counts"), "Native default did not select per-shot streams");
    request["simulator"].as_object()["options"].as_object()["trajectory_policy"] = "typo";
    Call(request, false, true);
    request = Request("execute", 16, body, "statevector", 3);
    request["execution"].as_object()["shots"] = 257;
    auto &options = request["simulator"].as_object()["options"] =
        j::object{{"trajectory_policy", "shot_v1"}, {"max_simulators", 8}, {"trajectory_max_memory_mb", 1}};
    const auto limited = Call(request).at("counts");
    options.as_object()["trajectory_max_memory_mb"] = 64;
    Check(limited == Call(request).at("counts"), "Memory-limited scheduling changed per-shot results");
    for (const auto &invalid : j::array{0, -1, 1.5, true, "16", UINT64_MAX})
    {
        options.as_object()["trajectory_max_memory_mb"] = invalid;
        Call(request, false, true);
    }
}

void TestNativeRandomSeeds()
{
    auto request = Request("execute", 4, "h q[0]; h q[1]; h q[2]; h q[3]; measure q->c;");
    request["execution"] = j::object{{"shots", 4096}};
    for (bool noisy : {false, true})
    {
        if (noisy)
            request["noise"] =
                j::object{{"realizations", 16}, {"channels", j::array{j::object{{"kind", "readout"}, {"targets", j::array{0}}, {"probability", 0.3}}}}};
        const auto first = Call(request);
        const auto second = Call(request);
        Check(first.at("seed") != second.at("seed"), "Omitted native seeds reused a fixed seed");
        Check(first.at("counts") != second.at("counts"), "Independent unseeded requests reused their measurement stream");
        if (noisy)
            Check(first.at("noise").at("seed").to_number<uint32_t>() == static_cast<uint32_t>(first.at("seed").to_number<uint64_t>()),
                  "Default noise seed did not follow the generated execution seed");
        request["execution"].as_object()["seed"] = first.at("seed");
        request["simulator"].as_object()["options"] = j::object{{"counts_policy", first.at("execution_metadata").at("configured_options").at("counts_policy")}};
        Check(Call(request).at("counts") == first.at("counts"), "Returned seed and resolved policy cannot reproduce native sampling/readout");
        // This fixed statevector request resolves to the same adaptive policy
        // with a returned seed as it did with the generated one.
        request["simulator"].as_object().erase("options");
        Check(Call(request).at("counts") == first.at("counts"), "The generated seed did not replay native automatic terminal counts");
        for (uint64_t seed : {uint64_t{0}, UINT64_MAX})
        {
            request["execution"].as_object()["seed"] = seed;
            const auto seeded = Call(request);
            Check(seeded.at("seed").to_number<uint64_t>() == seed, "Explicit native seed was replaced");
            Check(seeded.at("counts") == Call(request).at("counts"), "Explicit native seed no longer reproduces results");
        }
        request["execution"].as_object().erase("seed");
    }
    const auto batch = Call(j::object{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{request, request}}});
    const auto &children = batch.at("results").as_array();
    Check(children[0].at("seed") != children[1].at("seed"), "Batch members must resolve omitted seeds independently");

#ifdef __linux__
    // Unseeded MPI validation is usable without loading/initializing MPI.
    request.erase("noise");
    request["simulator"].as_object()["backend"] = "distributed_mpi_gpu";
    Check(Call(request, true, true).at("valid").as_bool(), "Unseeded MPI validation attempted execution");
#endif
}

void TestFusionMetadata()
{
    for (bool enabled : {false, true})
    {
        for (const char *method : {"statevector", "matrix_product_state", "stabilizer"})
        {
            auto request = Request("execute", 2, "h q[0]; measure q[0]->c[0]; if(c==1) x q[1]; measure q[1]->c[1];", method);
            request["simulator"].as_object()["options"] = j::object{{"gate_fusion", enabled}, {"max_simulators", 2}, {"optimize_circuit", false}};
            auto metadata = Call(request).at("execution_metadata").as_object();
            const unsigned width = std::string(method) == "statevector" ? 3 : std::string(method) == "stabilizer" ? 0 : 2;
            Check(metadata.at("configured_options").at("gate_fusion").as_bool() == enabled, "Requested fusion missing from native metadata");
            Check(metadata.at("gate_fusion").at("requested").as_bool() == enabled &&
                      metadata.at("gate_fusion").at("enabled").as_bool() == (enabled && width != 0) &&
                      metadata.at("gate_fusion").at("max_qubits").to_number<unsigned>() == width,
                  "Effective fusion metadata mismatch");
        }
    }
    for (bool enabled : {false, true})
    {
        for (const char *method : {"density_matrix", "matrix_product_operator"})
        {
            auto request = Request("estimate", 1, "x q[0]; rz(0.17) q[0];", method);
            request["simulator"].as_object()["selection"] = "automatic";
            request["simulator"].as_object()["options"] = j::object{{"gate_fusion", enabled}};
            request["observables"] = j::array{"Z"};
            const auto result = Call(request);
            Near(Real(result.at("expectation_values").as_array()[0]), -1);
            Check(result.at("execution_metadata").at("gate_fusion").at("enabled").as_bool() == enabled, "Estimator fusion metadata");
        }
    }

    // Without the option, small CPU statevectors and density matrices default
    // to unfused; the request reports that nothing was requested. An explicit
    // request in between must not leak into the next default one.
    struct Default
    {
        const char *method;
        size_t qubits;
        bool enabled;
    };

    for (const auto &c : {Default{"statevector", 2, false}, Default{"statevector", 11, true}, Default{"density_matrix", 4, false},
                          Default{"density_matrix", 5, true}, Default{"matrix_product_state", 2, true}})
    {
        // Every qubit is used: only the qubits a circuit touches are simulated.
        auto request = Request("execute", c.qubits, "h q; cx q[0],q[1]; measure q->c;", c.method);
        const auto unset = Call(request).at("execution_metadata").as_object();
        Check(unset.at("gate_fusion").at("requested").is_null() && !unset.at("configured_options").as_object().contains("gate_fusion") &&
                  unset.at("gate_fusion").at("enabled").as_bool() == c.enabled,
              "Default fusion does not follow the register-size threshold");
        request["simulator"].as_object()["options"] = j::object{{"gate_fusion", !c.enabled}};
        Check(Call(request).at("execution_metadata").at("gate_fusion").at("enabled").as_bool() == !c.enabled,
              "Explicit fusion setting did not override the default");
        request["simulator"].as_object().erase("options");
        Check(Call(request).at("execution_metadata").at("gate_fusion").at("enabled").as_bool() == c.enabled,
              "Explicit fusion setting leaked into a default request");
    }
    auto request = Request("execute", 1, "x q[0]; measure q->c;");
    request["simulator"].as_object()["selection"] = "automatic";
    request["simulator"].as_object()["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}};
    const auto metadata = Call(request).at("execution_metadata").as_object();
    Check(metadata.at("method") == "stabilizer" && !metadata.at("gate_fusion").at("enabled").as_bool() &&
              metadata.at("gate_fusion").at("max_qubits").to_number<unsigned>() == 0,
          "Fusion metadata describes recreated simulator instead of executed "
          "backend");
}

// Without a cost model the first listed candidate whose register holds the
// circuit as execution maps it runs: one active qubit of a 40-qubit
// declaration fits a density matrix. The requested method never sizes the
// register automatic selection prepares, so a requested MPO with a lone
// density-matrix candidate runs too.
void TestCandidateWidthRequests()
{
    auto request = Request("execute", 40, "x q[0]; measure q[0] -> c[0];");
    auto &simulator = request["simulator"].as_object();
    simulator["selection"] = "automatic";
    simulator["candidates"] =
        j::array{j::object{{"backend", "qcsim"}, {"method", "density_matrix"}}, j::object{{"backend", "qcsim"}, {"method", "matrix_product_operator"}}};
    Check(Call(request).at("execution_metadata").at("method") == "density_matrix", "A candidate was tested at the declared width, not the mapped one");
    simulator["method"] = "matrix_product_operator";
    simulator["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "density_matrix"}}};
    const auto lone = Call(request);
    Check(lone.at("execution_metadata").at("method") == "density_matrix" && lone.at("counts").as_object().size() == 1,
          "The requested MPO method sized a density-matrix candidate at the declared width");
}

void TestStabilizerNonClifford()
{
    // A fixed stabilizer met the T gate on a shot worker, which terminated the
    // process. Validation rejects it instead, before any shot runs.
    const auto rejected = [](j::object request, const char *message) {
        Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", message);
        Check(Call(request, false).at("error").at("code") == "unsupported_capability", message);
    };
    for (size_t shots : {1, 10, 1000})
        for (bool seeded : {false, true})
        {
            auto request = Request("execute", 1, "h q[0]; t q[0]; measure q -> c;", "stabilizer");
            request["execution"].as_object()["shots"] = shots;
            if (!seeded)
                request["execution"].as_object().erase("seed");
            rejected(request, "A fixed stabilizer accepted a T gate");
            request["execution"].as_object()["return_samples"] = true;
            rejected(request, "A fixed stabilizer sampled rows of a T gate");
        }
    rejected(Request("execute", 2, "h q[0]; cx q[0],q[1]; t q[1]; measure q -> c;", "stabilizer"), "A fixed stabilizer accepted an entangled T gate");
    rejected(Request("probabilities", 1, "h q[0]; t q[0];", "stabilizer"), "A stabilizer query accepted a T gate");
    // The network optimizes the circuit first: T;T becomes the Clifford S.
    auto merged = Request("execute", 1, "h q[0]; t q[0]; t q[0]; measure q -> c;", "stabilizer");
    auto &mergedOptions = merged["simulator"].as_object()["options"].emplace_object();
    mergedOptions["measurement_order"] = "written";
    mergedOptions["enable_sampling_reduction"] = true;
    Check(Call(merged, true, true).at("valid").as_bool() && Call(merged).at("shots").to_number<size_t>() == 80,
          "A fixed stabilizer rejected T;T, which runs as S");
    mergedOptions["optimize_circuit"] = false;
    rejected(merged, "An unoptimized fixed stabilizer accepted T;T");
    // The four ideal gates H,S,S,H would simplify to H,Z,H. With a bit flip
    // after every gate, the four-gate circuit measures one and H,Z,H measures zero.
    auto phasePair = Request("execute", 1, "h q[0]; p(pi/2) q[0]; p(pi/2) q[0]; h q[0]; measure q -> c;", "stabilizer");
    phasePair["simulator"].as_object()["options"] = j::object{{"measurement_order", "written"}, {"enable_sampling_reduction", true}};
    phasePair["noise"] = j::object{{"evaluation", "trajectories"},
                                   {"realizations", 1},
                                   {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 1}}}}};
    Check(Call(phasePair, true, true).at("valid").as_bool() && Call(phasePair).at("counts").at("1").to_number<size_t>() == 80,
          "Stabilizer validation or simplification lost the bit flip between two Clifford phases");
    // Each phase is within the stabilizer tolerance, but their sum is outside
    // it. The optimizer must preserve the executable pair with any noise model.
    auto nearPair = phasePair;
    const j::object phase{{"name", "p"}, {"qubits", j::array{0}}, {"params", j::array{1.5707963268648966}}};
    const j::object h{{"name", "h"}, {"qubits", j::array{0}}};
    nearPair["circuit"] = j::object{{"format", "instructions"},
                                    {"num_qubits", 2},
                                    {"num_clbits", 1},
                                    {"source", j::array{h, phase, j::object{{"name", "h"}, {"qubits", j::array{1}}}, phase, h,
                                                        j::object{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{0}}}}}};
    const auto checkNearPair = [&](const char *outcome) {
        Check(Call(nearPair, true, true).at("valid").as_bool() && Call(nearPair).at("counts").at(outcome).to_number<size_t>() == 80,
              "Optimizing individually Clifford phase gates changed the measured outcome");
    };
    nearPair.erase("noise");
    checkNearPair("1");
    nearPair["noise"] = phasePair.at("noise");
    checkNearPair("1");
    auto &error = nearPair.at("noise").as_object().at("channels").as_array().front().as_object();
    error["targets"] = j::array{1};
    checkNearPair("1");
    error["targets"] = j::array{0};
    nearPair.at("circuit").as_object().at("source").as_array()[1].as_object()["noiseless"] = true;
    checkNearPair("0");
    // A gate outside the measured cone never reaches a disjoint sampler.
    auto disjoint = Request("execute", 2, "t q[1]; h q[0]; measure q[0] -> c[0];", "stabilizer", 1);
    disjoint["simulator"].as_object()["options"] = j::object{{"enable_sampling_reduction", true}};
    std::vector<const char *> backends{"qcsim"};
#ifndef NO_QISKIT_AER
    backends.push_back("aer");
#endif
    for (const auto *backend : backends)
        for (bool rows : {false, true})
        {
            auto request = disjoint;
            request["simulator"].as_object()["backend"] = backend;
            request["execution"].as_object()["return_samples"] = rows;
            Check(Call(request, true, true).at("valid").as_bool() && Call(request).at("shots").to_number<size_t>() == 80,
                  "Disjoint sampling rejected a T gate outside the measured cone");
            auto &options = request["simulator"].as_object().at("options").as_object();
            options["measurement_order"] = "written";
            rejected(request, "Written-order stabilizer execution accepted a T gate outside the measured cone");
            options.erase("enable_sampling_reduction");
            rejected(request, "The fixed stabilizer dropped an unmeasured T gate with sampling reduction omitted");
        }
    auto candidates = disjoint;
    auto &selection = candidates["simulator"].as_object();
    selection["selection"] = "automatic";
    selection["method"] = "statevector";
    j::array stabilizers;
    for (const auto *backend : backends)
        stabilizers.emplace_back(j::object{{"backend", backend}, {"method", "stabilizer"}});
    selection["candidates"] = stabilizers;
    Check(Call(candidates, true, true).at("valid").as_bool() && Call(candidates).at("shots").to_number<size_t>() == 80,
          "A stabilizer candidate could not run a reduced Clifford cone");
    selection.at("options").as_object()["measurement_order"] = "written";
    rejected(candidates, "A stabilizer-only candidate list accepted an unmeasured T gate in written order");
    selection["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "statevector"}}, stabilizers.front()};
    Check(Call(candidates, true, true).at("valid").as_bool() && Call(candidates).at("execution_metadata").at("method") == "statevector",
          "A mixed candidate list could not run a non-Clifford circuit on its statevector candidate");
    // Inside the cone the simulator rejects the gate on shot workers: an error
    // result, not a terminated process.
    disjoint["circuit"].as_object()["source"] = "OPENQASM 2.0;\nqreg q[2]; creg c[1];\nh q[0]; t q[0]; measure q[0] -> c[0];";
    disjoint["execution"].as_object()["shots"] = 1000;
    Check(Call(disjoint, false).at("error").at("code") == "native_failure", "A stabilizer shot worker's error was not reported");
    // The same for an estimate: only the observable's cone runs.
    auto estimate = Request("estimate", 2, "t q[1]; h q[0];", "stabilizer");
    estimate["observables"] = j::array{"XI"};
    Near(Real(Call(estimate).at("expectation_values").as_array()[0]), 1);
    estimate["circuit"].as_object()["source"] = "OPENQASM 2.0;\nqreg q[2]; creg c[2];\nh q[0]; t q[0];";
    Check(Call(estimate, false).at("error").at("code") == "native_failure", "A stabilizer estimate accepted a T gate in the cone");
}

void TestGlobalPhaseQueries()
{
    auto request = Request("statevector", 1, "");
    auto &first = request.at("circuit").as_object();
    first["source"] = "OPENQASM 3.0; qubit q; gphase(pi/2); x q;";
    const auto checkPhase = [](const j::value &value, double imaginary) {
        Near(Real(value.at(0)), 0.);
        Near(Real(value.at(1)), imaginary);
    };
    checkPhase(Call(request).at("amplitudes").at(1), 1.);
    request["operation"] = "amplitudes";
    request["basis_states"] = j::array{1};
    checkPhase(Call(request).at("amplitudes").at(0), 1.);
    request.erase("basis_states");
    request["operation"] = "inner_product";
    auto second = request.at("circuit").as_object();
    second["source"] = "OPENQASM 3.0; qubit q; gphase(pi); x q;";
    request["other_circuit"] = second;
    checkPhase(Call(request).at("inner_product"), 1.);
    std::swap(request.at("circuit"), request.at("other_circuit"));
    checkPhase(Call(request).at("inner_product"), -1.);
}

static void TestGpuTuningBounds(const j::object &caps)
{
    const auto &backends = caps.at("backends").as_array();
    const bool hasGpu = std::any_of(backends.begin(), backends.end(), [](const auto &backend) { return backend.at("name") == "gpu"; });
    const auto &options = caps.at("options").as_array();
    const auto check = [&](const char *name, const char *method, int64_t maximum) {
        const auto option = std::find_if(options.begin(), options.end(), [&](const auto &entry) { return entry.at("name") == name; });
        Check(option != options.end(), "Missing GPU tuning option");
        Check(option->at("minimum") == -1 && option->at("maximum") == maximum, "Incorrect GPU tuning bounds");

        // The catalog lists all options, but validation requires a compiled backend.
        if (!hasGpu)
            return;

        auto request = Request("execute", 1, "measure q -> c;", method);
        auto &simulator = request.at("simulator").as_object();
        simulator["backend"] = "gpu";
        const int64_t values[] = {-2, -1, 0, maximum, maximum + 1};
        for (const auto value : values)
        {
            simulator["options"] = j::object{{name, value}};
            Call(request, value >= -1 && value <= maximum, true);
        }
    };
    check("gpu_tile_qubits", "statevector", INT_MAX);
    check("jacobi_svd_limit", "matrix_product_state", 256);
}

int RunMaestroRequestTests()
try
{
    Check(maestro_request_c_header_test(), "C header/ABI ownership check failed");
    TestStabilizerNonClifford();
    TestGlobalPhaseQueries();
    TestFixedBackendShotReuse();
    TestNetworkSimulatorPlaceholders();
    TestCandidateWidthRequests();
    TestCandidateWorkerBudget();
    TestSeededSharedRealizationWorkers();
    char *capabilities = MaestroGetCapabilitiesJson();
    Check(capabilities != nullptr, "Missing capabilities");
    auto caps = j::parse(capabilities).as_object();
    FreeResult(capabilities);
    TestGpuTuningBounds(caps);
    TestBatchEstimateRequests(caps);
    Check(caps.at("build").at("version").is_string(), "Missing build version");
    Check(caps.at("build").at("source_revision").is_string(), "Missing build revision");
    Check(caps.at("build").at("qcsim_revision").is_string() && !caps.at("build").at("qcsim_revision").as_string().empty(), "Missing QCSim revision");
    Check(caps.at("capability_scope") == "validation", "Capabilities must not promise device readiness");
    bool operatorQuery = false, precision = false, workers = false;
    for (const auto &diagnostic : caps.at("diagnostics").as_array())
    {
        if (diagnostic.at("name") != "operator_expectation")
            continue;
        operatorQuery = true;
        for (const auto &config : diagnostic.at("supported_configurations").as_array())
        {
            Check(config.at("method") == "matrix_product_state", "MPS query advertised for wrong method");
            Check(config.at("backend") == "qcsim" || config.at("backend") == "gpu", "MPS query advertised for wrong backend");
        }
    }
    for (const auto &option : caps.at("options").as_array())
    {
        if (option.at("name") == "precision")
        {
            precision = true;
            Check(option.at("enum") == j::array{"single", "double"}, "Precision choices differ from parser");
        }
        if (option.at("name") == "pp_workers")
        {
            workers = true;
            Check(option.at("minimum").to_number<int>() == 0 && option.at("maximum").to_number<int>() == 1024, "Worker bounds differ from parser");
        }
    }
    Check(operatorQuery && precision && workers, "Incomplete discovery metadata");
    TestNativeExtensions(caps);

    Check(!caps.at("python_required").as_bool(), "Native API must not require Python");
    Check(caps.at("schema_version").as_int64() == 2, "Wrong native schema");

    // Seeds remain meaningful across operations; shots configure sampling only.
    for (const char *operation : {"estimate", "statevector", "amplitudes", "probabilities", "state_probability", "inner_product", "mirror_fidelity",
                                  "noisy_fidelity", "diagnostics", "incremental_evolve", "validate"})
    {
        auto document = Request(operation, 1, "", std::string(operation) == "diagnostics" ? "density_matrix" : "statevector");
        const std::string kind(operation);
        if (kind == "estimate" || kind == "incremental_evolve")
            document["observables"] = j::array{"Z"};
        if (kind == "state_probability")
            document["target_state"] = "0";
        if (kind == "inner_product")
            document["other_circuit"] = document.at("circuit");
        if (kind == "incremental_evolve")
        {
            document["step_circuit"] = document.at("circuit");
            document["steps"] = j::array{0, 1};
        }
        if (kind == "noisy_fidelity")
            document["noise"] =
                j::object{{"mode", "coherent"},
                          {"channels", j::array{j::object{{"kind", "coherent_rotation"}, {"targets", j::array{0}}, {"rx", 0}, {"ry", 0}, {"rz", 0.1}}}}};
        Call(document, true, true);
        document["execution"].as_object()["shots"] = 999;
        for (bool validate : {false, true})
        {
            const auto error = Call(document, false, validate).at("error").as_object();
            Check(error.at("code") == "invalid_input" && std::string(error.at("message").as_string().c_str()) == "execution.shots does not apply to " + kind,
                  "Irrelevant shots were not rejected with operation context");
        }
    }

    auto request = Request("execute", 2, "x q[0]; measure q -> c;");
    auto result = Call(request);
    Near(Real(result.at("counts").at("10")), 80);
    Check(result.at("execution_metadata").at("method") == "statevector", "Fixed backend method changed");

    // Typed options are reported under the native keys they configure.
    auto mps = Request("execute", 2, "h q[0]; measure q -> c;", "matrix_product_state");
    const auto sampling = [](const j::object &response) {
        return response.at("execution_metadata").at("configured_options").at("mps_sample_measure_algorithm");
    };
    Check(sampling(Call(mps)) == "mps_probabilities", "Default MPS sampling was not reported");
    mps["simulator"].as_object()["options"] = j::object{{"mps_sampling", "apply_measure"}};
    Check(sampling(Call(mps)) == "mps_apply_measure", "Configured MPS sampling was not reported");
    mps["simulator"].as_object()["options"] = j::object{{"mps_sampling", "collapse"}};
    Call(mps, false);
    mps["simulator"].as_object()["options"] = j::object{{"mps_measure_no_collapse", true}};
    Call(mps, false);

    request["operation"] = "statevector";
    request["execution"].as_object().erase("shots");
    result = Call(request);
    Near(Real(result.at("amplitudes").at(1).at(0)), 1);
    Near(Real(result.at("amplitudes").at(2).at(0)), 0);
    request["operation"] = "probabilities";
    result = Call(request);
    Near(Real(result.at("probabilities").at(1)), 1);
    request["operation"] = "state_probability";
    request["target_state"] = "10";
    Near(Real(Call(request).at("probability")), 1);

    request = Request("execute", 2, "x q[1]; measure q[1] -> c[3];", "statevector", 4);
    result = Call(request);
    Near(Real(result.at("counts").at("0001")), 80);
    request["noise"] = j::object{{"channels", j::array{j::object{{"kind", "readout"}, {"targets", j::array{1}}, {"probability", 1}}}}};
    result = Call(request);
    Near(Real(result.at("counts").at("0000")), 80);

    request = Request("estimate", 1, "h q[0];", "density_matrix");
    request["observables"] = j::array{"X", "Z"};
    request["noise"] = j::object{{"evaluation", "exact"}, {"channels", j::array{j::object{{"kind", "t1"}, {"targets", j::array{0}}, {"gamma", 0.36}}}}};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), 0.8);
    Near(Real(result.at("expectation_values").at(1)), 0.36);
    request["operation"] = "diagnostics";
    request.erase("observables");
    result = Call(request);
    Near(Real(result.at("trace").at(0)), 1);
    Near(Real(result.at("purity")), (1 + 0.8 * 0.8 + 0.36 * 0.36) / 2);
    request["operation"] = "probabilities";
    result = Call(request);
    Near(Real(result.at("probabilities").at(0)), 0.68);
    request["operation"] = "statevector";
    Call(request, false);
    request["operation"] = "estimate";
    request["observables"] = j::array{"X", "Z"};
    request["simulator"].as_object()["method"] = "matrix_product_operator";
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), 0.8);

    request = Request("estimate", 1, "h q[0];", "density_matrix");
    request["observables"] = j::array{"X"};
    request["noise"] =
        j::object{{"evaluation", "exact"}, {"channels", j::array{j::object{{"kind", "pauli"}, {"targets", j::array{0}}, {"px", 0}, {"py", 0}, {"pz", 0.25}}}}};
    Near(Real(Call(request).at("expectation_values").at(0)), 0.5);
    request["simulator"].as_object()["method"] = "statevector";
    request["noise"].as_object()["evaluation"] = "trajectories";
    request["noise"].as_object()["realizations"] = 10000;
    auto sampled = Call(request);
    Check(std::abs(Real(sampled.at("expectation_values").at(0)) - 0.5) < 5 * std::sqrt(0.75 / 10000), "Sampled noise does not converge");
    Near(Real(Call(request).at("expectation_values").at(0)), Real(sampled.at("expectation_values").at(0)));

    request = Request("inner_product", 2, "h q[0]; cx q[0],q[1];");
    request["other_circuit"] = request.at("circuit");
    Near(Real(Call(request).at("inner_product").at(0)), 1);
    request["operation"] = "mirror_fidelity";
    request.erase("other_circuit");
    Near(Real(Call(request).at("fidelity")), 1);
    request = Request("incremental_evolve", 1, "");
    request["step_circuit"] = Request("execute", 1, "x q[0];").at("circuit");
    request["steps"] = j::array{0, 1, 2};
    request["observables"] = j::array{"Z"};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0).at(0)), 1);
    Near(Real(result.at("expectation_values").at(1).at(0)), -1);
    Near(Real(result.at("expectation_values").at(2).at(0)), 1);

    // With a zero horizon, the unused step cannot make initial readout intermediate.
    request = Request("incremental_evolve", 1, "h q[0]; measure q[0] -> c[0];");
    request["step_circuit"] = Request("execute", 1, "if(c==1) z q[0];").at("circuit");
    request["steps"] = j::array{0};
    request["observables"] = j::array{"X"};
    Near(Real(Call(request).at("expectation_values").at(0).at(0)), 1);
    request["steps"] = j::array{0, 1};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0).at(0)), 1);
    Near(Real(result.at("expectation_values").at(1).at(0)), 0);

    request = Request("incremental_evolve", 1, "");
    request["step_circuit"] = Request("execute", 1, "rx(0.3) q[0]; measure q[0] -> c[0];").at("circuit");
    request["observables"] = j::array{"Z"};
    for (const auto &steps : {j::array{1, 2, 3}, j::array{2}})
    {
        request["steps"] = steps;
        result = Call(request);
        for (size_t i = 0; i < steps.size(); ++i)
            Near(Real(result.at("expectation_values").at(i).at(0)), std::cos(0.3 * Real(steps[i])));
    }

    request = Request("incremental_evolve", 1, "x q[0]; measure q[0] -> c[0];");
    request["step_circuit"] = Request("execute", 1, "if(c==1) x q[0]; x q[0]; measure q[0] -> c[0];").at("circuit");
    request["steps"] = j::array{1, 2, 3};
    request["observables"] = j::array{"Z"};
    result = Call(request);
    for (const auto &values : result.at("expectation_values").as_array())
        Near(Real(values.at(0)), -1);

    request = Request("checkpoint_batch", 2, "x q[0]; measure q[0] -> c[0]; x q[0];");
    request["suffixes"] = j::array{Request("execute", 2, "z q[1]; if(c==1) x q[0]; measure q[0] -> c[1]; measure q[1] -> c[0];").at("circuit"),
                                   Request("execute", 2, "measure q[1] -> c[1];").at("circuit")};
    result = Call(request);
    Near(Real(result.at("results").at(0).at("counts").at("01")), 80);
    Near(Real(result.at("results").at(1).at("counts").at("10")), 80);

    request = Request("checkpoint_batch", 1, "x q[0];");
    request["suffixes"] = j::array{Request("execute", 1, "measure q->c;").at("circuit"), Request("execute", 1, "x q[0]; measure q->c;").at("circuit")};
    result = Call(request);
    Near(Real(result.at("results").at(0).at("counts").at("1")), 80);
    Near(Real(result.at("results").at(1).at("counts").at("0")), 80);
    auto extendedCheckpoint = request;
    extendedCheckpoint["simulator"].as_object()["method"] = "extended_stabilizer";
    extendedCheckpoint["simulator"].as_object()["options"] = j::object{{"counts_policy", "multinomial_v1"}};
    extendedCheckpoint["execution"].as_object()["shots"] = 4096;
    const auto repeatedMeasurement = extendedCheckpoint.at("suffixes").at(0);
    extendedCheckpoint["suffixes"].as_array().push_back(repeatedMeasurement);
    const auto suffixResults = Call(extendedCheckpoint).at("results").as_array();
    for (size_t index = 0; index < suffixResults.size(); ++index)
    {
        Check(suffixResults[index].at("sampling_strategy") == "terminal_v1", "Extended-stabilizer count batch replayed the checkpoint");
        Near(Real(suffixResults[index].at("counts").at(index == 1 ? "0" : "1")), 4096);
    }
    for (const auto &launch : j::array{nullptr, j::object{{"profile", "local"}, {"ranks", 2}}})
    {
        auto nested = request;
        nested["suffixes"].as_array()[0].as_object()["launch"] = launch;
        for (bool validate : {false, true})
        {
            const auto error = Call(nested, false, validate).at("error").as_object();
            Check(error.at("code") == "invalid_input" && error.at("message") == "Unknown field: launch", "Checkpoint suffix accepted launch metadata");
        }
    }

    request = Request("execute", 1, "x q[0]; measure q->c;");
    request["execution"].as_object()["shots"] = 0;
    Call(request, false, true);
    request["execution"].as_object()["shots"] = 1;
    request["simulator"].as_object()["options"] = j::object{{"not_an_option", true}};
    Call(request, false, true);
    request["simulator"].as_object()["options"] = j::object{{"mpo_hermitize_after_truncation", true}};
    Call(request, false, true);
    request["simulator"].as_object()["options"] = j::object{};
    request["simulator"].as_object()["backend"] = "distributed_gpu";
    request["simulator"].as_object()["method"] = "density_matrix";
    Call(request, false, true);
    request = Request("statevector", 30, "x q[0];");
    Call(request, false, true);
    request = Request("execute", 1, "not valid QASM;");
    Call(request, false, true);

    // Native instructions retain identity gates so configured noise is applied.
    request = Request("estimate", 1, "", "density_matrix");
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"source", j::array{j::object{{"name", "id"}, {"qubits", j::array{0}}}}}};
    request["observables"] = j::array{"Z"};
    request["noise"] = j::object{{"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 1}}}}};
    Near(Real(Call(request).at("expectation_values").at(0)), -1);
    request.erase("noise");
    request["operation"] = "incremental_evolve";
    // An explicit value keeps the singleton outer array from copying the matrix.
    request["step_circuit"] =
        j::object{{"format", "instructions"},
                  {"num_qubits", 1},
                  {"source", j::array{j::object{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::value(j::array{0, 1, 1, 0})}}}}}};
    request["steps"] = j::array{0, 1, 2};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0).at(0)), 1);
    Near(Real(result.at("expectation_values").at(1).at(0)), -1);
    Near(Real(result.at("expectation_values").at(2).at(0)), 1);
    request["simulator"].as_object()["method"] = "statevector";
    Call(request, true, true);
    result = Call(request);
    Near(Real(result.at("expectation_values").at(1).at(0)), -1);

    request.at("step_circuit").as_object()["source"] =
        j::array{j::object{{"name", "pauli_channel"}, {"qubits", j::array{0}}, {"probabilities", j::array{0.5, 0.5, 0, 0}}}};
    for (const std::string method : {"statevector", "path_integral", "density_matrix"})
    {
        const bool sampled = method != "density_matrix";
        request["simulator"].as_object()["method"] = method;
        result = Call(request);
        const auto &metadata = result.at("execution_metadata").as_object();
        Check(metadata.at("stochastic_execution").as_bool() == sampled &&
                  metadata.at("estimate_evaluation") == (sampled ? "single_trajectory" : "deterministic"),
              "Incremental evolution must distinguish a single trajectory from exact channel evolution");
        Near(Real(metadata.at("measurement_trajectories")), sampled ? 1 : 0);
        Near(std::abs(Real(result.at("expectation_values").at(1).at(0))), sampled ? 1 : 0);
    }

    request = Request("checkpoint_batch", 1, "x q[0];", "density_matrix");
    request["suffixes"] = j::array{Request("execute", 1, "measure q->c;").at("circuit"), Request("execute", 1, "x q[0]; measure q->c;").at("circuit")};
    request["noise"] = j::object{{"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 1}}}}};
    result = Call(request);
    Check(result.at("noise_scope") == "suffix_only_ideal_prefix", "Checkpoint noise scope missing");
    Near(Real(result.at("results").at(0).at("counts").at("1")), 80);
    Near(Real(result.at("results").at(1).at("counts").at("1")), 80);

    request = Request("diagnostics", 2, "h q[0]; cx q[0],q[1];", "density_matrix");
    request["diagnostics"] = j::array{"partial_trace"};
    request["keep_qubits"] = j::array{0};
    result = Call(request);
    Near(Real(result.at("partial_trace").at("row_major").at(0).at(0)), 0.5);
    Near(Real(result.at("partial_trace").at("row_major").at(3).at(0)), 0.5);
    request["keep_qubits"] = j::array{2};
    Call(request, false, true);
    request["diagnostics"] = j::array{"unknown"};
    Call(request, false, true);

    // Trim and recanonicalize serve MPS and MPO; the mixed-state diagnostics
    // and maintenance stay with density matrices and MPOs.
    for (const char *method : {"matrix_product_state", "matrix_product_operator"})
    {
        request = Request("diagnostics", 3, "h q[0]; cx q[0],q[1]; cx q[1],q[2];", method);
        request["maintenance"] = j::array{"recanonicalize", "trim"};
        Call(request, true, true);
        result = Call(request);
        Check(result.contains("trace") == (std::string(method) == "matrix_product_operator"), "Default diagnostics do not follow the method");
    }
    request = Request("diagnostics", 2, "h q[0]; cx q[0],q[1];", "matrix_product_state");
    for (const auto &field : {j::object{{"diagnostics", j::array{"trace"}}}, j::object{{"maintenance", j::array{"hermitize"}}}})
    {
        auto invalid = request;
        for (const auto &[key, value] : field)
            invalid[key] = value;
        Check(Call(invalid, false, true).at("error").at("code") == "unsupported_capability", "MPS accepted a mixed-state diagnostic");
    }
    request = Request("diagnostics", 2, "h q[0];", "density_matrix");
    request["maintenance"] = j::array{"trim"};
    Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "A density matrix accepted trim");
    request = Request("diagnostics", 2, "h q[0];");
    Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "A statevector accepted diagnostics");

    request = Request("estimate", 1, "x q[0];");
    request["observables"] = j::array{"Z"};
    request["simulator"].as_object()["selection"] = "automatic";
    request["simulator"].as_object()["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "matrix_product_state"}}};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), -1);
    Check(result.at("execution_metadata").at("method") == "matrix_product_state", "Automatic metadata must describe executed backend");

    for (auto distribution : {j::object{{"devices", j::array{0, 1, 2}}}, j::object{{"devices", j::array{0, 0}}}, j::object{{"max_queued_gates", 0}},
                              j::object{{"global_qubits", j::array{3}}}, j::object{{"flags", "wrong"}}, j::object{{"snapshot_storage", "wrong"}}})
    {
        request = Request("execute", 2, "measure q->c;");
        request["simulator"] = j::object{{"backend", "distributed_gpu"}, {"distribution", distribution}};
        Call(request, false, true);
    }
    request["simulator"] =
        j::object{{"backend", "distributed_gpu"},
                  {"distribution", j::object{{"devices", j::array{0, 0}}, {"global_qubits", j::array{1}}, {"flags", 1}, {"backend", "conventional"}}}};
#ifdef __linux__
    Call(request, true, true); // Logical shared-device validation needs no GPU.
#else
    Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "Uncompiled distributed backend should be rejected");
#endif

    request = Request("probabilities", 1, "");
    request["circuit"] = j::object{
        {"format", "instructions"},
        {"num_qubits", 1},
        {"source", j::array{j::object{{"name", "x"}, {"qubits", j::array{0}}}, j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", 0.001}},
                            j::object{{"name", "reset"}, {"qubits", j::array{0}}}}}};
    Near(Real(Call(request).at("probabilities").at(0)), 1);
    request["circuit"].as_object()["source"].as_array().push_back(j::object{{"name", "unknown"}, {"qubits", j::array{0}}});
    Call(request, false, true);
    request = Request("execute", 1, "x q[0]; measure q->c;");
    request["simulator"] = j::object{{"backend", "gpu"}, {"options", j::object{{"gpu_device", 2147483647}}}};
    result = Call(request, false);
    Check(result.at("error").at("code") != "", "Backend selection failures must be explicit");
    request = Request("statevector", 1, "");
    request["circuit"] = j::object{{"format", "instructions"},
                                   {"num_qubits", 1},
                                   {"source", j::array{j::object{{"name", "u2"}, {"qubits", j::array{0}}, {"params", j::array{0, std::acos(-1.0)}}}}}};
    result = Call(request);
    Near(Real(result.at("amplitudes").at(0).at(0)), std::sqrt(0.5));
    Near(Real(result.at("amplitudes").at(1).at(0)), std::sqrt(0.5));
    request["circuit"].as_object()["source"].as_array()[0].as_object()["params"] = j::array{};
    Call(request, false, true);
    request = Request("noisy_fidelity", 1, "h q[0];");
    request["noise"] = j::object{{"mode", "coherent"},
                                 {"realizations", 2},
                                 {"channels", j::array{j::object{{"kind", "coherent_rotation"}, {"targets", j::array{0}}, {"rx", 0}, {"ry", 0}, {"rz", 0}}}}};
    Near(Real(Call(request).at("fidelity")), 1);
    auto parameterized = Request("estimate", 1, "");
    parameterized["circuit"] = j::object{
        {"num_qubits", 1}, {"source", "OPENQASM 3.0; input float theta; qubit q; rx(theta) q;"}, {"parameters", j::object{{"theta", std::acos(-1.0)}}}};
    parameterized["observables"] = j::array{"Z"};
    Near(Real(Call(parameterized).at("expectation_values").at(0)), -1);
    auto batch = j::object{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{request, parameterized}}};
    result = Call(batch);
    Near(Real(result.at("results").at(0).at("fidelity")), 1);
    Near(Real(result.at("results").at(1).at("expectation_values").at(0)), -1);
    auto invalid = Request("diagnostics", 1, "", "matrix_product_operator");
    invalid["simulator"].as_object()["options"] = j::object{{"mpo_kraus_completeness_check", "typo"}};
    Call(invalid, false, true);
    batch["requests"].as_array().push_back(invalid);
    Call(batch, false, true);
    batch["requests"] = j::array{parameterized};
    batch["simulator"] = j::object{{"backend", "qcsim"}};
    Call(batch, false,
         true); // Batch members must carry their own configuration.

    // Parser failures are input errors in both validation and execution.
    for (const auto &instruction : j::array{j::object{{"name", "cx"}, {"qubits", j::array{0}}}, j::object{{"name", "x"}, {"qubits", j::array{0, 1}}},
                                            j::object{{"name", "ccx"}, {"qubits", j::array{0, 1}}}, j::object{{"name", "unknown"}, {"qubits", j::array{0}}},
                                            j::object{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{0}}}})
    {
        request = Request("execute", 3, "");
        request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 3}, {"source", j::array{instruction}}};
        for (bool validate : {false, true})
            Check(Call(request, false, validate).at("error").at("code") == "invalid_input", "Instruction errors must be invalid_input");
    }

    // A checkpoint_batch prefix runs once and holds what the prefix of Python's PrefixCheckpointedSimulator holds:
    // gates, resets and the channel instructions its backend takes there. A density matrix applies a channel
    // exactly. A statevector or a matrix product state takes one with a single branch, which is a gate (a Kraus set
    // of one operator, a damping of zero), and refuses one whose branch it would draw once for every suffix shot.
    const auto prefixed = [&](const char *method, j::array source) {
        auto checkpoint = Request("checkpoint_batch", 1, "", method);
        checkpoint["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"num_clbits", 1}, {"source", std::move(source)}};
        checkpoint["suffixes"] = j::array{Request("execute", 1, "measure q->c;").at("circuit")};
        checkpoint["execution"].as_object()["shots"] = 2000;
        return checkpoint;
    };
    const j::object flip{{"name", "x"}, {"qubits", j::array{0}}}, reset{{"name", "reset"}, {"qubits", j::array{0}}};
    const j::object turned{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::value(j::array{0, 1, 1, 0})}}};
    const auto damping = [](double gamma) {
        return j::object{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{j::object{{"kind", "amplitude_damping"}, {"gamma", gamma}}}}};
    };
    const auto ones = [&](const j::object &checkpoint) {
        // A copy: the response it is read from does not outlive the statement.
        const j::object counts = Call(checkpoint).at("results").at(0).at("counts").as_object();
        return counts.contains("1") ? counts.at("1").to_number<double>() / 2000 : 0.0;
    };
    for (const char *method : {"density_matrix", "statevector", "matrix_product_state"})
    {
        Check(ones(prefixed(method, {flip, reset})) == 0, "A reset in a checkpoint prefix did not return the qubit to |0>");
        Check(ones(prefixed(method, {turned})) == 1, "A Kraus instruction of one operator in a checkpoint prefix did not act as its gate");
        Check(ones(prefixed(method, {flip, damping(0.0)})) == 1, "A damping of zero in a checkpoint prefix changed the state");
    }
    Check(std::abs(ones(prefixed("density_matrix", {flip, damping(0.3)})) - 0.7) < 0.04, "A density matrix did not apply the damping of a prefix exactly");
    for (const char *method : {"statevector", "matrix_product_state"})
        for (bool validate : {false, true})
        {
            const auto error = Call(prefixed(method, {flip, damping(0.3)}), false, validate).at("error").as_object();
            Check(error.at("code") == "unsupported_capability" &&
                      std::string(error.at("message").as_string().c_str()).rfind("A checkpoint prefix runs once", 0) == 0,
                  "A checkpoint prefix drew one branch of a channel for every suffix shot");
        }
    Check(Call(prefixed("tensor_network", {flip, damping(0.0)}), false, true).at("error").at("code") == "unsupported_capability",
          "A checkpoint prefix held a channel on a backend that holds none");
    // Its end measurements are removed, since only suffixes are sampled: a prefix that is a whole program, with
    // its measurements at the end as OpenQASM has them, does not collapse the saved state, and every suffix shot
    // samples it.
    for (const char *method : {"statevector", "density_matrix"})
    {
        request = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1]; measure q->c;", method);
        request["suffixes"] = j::array{Request("execute", 2, "measure q->c;", method).at("circuit")};
        request["execution"].as_object()["shots"] = 2000;
        const j::object whole = Call(request).at("results").at(0).at("counts").as_object();
        Check(whole.size() == 2 && whole.contains("00") && whole.contains("11") && std::abs(whole.at("11").to_number<double>() / 2000 - 0.5) < 0.05,
              "The end measurements of a checkpoint prefix collapsed the saved state");
    }
    // A measurement that a later operation of the prefix reads or follows runs, once: every suffix shot continues
    // from the one outcome, and the operation that depends on it has it. The outcome is not returned.
    for (const char *method : {"statevector", "density_matrix"})
    {
        request = Request("checkpoint_batch", 2, "h q[0]; measure q[0]->c[0]; if(c==1) x q[1];", method);
        request["suffixes"] = j::array{Request("execute", 2, "measure q->c;", method).at("circuit")};
        request["execution"].as_object()["shots"] = 500;
        const j::object collapsed = Call(request).at("results").at(0).at("counts").as_object();
        Check(collapsed.size() == 1 && (collapsed.contains("00") || collapsed.contains("11")) && collapsed.begin()->value().to_number<size_t>() == 500,
              "A measurement in a checkpoint prefix did not collapse once for every suffix shot");
    }
    // A noise block still acts on the suffixes of a prefix that ends with a measurement: the measured qubit reads 1
    // in every shot, and the other, flipped in the suffix, is flipped back in a quarter of them.
    request = Request("checkpoint_batch", 2, "x q[0]; measure q[0]->c[0];");
    request["suffixes"] = j::array{Request("execute", 2, "x q[1]; measure q->c;").at("circuit")};
    request["execution"].as_object()["shots"] = 2000;
    request["noise"] = j::object{{"mode", "pauli"},
                                 {"evaluation", "trajectories"},
                                 {"realizations", 2000},
                                 {"seed", 7},
                                 {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{1}}, {"probability", 0.25}}}}};
    request["simulator"].as_object()["selection"] = "fixed";
    {
        const j::object noisy = Call(request).at("results").at(0).at("counts").as_object();
        const double kept = noisy.contains("11") ? noisy.at("11").to_number<double>() / 2000 : 0.0;
        Check(noisy.size() == 2 && noisy.contains("10") && std::abs(kept - 0.75) < 0.04, "Suffix noise after a measuring checkpoint prefix is wrong");
    }

    for (const auto *field : {"other_circuit", "step_circuit", "suffixes", "steps", "requests", "diagnostics", "maintenance", "keep_qubits", "basis_states",
                              "target_state", "observables", "max_output_elements"})
    {
        request = Request("execute", 1, "");
        request[field] = j::object{{"unknown_nested_field", true}};
        Check(Call(request, false, true).at("error").at("code") == "invalid_input", "Irrelevant operation field was accepted");
    }
    request = Request("diagnostics", 1, "", "density_matrix");
    request["keep_qubits"] = j::array{0};
    Call(request, false, true);
    for (const auto &instruction : j::array{j::object{{"name", "reset"}, {"qubits", j::array{0}}, {"duration", 1}},
                                            j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", 1}, {"operators", j::array{}}}})
    {
        request = Request("execute", 1, "");
        request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"source", j::array{instruction}}};
        Call(request, false, true);
    }

    // Checkpoint seeds promise repeatability of the entire ordered request, not
    // invariant per-branch samples after branches are moved or changed.
    request = Request("checkpoint_batch", 1, "");
    request["suffixes"] = j::array{Request("execute", 1, "x q[0]; measure q->c;").at("circuit"), Request("execute", 1, "h q[0]; measure q->c;").at("circuit")};
    request["noise"] = j::object{{"mode", "pauli"},
                                 {"seed", 123},
                                 {"realizations", 40},
                                 {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.3}},
                                                       j::object{{"kind", "readout"}, {"targets", j::array{0}}, {"probability", 0.1}}}}};
    const auto checkpoint = Call(request).at("results");
    Check(checkpoint == Call(request).at("results"), "Seeded checkpoint changed across repeats");
    for (const auto &suffix : checkpoint.as_array())
    {
        int64_t count = 0;
        for (const auto &entry : suffix.at("counts").as_object())
            count += entry.value().to_number<int64_t>();
        Check(count == 80, "Checkpoint lost shots");
    }

    request = Request("noisy_fidelity", 1, "");
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"source", j::array{j::object{{"name", "h"}, {"qubits", j::array{0}}}}}};
    request["noise"] =
        j::object{{"mode", "coherent"},
                  {"seed", 12},
                  {"realizations", 8},
                  {"channels", j::array{j::object{{"kind", "coherent_rotation"}, {"targets", j::array{0}}, {"rx", 0.2}, {"ry", 0.1}, {"rz", 0.3}}}}};
    const auto fidelity = Real(Call(request).at("fidelity"));
    request["circuit"].as_object()["source"].as_array().push_back(j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", 0.001}});
    Near(Real(Call(request).at("fidelity")), fidelity);
    request.erase("noise");
    request["operation"] = "mirror_fidelity";
    Near(Real(Call(request).at("fidelity")), 1);

    request = Request("execute", 1, "");
    request["launch"] = j::object{{"profile", "missing"}, {"ranks", 999}};
    Check(Call(request, false, true).at("error").at("code") == "invalid_input", "Native validation ignored launch metadata");
    Call(request, false);
    auto nested = j::object{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{request}}};
    Call(nested, false, true);
    TestLightconeEstimation();
    TestCliffordParityEstimation();
    TestNonCliffordParityEstimation();
    TestRequestNoiseAndOptions();
    TestMixedStateExecution();
    TestLegacySeeds();
    TestTrajectoryOptions();
    TestNativeRandomSeeds();
    TestRequestSeedParsing();
    TestNetworkBondDefaults();
    TestGateFusionConfiguration();
    TestVirtualRoutingConfiguration();
    TestTypedTrajectoryConfiguration();
    TestFrameCountPolicy();
    TestFrameCountRequests();
    TestFusionPublicInterfaces();
    TestFusionMetadata();
    TestPauliPropagatorDedupDefault();
    TestPauliTuningForwarding();
    TestExtendedStabilizerConfiguration();
    TestAutomaticGpuMixedStateFallback();

    std::cout << "Native request API: " << checks << " checks passed\n";
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << "Native request API failure after " << checks << " checks: " << error.what() << '\n';
    return 1;
}

#ifndef MAESTRO_EMBEDDED_NATIVE_TESTS
int main()
{
    return RunMaestroRequestTests();
}
#endif
