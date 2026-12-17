// Numerical contract tests through the public request API, without Python/GPU.
#include "../Execution/NoisyEstimation.h"
#include "../Simulators/Core/Factory.h"
#include "../maestrolib/Interface.h"
#include <array>
#include <boost/json.hpp>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace j = boost::json;
void Check(bool, const char *);
void Near(double, double);
double Real(const j::value &);
j::object Request(const char *, size_t, const std::string &, const char * = "statevector", size_t = 0);
j::object Call(const j::object &, bool = true, bool = false);

namespace
{
j::object Estimate(const std::string &body, j::array observables, j::object channel, const char *method = "density_matrix", size_t qubits = 1)
{
    auto request = Request("estimate", qubits, body, method);
    request["observables"] = observables;
    request["noise"] = j::object{{"channels", j::array{channel}}, {"seed", 23}};
    return request;
}

j::object Channel(const char *kind, j::object parameters, j::array targets = {0})
{
    parameters["kind"] = kind;
    parameters["targets"] = targets;
    return parameters;
}

void SameExpectations(const j::object &a, const j::object &b)
{
    const auto &left = a.at("expectation_values").as_array();
    const auto &right = b.at("expectation_values").as_array();
    Check(left.size() == right.size(), "Expectation shape changed");
    for (size_t i = 0; i < left.size(); ++i)
        Near(Real(left[i]), Real(right[i]));
}

j::object ThermalCall(const j::object &request, bool sampled, bool validate = false)
{
    struct Capture
    {
        std::ostringstream output;
        std::streambuf *previous = std::cerr.rdbuf(output.rdbuf());

        ~Capture()
        {
            std::cerr.rdbuf(previous);
        }
    } capture;

    const auto result = Call(request, true, validate);
    const auto warning = capture.output.str();
    if (validate || !sampled)
    {
        Check(warning.empty(), "Validation/exact thermal execution warned");
    }
    else
    {
        const std::string expected = "Sampled thermal approximation for circuit qubits [0]: effective T2 "
                                     "clamped to T1.";
        const auto first = warning.find(expected);
        Check(first != std::string::npos, "Missing sampled thermal warning");
        Check(warning.find(expected, first + expected.size()) == std::string::npos, "Thermal warning repeated for each realization");
    }
    if (!validate)
    {
        bool marked = false;
        for (const auto &value : result.at("noise").at("approximations").as_array())
            marked |= value == "thermal_T2_clamped_to_T1";
        Check(marked == sampled, "Incorrect thermal approximation metadata");
    }
    return result;
}

void TestThermalApproximation()
{
    // Relaxation with T2 > T1 has no branch drawn without the state. A method
    // that neither holds nor samples channels draws it as an explicit T2=T1
    // model does, and says so. The statevector and the matrix product state
    // sample the channel itself and the mixed-state methods apply it: those
    // keep the supplied T2, including the physical limit.
    for (const char *method : {"tensor_network", "path_integral", "statevector", "matrix_product_state", "density_matrix", "matrix_product_operator"})
    {
        const std::string name(method);
        const bool clamped = name == "tensor_network";
        const bool trajectories = name == "statevector" || name == "matrix_product_state" || name == "path_integral";
        for (const char *kind : {"thermal_relaxation", "thermal_relaxation_2q", "idle"})
        {
            for (const double t2 : {1.5, 2.0})
            {
                auto channel = Channel(kind, {{"t1", 1.0}, {"t2", t2}});
                if (std::string(kind) != "idle")
                    channel["duration"] = 0.3;
                const std::string body = std::string(kind) == "thermal_relaxation_2q" ? "h q[0]; cx q[1],q[0];" : "h q[0];";
                auto request = Estimate(body, {"XI"}, channel, method, 2);
                if (std::string(kind) == "idle")
                    request["circuit"] = j::object{{"format", "instructions"},
                                                   {"num_qubits", 2},
                                                   {"source", j::array{j::object{{"name", "h"}, {"qubits", j::array{0}}},
                                                                       j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", 0.3}}}}};
                request["noise"].as_object()["realizations"] = clamped ? 256 : trajectories ? 1024 : 1;
                ThermalCall(request, clamped, true);
                const auto result = ThermalCall(request, clamped);
                if (clamped)
                {
                    SameExpectations(result, ThermalCall(request, true));
                    auto explicitT2 = request;
                    explicitT2["noise"].as_object()["channels"].as_array()[0].as_object()["t2"] = 1.0;
                    SameExpectations(result, ThermalCall(explicitT2, false));
                    Check(std::abs(Real(result.at("expectation_values").at(0)) - std::exp(-0.3)) < 0.1,
                          "Sampled thermal coherence did not follow effective T2=T1");
                }
                else if (name == "statevector")
                {
                    Check(result.at("noise").at("evaluation") == "terminal_channels" && Real(result.at("realization_standard_errors").at(0)) == 0.,
                          "Terminal thermal channel was sampled on the dense statevector");
                    Near(Real(result.at("expectation_values").at(0)), std::exp(-0.3 / t2));
                }
                else if (trajectories)
                {
                    // Trajectories of the channel: the calibrated coherence
                    // (0.82 or 0.86), not that of the clamp (0.74).
                    SameExpectations(result, ThermalCall(request, false));
                    Check(result.at("noise").at("evaluation") == "trajectories", "A pure-state method did not sample its relaxation");
                    Check(std::abs(Real(result.at("expectation_values").at(0)) - std::exp(-0.3 / t2)) < 0.05,
                          "Sampled thermal channels did not keep the calibrated T2");
                }
                else
                {
                    Near(Real(result.at("expectation_values").at(0)), std::exp(-0.3 / t2));
                }
            }
        }
    }

    // The clamp is reported only where the circuit draws it: idle relaxation
    // without delays, and a zero-duration gate relaxation (the identity), are
    // not approximated.
    {
        auto idle = Estimate("h q[0];", {"XI"}, Channel("idle", {{"t1", 1.0}, {"t2", 2.0}}), "tensor_network", 2);
        idle["noise"].as_object()["realizations"] = 256;
        ThermalCall(idle, false);
        auto instant = Estimate("h q[0];", {"XI"}, Channel("thermal_relaxation", {{"duration", 0.0}, {"t1", 1.0}, {"t2", 2.0}}), "tensor_network", 2);
        instant["noise"].as_object()["realizations"] = 256;
        ThermalCall(instant, false);
    }

    // No pure-state method evaluates noise exactly. Maps that have no branch
    // drawn without the state are refused where they cannot be sampled, and
    // accepted by the methods that sample channels.
    auto thermal = Channel("thermal_relaxation", {{"duration", 0.3}, {"t1", 1.0}, {"t2", 1.5}});
    auto request = Estimate("h q[0];", {"XI"}, thermal, "statevector", 2);
    request["noise"].as_object()["evaluation"] = "exact";
    Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "Exact thermal evolution accepted on a pure-state method");
    request["noise"].as_object().erase("evaluation");
    for (const auto &channel : j::array{Channel("generalized_amplitude_damping", {{"gamma", 0.2}, {"excited_population", 0.1}}),
                                        Channel("correlated_phase_flip", {{"probability", 0.2}}, {0, 1}),
                                        Channel("kraus", {{"operators", j::array{j::value(j::array{1, 0, 0, 1})}}})})
    {
        request["noise"].as_object()["channels"] = j::array{thermal, channel};
        for (const char *method : {"tensor_network", "extended_stabilizer"})
        {
            request["simulator"].as_object()["method"] = method;
            Check(Call(request, false, true).at("error").at("code") == "unsupported_capability",
                  "A channel that needs the state was accepted by a method that cannot sample it");
        }
        for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
        {
            request["simulator"].as_object()["method"] = method;
            Check(Call(request, true, true).at("valid").as_bool(), "A method that samples channels refused one");
        }
    }
}

void TestPathIntegralNoisyProbability()
{
    auto request = Request("noisy_prob", 1, "x q[0];", "path_integral");
    request["target_state"] = "1";
    const auto readout = Channel("readout", {{"p_meas1_prep0", 0.1}, {"p_meas0_prep1", 0.3}});
    request["noise"] = j::object{{"channels", j::array{readout}}};
    const auto ideal = Call(request);
    Near(Real(ideal.at("probability")), 0.7);
    Near(Real(ideal.at("std_error")), 0.);
    Check(Real(ideal.at("noise_realizations")) == 1 && Real(ideal.at("realizations_evaluated")) == 1,
          "An automatic readout-only probability should evaluate one realization");
    // Native state queries require fixed selection, even when the caller omits candidates.
    auto automatic = request;
    automatic["simulator"].as_object()["selection"] = "automatic";
    for (bool validate : {false, true})
        Check(Call(automatic, false, validate).at("error").at("code") == "unsupported_capability", "Automatic query selection was accepted");
    automatic["simulator"].as_object()["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", "path_integral"}}};
    for (bool validate : {false, true})
        Check(Call(automatic, false, validate).at("error").at("code") == "unsupported_capability", "A noisy_prob candidate list was accepted");
    for (const auto *mode : {"combined", "pauli", "coherent"})
    {
        auto selected = request;
        auto &noise = selected["noise"].as_object();
        noise["mode"] = mode;
        noise["realizations"] = 19;
        Call(selected, true, true);
        const auto result = Call(selected);
        Near(Real(result.at("probability")), .7);
        Near(Real(result.at("std_error")), 0.);
        Check(Real(result.at("noise_realizations")) == 19 && Real(result.at("noise").at("requested_realizations")) == 19 &&
                  Real(result.at("realizations_evaluated")) == 1 && result.at("execution_metadata").at("estimate_evaluation") == "deterministic",
              "An explicit readout-only schedule should evaluate one deterministic realization in every mode");
    }

    const j::array operators{j::array{1, 0, 0, 0.8}, j::array{0, 0.6, 0, 0}};
    request["noise"].as_object()["channels"] = j::array{Channel("kraus", {{"operators", operators}}), readout};
    request["noise"].as_object()["seed"] = 19;
    request["noise"].as_object()["realizations"] = 1024;
    Call(request, true, true);
    const auto noisy = Call(request);
    const double mean = Real(noisy.at("probability")), error = Real(noisy.at("std_error"));
    Near(error, std::sqrt((mean - 0.1) * (0.7 - mean) / 1023.));
    Check(std::abs(mean - 0.484) < 5. * error && Real(noisy.at("noise_realizations")) == 1024 && Real(noisy.at("realizations_evaluated")) == 1024 &&
              noisy.at("execution_metadata").at("estimate_evaluation") == "trajectory_average" && !noisy.contains("amplitude"),
          "noisy_prob did not average readout-adjusted populations over the Kraus trajectories");
    Near(Real(Call(request).at("probability")), mean);
    request["noise"].as_object()["realizations"] = 1;
    Check(Call(request).at("std_error").is_null(), "One noisy trajectory cannot estimate a standard error");
    // A zero noise seed and a wide simulation seed must survive both entry points.
    auto circuit = std::make_shared<Circuits::Circuit<>>();
    circuit->AddOperation(std::make_shared<Circuits::XGate<>>(0));
    Eigen::Matrix2cd stay = Eigen::Matrix2cd::Identity(), jump = Eigen::Matrix2cd::Zero();
    stay(1, 1) = .8;
    jump(0, 1) = .6;
    noise::NoiseModel model;
    model.set_kraus_channel({0}, {stay, jump});
    model.set_readout_error(0, .1, .3);
    MaestroExecution::SimulatorConfig config;
    config.simulation_type = Simulators::SimulationType::kPathIntegral;
    config.fixed_backend = true;
    config.seed = (uint64_t{1} << 46) + 7;
    request["noise"].as_object()["seed"] = 0;
    request["execution"].as_object()["seed"] = *config.seed;
    request["noise"].as_object()["realizations"] = 71;
    const auto direct = MaestroExecution::NoisyStateProbability(circuit, {true}, model, 71, config, 0);
    const auto seeded = Call(request);
    Check(direct.std_error.has_value(), "C++ noisy probability omitted its standard error");
    Near(Real(seeded.at("probability")), direct.probability);
    Near(Real(seeded.at("std_error")), *direct.std_error);
    Check(direct.realizations_evaluated == 71 && std::string_view(direct.EstimateEvaluation()) == "trajectory_average",
          "Direct noisy probability did not report the evaluated trajectories");
    // Noisy probability follows circuit order even on chains whose
    // shot and expectation planners can reorder injected channels.
    for (const auto method : {Simulators::SimulationType::kMatrixProductState, Simulators::SimulationType::kMatrixProductOperator})
    {
        auto chain = config;
        chain.simulation_type = method;
        const auto probability = MaestroExecution::NoisyStateProbability(circuit, {true}, model, 1, chain, 0);
        Check(probability.policy.chain_order == Circuits::ChainOrder::kNone, "Noisy probability advertised unused chain scheduling");
    }
    auto embedded = request;
    embedded["circuit"] = j::object{{"format", "instructions"},
                                    {"num_qubits", 1},
                                    {"source", j::array{j::object{{"name", "x"}, {"qubits", j::array{0}}},
                                                        j::object{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", operators}}}}};
    embedded["noise"].as_object()["channels"] = j::array{readout};
    for (const auto *mode : {"combined", "pauli", "coherent"})
    {
        embedded["noise"].as_object()["mode"] = mode;
        const auto result = Call(embedded);
        Near(Real(result.at("probability")), direct.probability);
        Near(Real(result.at("std_error")), *direct.std_error);
    }
    for (const auto *mode : {"pauli", "coherent", "analytical", "invalid"})
    {
        auto selected = request;
        selected["noise"].as_object()["mode"] = mode;
        for (bool validate : {false, true})
            Call(selected, false, validate);
    }
    for (const auto layer : {MaestroExecution::NoiseLayer::kPauli, MaestroExecution::NoiseLayer::kCoherent})
    {
        bool rejected = false;
        try
        {
            MaestroExecution::NoisyStateProbability(circuit, {true}, model, 1, config, 0, layer);
        }
        catch (const std::invalid_argument &)
        {
            rejected = true;
        }
        Check(rejected, "A selected layer silently accepted incompatible external Kraus noise");
    }
    request["simulator"].as_object()["method"] = "stabilizer";
    Call(request, false, true);

    request = Request("noisy_prob", 1, "h q[0]; measure q[0]->c[0]; x q[0];", "path_integral");
    request["target_state"] = "1";
    Call(request, false, true);

    // A sparse register can retain bit 66 even when bits 0 through 65 are idle.
    request = Request("state_probability", 67, "x q[66];", "path_integral");
    request["target_state"] = std::string(66, '0') + "1";
    for (const char *operation : {"state_probability", "noisy_prob"})
    {
        request["operation"] = operation;
        Near(Real(Call(request).at("probability")), 1.);
    }
    request["target_state"] = "1" + std::string(66, '0');
    Near(Real(Call(request).at("probability")), 0.);
    request["target_state"] = std::string(67, '0');
    request["noise"] = j::object{{"channels", j::array{Channel("t1", {{"gamma", 1.}}, {66})}}};
    Near(Real(Call(request).at("probability")), 1.);
    for (const char *operation : {"state_probability", "noisy_prob"})
    {
        auto tooWide = Request(operation, 1025, "x q[1024];", "path_integral");
        tooWide["target_state"] = std::string(1025, '0');
        for (bool validate : {false, true})
            Check(Call(tooWide, false, validate).at("error").at("message").as_string().find("1024") != j::string::npos,
                  "A path integral scalar query did not report its register width limit");
    }
}

void TestBackendNoisyProbability()
{
    const j::array operators{j::array{1, 0, 0, .8}, j::array{0, .6, 0, 0}};
    const auto external = Channel("kraus", {{"operators", operators}});
    const auto readout = Channel("readout", {{"p_meas1_prep0", .1}, {"p_meas0_prep1", .3}});
    // X followed by damping leaves P(1)=.64. With asymmetric readout P(recorded 1)=.484.
    const auto check = [&](const char *backend, const char *method, bool ensemble) {
        auto request = Request("noisy_prob", 1, "x q[0];", method);
        request["simulator"].as_object()["backend"] = backend;
        request["target_state"] = "1";
        request["noise"] = j::object{{"channels", j::array{external, readout}}, {"seed", 31}, {"realizations", 512}};
        Call(request, true, true);
        const auto result = Call(request);
        const double probability = Real(result.at("probability")), error = Real(result.at("std_error"));
        Check(result.at("noise_realizations") == 512 && result.at("realizations_evaluated") == (ensemble ? 1 : 512),
              "Noisy probability reported the wrong number of evaluations");
        Check(result.at("execution_metadata").at("estimate_evaluation") == (ensemble ? "deterministic" : "trajectory_average"),
              "Noisy probability reported the wrong evaluation");
        if (ensemble)
        {
            Near(probability, .484);
            Near(error, 0.);
        }
        else
        {
            Check(std::abs(probability - .484) < 5 * error, "Noisy probability missed the ensemble mean");
            Near(error, std::sqrt((probability - .1) * (.7 - probability) / 511));
        }
    };
    check("qcsim", "statevector", false);
    check("qcsim", "matrix_product_state", false);
    check("composite_qcsim", "statevector", false);
    check("qcsim", "density_matrix", true);
    check("qcsim", "matrix_product_operator", true);
    check("qcsim", "pauli_propagator", true);
#ifndef NO_QISKIT_AER
    check("aer", "statevector", false);
    check("aer", "matrix_product_state", false);
    check("composite_aer", "statevector", false);
    check("aer", "density_matrix", true);
#endif
    auto propagator = Request("state_probability", 1, "x q[0];", "pauli_propagator");
    propagator["target_state"] = "1";
    propagator["noise"] = j::object{{"channels", j::array{Channel("t1", {{"gamma", .36}})}}};
    Near(Real(Call(propagator).at("probability")), .64);
    propagator["noise"].as_object()["evaluation"] = "trajectories";
    Call(propagator, false, true);

    for (const auto *operation : {"state_probability", "noisy_prob"})
    {
        auto wide = Request(operation, 67, "x q[66];", "matrix_product_state");
        wide["target_state"] = std::string(66, '0') + "1";
        Near(Real(Call(wide).at("probability")), 1.);
    }
#ifndef NO_QISKIT_AER
    for (const size_t width : {63, 64})
    {
        const auto last = width - 1;
        auto wide = Request("state_probability", width, "x q[" + std::to_string(last) + "];", "matrix_product_state");
        wide["simulator"].as_object()["backend"] = "aer";
        wide["target_state"] = std::string(last, '0') + "1";
        Near(Real(Call(wide).at("probability")), 1.);
        wide["operation"] = "noisy_prob";
        Near(Real(Call(wide).at("probability")), 1.);
        wide.erase("target_state");
        wide["basis_states"] = j::array{uint64_t{1} << last, 0};
        wide["operation"] = "probabilities";
        const auto selected = Call(wide).at("probabilities").as_array();
        Near(Real(selected[0]), 1.);
        Near(Real(selected[1]), 0.);
        wide.erase("basis_states");
        Call(wide, false, true);
    }
    auto tooWide = Request("noisy_prob", 65, "x q[64];", "matrix_product_state");
    tooWide["simulator"].as_object()["backend"] = "aer";
    tooWide["target_state"] = std::string(64, '0') + "1";
    Call(tooWide, false, true);
#endif
}

void TestNoisyProbabilityDelayOrder()
{
    const auto x = [](int q) { return j::object{{"name", "x"}, {"qubits", j::array{q}}}; };
    const auto measure = [](int q) { return j::object{{"name", "measure"}, {"qubits", j::array{q}}, {"clbits", j::array{q}}}; };
    const auto delay = [](int q) { return j::object{{"name", "delay"}, {"qubits", j::array{q}}, {"duration", 1.}}; };
    auto query = Request("noisy_prob", 2, "", "density_matrix");
    query["noise"] = j::object{{"channels", j::array{Channel("idle", {{"t1", 1.}, {"t2", 1.}}, {0, 1})}}};
    query["target_state"] = "11";
    query["circuit"] =
        j::object{{"format", "instructions"}, {"num_qubits", 2}, {"num_clbits", 2}, {"source", j::array{x(0), x(1), measure(0), delay(0), measure(1)}}};
    for (bool validate : {false, true})
    {
        const auto error = Call(query, false, validate).at("error").as_object();
        Check(error.at("code") == "invalid_input" && error.at("message").as_string().find("mid-circuit measurement on qubit 0") != j::string::npos,
              "Noisy probability accepted idle evolution after readout of the same wire");
    }
    // Moving the delay before readout, or delaying the other wire after
    // readout, applies one T1 of relaxation to exactly one excited qubit.
    for (const auto &source : {j::array{x(0), x(1), delay(0), measure(0), measure(1)}, j::array{x(0), x(1), measure(0), delay(1), measure(1)}})
    {
        query["circuit"].as_object()["source"] = source;
        Call(query, true, true);
        Near(Real(Call(query).at("probability")), std::exp(-1.));
    }
}

void TestSingleNoisyState()
{
    const auto damping = Channel("kraus", {{"operators", j::array{j::array{1, 0, 0, .8}, j::array{0, .6, 0, 0}}}});
    auto request = Request("state_probability", 1, "x q[0];", "matrix_product_state");
    request["target_state"] = "1";
    request["noise"] = j::object{{"channels", j::array{damping}}, {"seed", 51}, {"realizations", 1}};
    Call(request, false, true); // A one-branch result requires explicit trajectory evaluation.
    request["noise"].as_object()["evaluation"] = "trajectories";
    Call(request, true, true);
    size_t kept = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed)
    {
        request["execution"].as_object()["seed"] = seed;
        const auto result = Call(request);
        const double p = Real(result.at("probability"));
        Check(p < 1e-12 || p > 1. - 1e-12, "A sampled state averaged its Kraus branches");
        kept += p > .5;
        const auto &metadata = result.at("execution_metadata").as_object();
        Check(metadata.at("stochastic_execution").as_bool() && metadata.at("estimate_evaluation") == "single_trajectory" &&
                  result.at("noise").at("realizations") == 1,
              "A sampled state omitted its trajectory metadata");
        auto other = request;
        other["operation"] = "noisy_prob";
        Near(Real(Call(other).at("probability")), p);
        other.erase("target_state");
        other["operation"] = "probabilities";
        Near(Real(Call(other).at("probabilities").at(1)), p);
        other["operation"] = "amplitudes";
        other["basis_states"] = j::array{1};
        const auto a = Call(other).at("amplitudes").at(0).as_array();
        Near(std::pow(Real(a[0]), 2) + std::pow(Real(a[1]), 2), p);
    }
    Check(kept > 0 && kept < 20, "Noisy single-state queries reused a Kraus draw across seeds");
    request["noise"].as_object()["realizations"] = 2;
    Call(request, false, true);
    request["noise"].as_object()["realizations"] = 1;
    request["noise"].as_object()["channels"].as_array().emplace_back(Channel("readout", {{"probability", .1}}));
    Call(request, false, true);
}

void TestPauliMeasurementFeedback()
{
    auto request = Request("execute", 2, "", "pauli_propagator");
    // Measure a random bit, copy the recorded value to q1 by classical control,
    // then invert and remeasure q0. Valid records are (b, b, !b).
    const j::array ops{j::object{{"name", "h"}, {"qubits", j::array{0}}}, j::object{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{0}}},
                       j::object{{"name", "x"}, {"qubits", j::array{1}}, {"conditional_reg", j::array{0}}}, j::object{{"name", "x"}, {"qubits", j::array{0}}},
                       j::object{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{2, 1}}}};
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 2}, {"num_clbits", 3}, {"source", ops}};
    request["execution"] = j::object{{"shots", 256}, {"seed", 4}};
    for (const auto *order : {"auto", "written"})
    {
        request["simulator"].as_object()["options"] = j::object{{"measurement_order", order}, {"pp_max_pauli_weight", 2}, {"pp_coefficient_threshold", .01}};
        const auto counts = Call(request).at("counts").as_object();
        Check(counts.size() == 2 && counts.at("001").to_number<size_t>() + counts.at("110").to_number<size_t>() == 256,
              "Pauli execution lost measurement feedback or a repeated wire write");
    }
    request["simulator"].as_object().at("options").as_object()["measurement_order"] = "unknown";
    Call(request, false, true);
}

void TestEntangledChainReadout()
{
    const j::object bell{{"format", "instructions"},
                         {"num_qubits", 6},
                         {"num_clbits", 6},
                         {"source", j::array{j::object{{"name", "h"}, {"qubits", j::array{0}}}, j::object{{"name", "cx"}, {"qubits", j::array{0, 1}}}}}};
    const j::array wires{0, 1, 2, 3, 4, 5}, rest{1, 2, 3, 4, 5};
    const auto check = [&](const char *backend, const char *method, std::string_view operation, const j::object &options) {
        const bool measured = operation == "measure";
        j::object first{{"name", std::string(operation)}, {"qubits", j::array{0}}};
        if (measured)
            first["clbits"] = j::array{0};
        else if (operation == "kraus")
        {
            const double keep = std::sqrt(.4), decay = std::sqrt(.6);
            first["operators"] = j::array{j::array{1, 0, 0, keep}, j::array{0, decay, 0, 0}};
        }
        // Qubit 0 is entangled with 1. The rest of the chain copies the Bell
        // bit after the measurement, damping or reset on 0. Even when these
        // gates are prepared first, the state needs only rank two (four for MPO).
        j::array suffix{first};
        for (size_t q = 1; q < 5; ++q)
            suffix.push_back(j::object{{"name", "cx"}, {"qubits", j::array{q, q + 1}}});
        const auto &read = measured ? rest : wires;
        suffix.push_back(j::object{{"name", "measure"}, {"qubits", read}, {"clbits", read}});
        std::map<std::string, double> expected{{"000000", .5}};
        if (measured)
            expected["111111"] = .5;
        else if (operation == "reset")
            expected["011111"] = .5;
        else
        {
            expected["111111"] = .2;
            expected["011111"] = .3;
        }
        for (bool checkpoint : {false, true})
        {
            auto request = Request(checkpoint ? "checkpoint_batch" : "execute", 6, "", method);
            auto &sim = request["simulator"].as_object();
            sim["backend"] = backend;
            sim["options"] = options;
            auto circuit = bell;
            if (checkpoint)
            {
                auto tail = bell;
                tail["source"] = suffix;
                request["suffixes"] = j::array{tail};
            }
            else
                for (const auto &op : suffix)
                    circuit.at("source").as_array().push_back(op);
            request["circuit"] = circuit;
            auto &execution = request["execution"].as_object();
            execution["shots"] = 512;
            execution["seed"] = 37;
            for (bool rows : {false, true})
            {
                if (rows && checkpoint)
                    break; // checkpoint_batch exposes suffix counts
                if (rows)
                    execution["return_samples"] = true;
                const auto output = Call(request);
                const auto &result = checkpoint ? output.at("results").as_array()[0].as_object() : output;
                std::map<std::string, size_t> counts;
                if (rows)
                {
                    if (measured)
                        Check(result.at("execution_metadata").at("sampling_strategy") == "terminal_v1", "An entangled terminal readout replayed shots");
                    for (const auto &row : result.at("samples").as_array())
                        ++counts[std::string(row.as_string())];
                }
                else
                    for (const auto &entry : result.at("counts").as_object())
                        counts[std::string(entry.key())] = entry.value().to_number<size_t>();
                Check(counts.size() == expected.size(), "Entangled chain lost a branch or produced an impossible bit string");
                for (const auto &[bits, probability] : expected)
                    Check(std::abs(static_cast<double>(counts.at(bits)) / 512 - probability) < .10, "Entangled readout failed its joint probability");
                if (!checkpoint && std::string_view(method) == "matrix_product_state")
                {
                    const auto key = rows ? "samples" : "counts";
                    Check(Call(request).at(key) == result.at(key), "An entangled MPS readout failed seeded replay");
                }
            }
        }
    };
    for (const char *backend : {"qcsim"
#ifndef NO_QISKIT_AER
                                ,
                                "aer"
#endif
         })
        for (const auto &options : {j::object{{"max_bond_dimension", 2}}, j::object{{"singular_value_threshold", 1e-10}}})
        {
            check(backend, "matrix_product_state", "measure", options);
            check(backend, "matrix_product_state", "kraus", options);
        }
    check("qcsim", "matrix_product_state", "reset", {{"max_bond_dimension", 2}});
    check("qcsim", "matrix_product_operator", "measure", {{"max_bond_dimension", 4}});

    // The earlier classical bit controls q2 and the later X on q0 changes its
    // second read. Both dependencies must survive preparation and shot replay.
    auto feedback = Request("execute", 3,
                            "h q[0]; cx q[0],q[1]; measure q[0] -> c[0]; if(c==1) x q[2]; x q[0]; "
                            "measure q[1] -> c[1]; measure q[2] -> c[2]; measure q[0] -> c[3];",
                            "matrix_product_state", 4);
    feedback["simulator"].as_object()["options"] = j::object{{"singular_value_threshold", 1e-10}};
    feedback["execution"].as_object()["shots"] = 512;
    const auto counts = Call(feedback).at("counts").as_object();
    Check(counts.size() == 2 && counts.contains("0001") && counts.contains("1110") && std::abs(Real(counts.at("1110")) / 512 - .5) < .10,
          "Chain scheduling changed a classical control or reused a qubit before it was measured");
}

// Model channels and explicit instructions follow the same Kraus trajectory rules.
void TestSampledChannelRequests()
{
    const auto approximated = [](const j::object &result, const char *name) {
        const auto &list = result.at("noise").at("approximations").as_array();
        return std::find(list.begin(), list.end(), j::value(name)) != list.end();
    };
    const double keep = std::sqrt(0.7), decay = std::sqrt(0.3);
    const j::array damp{j::array{1, 0, 0, keep}, j::array{0, decay, 0, 0}};

    // A model, against the density matrix.
    const j::array model{Channel("thermal_relaxation", {{"duration", 0.3}, {"t1", 1.0}, {"t2", 1.6}, {"excited_population", 0.1}}, {0}),
                         Channel("generalized_amplitude_damping", {{"gamma", 0.15}, {"excited_population", 0.2}}, {1}), Channel("t1", {{"gamma", 0.1}}, {2}),
                         Channel("kraus", {{"operators", damp}}, {1}), Channel("depolarizing", {{"probability", 0.02}}, {0, 1, 2})};
    const j::array observables{"XII", "ZZI", "IZZ", "IIZ", "XXI", "ZIZ"};
    const auto estimate = [&](const char *method, size_t realizations) {
        auto request = Request("estimate", 3, "h q[0]; cx q[0],q[1]; ry(0.8) q[2]; cx q[1],q[2]; h q[1];", method);
        request["observables"] = observables;
        request["noise"] = j::object{{"seed", 29}, {"channels", model}};
        if (realizations)
            request["noise"].as_object()["realizations"] = realizations;
        return request;
    };
    const auto exact = Call(estimate("density_matrix", 0));
    Check(exact.at("noise").at("evaluation") == "exact_channels", "The reference did not apply its channels exactly");
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        Check(Call(estimate(method, 2000), true, true).at("valid").as_bool(), "A sampled model did not validate");
        const auto result = Call(estimate(method, 2000));
        Check(result.at("noise").at("evaluation") == "trajectories" && !approximated(result, "thermal_T2_clamped_to_T1") &&
                  !approximated(result, "sampled_T1_reset") && approximated(result, "finite_noise_realizations"),
              "Channels sampled from the state were reported as approximated");
        for (size_t i = 0; i < observables.size(); ++i)
            Check(std::abs(Real(result.at("expectation_values").at(i)) - Real(exact.at("expectation_values").at(i))) < 0.1,
                  "Sampled channels do not average to the density matrix");
        SameExpectations(result, Call(estimate(method, 2000)));
    }

    // Counts of that model. The backend draws all the noise as each shot runs,
    // so the shots share one circuit, built once, and each is a realization of
    // its own whatever number was asked for. Both count paths, against the
    // density matrix: the probability of each bit, and of the first two agreeing.
    const auto counted = [&](const char *method, bool reduction, uint64_t seed, uint64_t noiseSeed, j::value realizations) {
        auto request = Request("execute", 3, "h q[0]; cx q[0],q[1]; ry(0.8) q[2]; cx q[1],q[2]; h q[1]; measure q->c;", method);
        request["execution"].as_object()["shots"] = 8192;
        request["execution"].as_object()["seed"] = seed;
        request["noise"] = j::object{{"seed", noiseSeed}, {"channels", model}};
        if (!realizations.is_null())
            request["noise"].as_object()["realizations"] = realizations;
        if (reduction)
            request["simulator"].as_object()["options"] = j::object{{"enable_sampling_reduction", true}};
        return Call(request);
    };
    const auto marginals = [](const j::object &result) {
        std::array<double, 4> sums{};
        double shots = 0;
        for (const auto &entry : result.at("counts").as_object())
        {
            const std::string bits(entry.key());
            const double count = Real(entry.value());
            shots += count;
            for (size_t bit = 0; bit < 3; ++bit)
                sums[bit] += bits[bit] == '1' ? count : 0.0;
            sums[3] += bits[0] == bits[1] ? count : 0.0;
        }
        for (double &value : sums)
            value /= shots;
        return sums;
    };
    const auto exactCounts = marginals(counted("density_matrix", false, 123, 29, nullptr));
    for (const char *method : {"statevector", "matrix_product_state"})
        for (const bool reduction : {false, true})
        {
            const auto result = counted(method, reduction, 123, 29, nullptr);
            Check(result.at("noise").at("realizations").to_number<size_t>() == 8192 && result.at("noise").at("evaluation") == "trajectories",
                  "A count request that draws its noise as it runs did not report one realization per shot");
            const auto sampled = marginals(result);
            for (size_t i = 0; i < sampled.size(); ++i)
                Check(std::abs(sampled[i] - exactCounts[i]) < 0.03, "Counts drawn as the circuit runs do not follow the density matrix");
            // The number asked for changes nothing; either seed changes the draws.
            Check(result.at("counts") == counted(method, reduction, 123, 29, nullptr).at("counts"), "Seeded run-time noise is not reproducible");
            Check(result.at("counts") == counted(method, reduction, 123, 29, 7).at("counts"), "The realization count changed noise drawn per shot");
            Check(result.at("counts") != counted(method, reduction, 123, 30, nullptr).at("counts"), "The noise seed does not reach noise drawn per shot");
            Check(result.at("counts") != counted(method, reduction, 124, 29, nullptr).at("counts"), "The seed does not reach noise drawn per shot");
        }
    // A Kraus instruction: amplitude damping of qubit 0 in |11>. Each shot
    // draws its branch, with or without a noise block.
    const j::object damping{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", damp}};
    const j::object measure{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{0, 1}}};
    const j::array prepare{j::object{{"name", "x"}, {"qubits", j::array{0}}}, j::object{{"name", "cx"}, {"qubits", j::array{0, 1}}}};
    const auto circuit = [&](j::array source) {
        return j::object{{"format", "instructions"}, {"num_qubits", 2}, {"num_clbits", 2}, {"source", std::move(source)}};
    };
    const auto damped = [&](const j::value &counts) {
        const auto &outcomes = counts.as_object();
        return outcomes.size() == 2 && outcomes.contains("11") && outcomes.contains("01") && std::abs(Real(outcomes.at("11")) / 4096 - 0.7) < 0.04;
    };
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        auto request = Request("execute", 2, "", method);
        request["circuit"] = circuit({prepare[0], prepare[1], damping, measure});
        request["execution"].as_object()["shots"] = 4096;
        auto result = Call(request);
        Check(damped(result.at("counts")), "A Kraus instruction was not drawn per shot");
        Check(result.at("counts") == Call(request).at("counts"), "Seeded shots of a sampled Kraus instruction are not reproducible");
        // One realization of an empty model: the instruction is still drawn per shot.
        request["noise"] = j::object{{"seed", 5}, {"realizations", 1}, {"channels", j::array{}}};
        result = Call(request);
        Check(damped(result.at("counts")), "One noise realization froze a Kraus instruction");

        auto mean = Request("estimate", 2, "", method);
        mean["circuit"] = circuit({prepare[0], prepare[1], damping});
        mean["observables"] = j::array{"ZI", "IZ"};
        mean["noise"] = j::object{{"seed", 5}, {"realizations", 2000}, {"channels", j::array{}}};
        result = Call(mean);
        Check(std::abs(Real(result.at("expectation_values").at(0)) + 0.4) < 0.1 && std::abs(Real(result.at("expectation_values").at(1)) + 1.0) < 1e-9,
              "A sampled Kraus instruction gave the wrong expectation values");
        // An explicit trajectory request still samples each branch on both backends.
        mean["noise"].as_object()["evaluation"] = "trajectories";
        const auto trajectories = Call(mean);
        Check(trajectories.at("noise").at("evaluation") == "trajectories" && Real(trajectories.at("realization_standard_errors").at(0)) > 0.,
              "The requested Kraus trajectory estimate was averaged analytically");
        // The dense statevector can instead average a terminal instruction on
        // the observable in a plain estimate. MPS keeps its sampled branches.
        mean.erase("noise");
        result = Call(mean);
        const bool sampled = std::string_view(method) != "statevector";
        Check(result.at("execution_metadata").at("stochastic_execution").as_bool() == sampled &&
                  std::abs(Real(result.at("expectation_values").at(0)) + 0.4) < (sampled ? 0.35 : 1e-12),
              "A plain estimate did not average the branches of a Kraus instruction");
        if (!sampled)
        {
            Check(result.at("execution_metadata").at("configured_options").at("terminal_channel_policy") == "auto",
                  "Missing automatic terminal policy in estimate metadata");
            mean["simulator"].as_object()["options"] = j::object{{"terminal_channel_policy", "trajectories"}};
            const auto plain = Call(mean);
            Check(plain.at("execution_metadata").at("measurement_trajectories") == 100 && Real(plain.at("realization_standard_errors").at(0)) > 0.,
                  "A plain request ignored the terminal-channel opt-out");
            mean["noise"] = j::object{{"seed", 5}, {"realizations", 2000}, {"channels", j::array{}}};
            const auto forced = Call(mean);
            Check(forced.at("expectation_values") == trajectories.at("expectation_values") &&
                      forced.at("realization_standard_errors") == trajectories.at("realization_standard_errors"),
                  "The simulator option and noise.evaluation selected different trajectory schedules");
            mean["simulator"].as_object().at("options").as_object()["terminal_channel_policy"] = "sometimes";
            Call(mean, false, true);
        }

        // In a checkpoint suffix, after a saved prefix.
        auto saved = Request("checkpoint_batch", 2, "x q[0]; cx q[0],q[1];", method);
        saved["execution"].as_object()["shots"] = 4096;
        saved["suffixes"] = j::array{circuit({damping, measure})};
        result = Call(saved);
        Check(damped(result.at("results").at(0).at("counts")), "A checkpoint suffix froze a Kraus instruction");
        if (std::string_view(method) == "statevector")
        {
            Check(result.at("results").at(0).at("sampling_strategy") == "terminal_v1", "Checkpoint replayed terminal damping on the saved |11> state");
            saved["suffixes"].as_array().emplace_back(circuit({measure}));
            result = Call(saved);
            Check(Real(result.at("results").at(1).at("counts").at("11")) == 4096, "A sampled terminal channel overwrote the saved prefix");

            saved["simulator"].as_object()["options"] = j::object{{"measurement_order", "written"}};
            saved["suffixes"] = j::array{circuit({damping, measure}), circuit({damping, j::object{{"name", "x"}, {"qubits", j::array{1}}}, measure})};
            result = Call(saved);
            const auto &tails = result.at("results").as_array();
            Check(tails[0].at("sampling_strategy") == "terminal_v1" && damped(tails[0].at("counts")), "Written order replayed terminal damping");
            const auto &flipped = tails[1].at("counts").as_object();
            Check(tails[1].at("sampling_strategy") == "trajectory_v1" && flipped.size() == 2 && flipped.contains("00") &&
                      std::abs(Real(flipped.at("10")) / 4096 - 0.7) < .04,
                  "Written order moved damping past a gate on another wire");

            saved["simulator"].as_object().at("options").as_object()["terminal_channel_policy"] = "trajectories";
            result = Call(saved);
            Check(result.at("results").at(0).at("sampling_strategy") == "trajectory_v1" && damped(result.at("results").at(0).at("counts")),
                  "Checkpoint counts did not honor explicit trajectory sampling");
        }
    }
    // A method that neither holds nor samples channels has no form for it.
    for (const char *method : {"tensor_network", "extended_stabilizer"})
    {
        auto request = Request("execute", 2, "", method);
        request["circuit"] = circuit({prepare[0], prepare[1], damping, measure});
        Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "A Kraus instruction ran without a noise block");
        request["noise"] = j::object{{"seed", 5}, {"channels", j::array{}}};
        Check(Call(request, false, true).at("error").at("code") == "unsupported_capability",
              "A Kraus instruction that needs the state was accepted by a method that cannot sample it");
    }
    // A query of one state runs the circuit once: it returns the state of one
    // branch, which the seed selects and the metadata reports, as Python's
    // get_statevector and get_probabilities do. |11> stays (index 3) with
    // probability 0.7 and decays to qubit 0 in |0> (index 2) otherwise.
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        auto request = Request("probabilities", 2, "", method);
        request["circuit"] = circuit({prepare[0], prepare[1], damping});
        size_t kept = 0;
        for (uint64_t seed = 1; seed <= 60; ++seed)
        {
            request["execution"].as_object()["seed"] = seed;
            const auto result = Call(request);
            const double stay = Real(result.at("probabilities").at(3)), decayed = Real(result.at("probabilities").at(2));
            Check(std::abs(stay + decayed - 1) < 1e-9 && (stay > 1 - 1e-9 || decayed > 1 - 1e-9),
                  "A state query did not return one branch of a Kraus instruction");
            Check(result.at("execution_metadata").at("stochastic_execution").as_bool(), "A state query of one branch does not say so");
            if (seed <= 3)
                Check(result.at("probabilities") == Call(request).at("probabilities"), "A seeded state query is not reproducible");
            kept += stay > 0.5;
        }
        Check(kept > 29 && kept < 55, "The branches of a state query do not follow the channel");
        request["operation"] = "state_probability";
        request["target_state"] = "11";
        const double one = Real(Call(request).at("probability"));
        Check(one < 1e-9 || one > 1 - 1e-9, "state_probability did not read one branch");
    }
    // On the density matrix the same query is the ensemble, and no branch is reported.
    {
        auto request = Request("probabilities", 2, "", "density_matrix");
        request["circuit"] = circuit({prepare[0], prepare[1], damping});
        const auto result = Call(request);
        Near(Real(result.at("probabilities").at(3)), 0.7);
        Check(!result.at("execution_metadata").as_object().contains("stochastic_execution"), "An exact state query reported a branch");
    }
    // A candidate list that holds channels in one of its backends runs the
    // circuit there, as Python's execute does: the network tries its
    // candidates in turn. A noise block has to know before it selects.
    {
        auto request = Request("execute", 2, "", "statevector");
        request["circuit"] = circuit({prepare[0], prepare[1], damping, measure});
        request["execution"].as_object()["shots"] = 4096;
        // In either order: a backend that holds no channels and comes first
        // yields before it is accepted. Running the circuit's start does not
        // tell, since a channel that is drawn is left to the shots.
        const j::object holds{{"backend", "qcsim"}, {"method", "statevector"}};
        for (const char *other : {"stabilizer", "tensor_network", "extended_stabilizer"})
            for (const bool first : {false, true})
            {
                const j::object none{{"backend", "qcsim"}, {"method", other}};
                request["simulator"] = j::object{{"selection", "automatic"}, {"candidates", first ? j::array{none, holds} : j::array{holds, none}}};
                request.erase("noise");
                const auto result = Call(request);
                Check(damped(result.at("counts")) && result.at("execution_metadata").at("method") == "statevector",
                      "A candidate list did not run channel instructions on the backend that holds them");
            }
        // An estimate selects the same way: the density matrix listed second applies the channel exactly.
        auto estimate = Request("estimate", 2, "", "statevector");
        estimate["circuit"] = circuit({prepare[0], prepare[1], damping});
        estimate["observables"] = j::array{"ZI", "IZ"};
        estimate["simulator"] = j::object{{"selection", "automatic"},
                                          {"candidates", j::array{j::object{{"backend", "qcsim"}, {"method", "tensor_network"}},
                                                                  j::object{{"backend", "qcsim"}, {"method", "density_matrix"}}}}};
        const auto estimated = Call(estimate);
        Check(std::abs(Real(estimated.at("expectation_values").at(0)) + 0.4) < 1e-9 && std::abs(Real(estimated.at("expectation_values").at(1)) + 1.0) < 1e-9 &&
                  estimated.at("execution_metadata").at("method") == "density_matrix",
              "An estimate did not run channel instructions on the candidate that holds them");
        request["simulator"] = j::object{
            {"selection", "automatic"},
            {"candidates", j::array{j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}, j::object{{"backend", "qcsim"}, {"method", "tensor_network"}}}}};
        Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "Candidates that hold no channels accepted a Kraus instruction");
    }
    // A method that neither holds nor samples channels still refuses the query.
    {
        auto request = Request("probabilities", 2, "", "tensor_network");
        request["circuit"] = circuit({prepare[0], prepare[1], damping});
        Check(Call(request, false, true).at("error").at("code") == "unsupported_capability", "A state query ran a Kraus instruction it cannot hold");
    }

    // The structured form of a channel instruction: factors applied in order
    // and kept apart, each on its positions among the instruction's qubits
    // (Python's QuantumChannel constructors composed with then()).
    const j::object hadamard{{"name", "h"}, {"qubits", j::array{0}}};
    const j::object entangle{{"name", "cx"}, {"qubits", j::array{0, 1}}};
    const j::object depolarize{{"kind", "depolarizing"}, {"probability", 0.1}};
    const j::object relax{{"kind", "thermal_relaxation"}, {"qubits", j::array{0}}, {"duration", 0.3}, {"t1", 1.0}, {"t2", 1.6}, {"excited_population", 0.1}};
    const j::object structured{{"name", "channel"},
                               {"qubits", j::array{0, 1}},
                               {"factors", j::array{depolarize, j::object{{"kind", "amplitude_damping"}, {"qubits", j::array{1}}, {"gamma", 0.3}}, relax}}};
    const auto values = [&](const char *method, j::array source, size_t realizations) {
        auto request = Request("estimate", 2, "", method);
        request["circuit"] = circuit(std::move(source));
        request["observables"] = j::array{"ZI", "IZ", "XX", "ZZ", "YY"};
        if (realizations)
            request["noise"] = j::object{{"seed", 9}, {"realizations", realizations}, {"channels", j::array{}}};
        return Call(request);
    };
    {
        // On the density matrix it is the product of its factors, given one by one.
        auto relaxAlone = relax;
        relaxAlone.erase("qubits");
        const auto whole = values("density_matrix", {hadamard, entangle, structured}, 0);
        const auto parts = values("density_matrix",
                                  {hadamard, entangle, j::object{{"name", "channel"}, {"qubits", j::array{0, 1}}, {"factors", j::array{depolarize}}},
                                   j::object{{"name", "kraus"}, {"qubits", j::array{1}}, {"operators", damp}},
                                   j::object{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{relaxAlone}}}},
                                  0);
        SameExpectations(whole, parts);
        Check(std::abs(Real(whole.at("expectation_values").at(3)) - 1) > 0.1, "The structured channel did nothing");
        // The statevector and the matrix product state sample it from their state.
        for (const char *method : {"statevector", "matrix_product_state"})
        {
            const auto sampled = values(method, {hadamard, entangle, structured}, 3000);
            for (size_t i = 0; i < 5; ++i)
                Check(std::abs(Real(sampled.at("expectation_values").at(i)) - Real(whole.at("expectation_values").at(i))) < 0.1,
                      "A structured channel sampled from the state does not average to the density matrix");
        }
        // Positions [1, 0] exchange the qubits of a factor: damping of the
        // factor's first qubit, on the instruction's second.
        const j::array pairDamp{j::array{1, 0, 0, 0, 0, keep, 0, 0, 0, 0, 1, 0, 0, 0, 0, keep},
                                j::array{0, decay, 0, 0, 0, 0, 0, 0, 0, 0, 0, decay, 0, 0, 0, 0}};
        const auto exchanged = values("density_matrix",
                                      {hadamard, entangle,
                                       j::object{{"name", "channel"},
                                                 {"qubits", j::array{0, 1}},
                                                 {"factors", j::array{j::object{{"kind", "kraus"}, {"qubits", j::array{1, 0}}, {"operators", pairDamp}}}}}},
                                      0);
        SameExpectations(exchanged,
                         values("density_matrix", {hadamard, entangle, j::object{{"name", "kraus"}, {"qubits", j::array{1}}, {"operators", damp}}}, 0));
    }
    {
        // A factor keeps what a flat Kraus list loses: relaxation with T2 <= T1
        // can be drawn into resets by a method that holds no channels.
        const j::object flip{{"name", "x"}, {"qubits", j::array{0}}};
        const j::object slow{{"kind", "thermal_relaxation"}, {"duration", 0.3}, {"t1", 1.0}, {"t2", 0.8}};
        const auto drawn = [&](j::object instruction) {
            auto request = Request("estimate", 1, "", "tensor_network");
            request["circuit"] =
                j::object{{"format", "instructions"}, {"num_qubits", 1}, {"num_clbits", 1}, {"source", j::array{flip, std::move(instruction)}}};
            request["observables"] = j::array{"Z"};
            request["noise"] = j::object{{"seed", 4}, {"realizations", 3000}, {"channels", j::array{}}};
            return request;
        };
        const auto result = Call(drawn(j::object{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{slow}}}));
        Check(std::abs(Real(result.at("expectation_values").at(0)) - (1 - 2 * std::exp(-0.3))) < 0.08, "Relaxation drawn from a channel factor is wrong");
        Check(Call(drawn(damping), false, true).at("error").at("code") == "unsupported_capability",
              "A flat Kraus list was drawn by a method that holds no channels");
    }
    {
        // A damping of zero has one branch, the identity: the instruction is a gate, and a statevector evolves the
        // circuit once for all its shots, as with a mixture of one unitary (TestDeterministicChannelInstructions).
        const j::object flip{{"name", "x"}, {"qubits", j::array{0}}};
        const auto counted = [&](const char *method, j::object factor) {
            auto request = Request("execute", 1, "", method);
            const j::object channel{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{std::move(factor)}}};
            const j::object read{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{0}}};
            request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"num_clbits", 1}, {"source", j::array{flip, channel, read}}};
            request["execution"].as_object()["shots"] = 200;
            request["noise"] = j::object{{"seed", 5}, {"realizations", 1}, {"channels", j::array{}}};
            return Call(request);
        };
        const j::object still{{"kind", "amplitude_damping"}, {"gamma", 0.0}};
        const j::object stillWarm{{"kind", "generalized_amplitude_damping"}, {"gamma", 0.0}, {"excited_population", 0.3}};
        for (const char *method : {"statevector", "matrix_product_state"})
        {
            for (const auto &factor : {still, stillWarm})
            {
                const auto result = counted(method, factor);
                Check(result.at("counts") == j::object{{"1", 200}}, "A damping of zero changed the state");
                Check(result.at("noise").at("realizations") == 1, "A damping of zero made every shot a realization");
            }
            Check(counted(method, j::object{{"kind", "amplitude_damping"}, {"gamma", 0.3}}).at("noise").at("realizations") == 200,
                  "A damping that is drawn no longer makes every shot a realization");
        }
    }
    {
        // Malformed factors are input errors.
        const auto malformed = [&](j::array qubits, j::value factors) {
            auto request = Request("estimate", 2, "", "density_matrix");
            request["circuit"] = circuit({j::object{{"name", "channel"}, {"qubits", std::move(qubits)}, {"factors", std::move(factors)}}});
            request["observables"] = j::array{"ZI"};
            return Call(request, false, true).at("error").at("code") == "invalid_input";
        };
        Check(malformed({0, 1}, j::array{}), "A channel without factors was accepted");
        Check(malformed({0}, j::array{j::object{{"kind", "squeezing"}, {"gamma", 0.1}}}), "An unknown factor kind was accepted");
        Check(malformed({0, 1}, j::array{j::object{{"kind", "amplitude_damping"}, {"gamma", 0.1}}}), "A one-qubit factor without a position was accepted");
        Check(malformed({0, 1}, j::array{j::object{{"kind", "amplitude_damping"}, {"qubits", j::array{2}}, {"gamma", 0.1}}}),
              "A factor position outside the instruction was accepted");
        Check(malformed({0, 1}, j::array{j::object{{"kind", "kraus"}, {"qubits", j::array{1, 1}}, {"operators", j::array{}}}}),
              "A repeated factor position was accepted");
        Check(malformed({0}, j::array{j::object{{"kind", "amplitude_damping"}, {"gamma", 1.5}}}), "A damping probability above one was accepted");
        Check(malformed({0}, j::array{j::object{{"kind", "pauli"}, {"probabilities", j::array{0.5, 0.2}}}}), "Two Pauli probabilities were accepted");
        Check(malformed({0}, j::array{j::object{{"kind", "kraus"}, {"operators", j::array{j::array{1, 0, 0, 0.5}}}}}),
              "Kraus operators that are no channel were accepted");
    }

    // noisy_fidelity takes channel instructions as noise the ideal circuit does
    // not have, as Python's noisy_fidelity does.
    {
        const auto fidelityOf = [&](const char *method, size_t realizations) {
            auto request = Request("noisy_fidelity", 2, "", method);
            request["circuit"] = circuit({hadamard, entangle, structured});
            request["noise"] = j::object{{"seed", 31}, {"channels", j::array{}}};
            if (realizations)
                request["noise"].as_object()["realizations"] = realizations;
            return Real(Call(request).at("fidelity"));
        };
        const double exactFidelity = fidelityOf("density_matrix", 0);
        Check(exactFidelity > 0.5 && exactFidelity < 0.95, "Channel instructions left the fidelity alone");
        for (const char *method : {"statevector", "matrix_product_state"})
            Check(std::abs(fidelityOf(method, 3000) - exactFidelity) < 0.05, "Channel instructions sampled in noisy_fidelity give the wrong fidelity");

        // A reset before any other operation on its qubit only prepares it, as
        // in Python's noisy_fidelity: the fidelity is the same with and without
        // it. A reset after a gate on its qubit has no unitary ideal.
        const j::object reset{{"name", "reset"}, {"qubits", j::array{1}}};
        const auto prepared = [&](const char *method, j::array source, size_t realizations, bool success) {
            auto request = Request("noisy_fidelity", 2, "", method);
            request["circuit"] = circuit(std::move(source));
            request["noise"] = j::object{{"seed", 31}, {"channels", j::array{}}};
            if (realizations)
                request["noise"].as_object()["realizations"] = realizations;
            return Call(request, success, !success);
        };
        Near(Real(prepared("density_matrix", {hadamard, reset, entangle, structured}, 0, true).at("fidelity")), exactFidelity);
        for (const char *method : {"statevector", "matrix_product_state"})
            Check(std::abs(Real(prepared(method, {hadamard, reset, entangle, structured}, 3000, true).at("fidelity")) - exactFidelity) < 0.05,
                  "A leading reset changed the fidelity of sampled channel instructions");
        for (const char *method : {"density_matrix", "statevector"})
            Check(prepared(method, {hadamard, entangle, reset, structured}, 0, false).at("error").at("code") == "unsupported_capability",
                  "noisy_fidelity accepted a reset after a gate on its qubit");
    }

    // An estimate whose model the backend draws entirely as it runs: one
    // circuit for every realization, so the noise seed joins the execution
    // seed, as in the count requests above and in Python.
    {
        const j::array drawnAsRun{Channel("thermal_relaxation", {{"duration", 0.3}, {"t1", 1.0}, {"t2", 1.6}, {"excited_population", 0.1}}, {0}),
                                  Channel("generalized_amplitude_damping", {{"gamma", 0.15}, {"excited_population", 0.2}}, {1})};
        const auto run = [&](const char *method, uint64_t noiseSeed, size_t realizations) {
            auto request = Request("estimate", 2, "h q[0]; cx q[0],q[1]; ry(0.8) q[1];", method);
            request["observables"] = j::array{"ZI", "IZ", "XX"};
            request["noise"] = j::object{{"seed", noiseSeed}, {"channels", drawnAsRun}};
            if (realizations)
                request["noise"].as_object()["realizations"] = realizations;
            return Call(request);
        };
        const auto exactValues = run("density_matrix", 29, 0);
        for (const char *method : {"statevector", "matrix_product_state"})
        {
            const auto first = run(method, 29, 2000);
            for (size_t i = 0; i < 3; ++i)
                Check(std::abs(Real(first.at("expectation_values").at(i)) - Real(exactValues.at("expectation_values").at(i))) < 0.1,
                      "An estimate that draws its noise as it runs does not average to the density matrix");
            SameExpectations(first, run(method, 29, 2000));
            Check(first.at("expectation_values") != run(method, 30, 2000).at("expectation_values"),
                  "The noise seed does not reach an estimate that draws its noise as it runs");
        }
    }

    // The fidelity to the ideal state, with relaxation that dephases more
    // slowly than it decays: the clamp would lose a tenth of it.
    const auto fidelity = [&](const char *method, size_t realizations, double t2 = 1.8) {
        auto request = Request("noisy_fidelity", 2, "h q[0]; cx q[0],q[1];", method);
        request["noise"] = j::object{{"seed", 31},
                                     {"channels", j::array{Channel("thermal_relaxation", {{"duration", 0.3}, {"t1", 1.0}, {"t2", t2}}, {0, 1}),
                                                           Channel("thermal_relaxation_2q", {{"duration", 0.4}, {"t1", 1.0}, {"t2", t2}}, {0, 1})}}};
        if (realizations)
            request["noise"].as_object()["realizations"] = realizations;
        return Call(request);
    };
    const double reference = Real(fidelity("density_matrix", 0).at("fidelity"));
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        const auto result = fidelity(method, 2000);
        Check(!approximated(result, "thermal_T2_clamped_to_T1") && std::abs(Real(result.at("fidelity")) - reference) < 0.05,
              "Sampled relaxation gave the wrong fidelity");
    }
    const double clamped = Real(fidelity("density_matrix", 0, 1.0).at("fidelity"));
    Check(std::abs(clamped - reference) > 0.05, "The clamped T2 control no longer separates the fidelities");
}

// Where the backend draws channel branches as the circuit runs, noise.seed has
// no injection to drive for them and joins the request seed: either seed alone
// changes the errors drawn, in noisy_fidelity and in checkpoint suffixes as in
// execute and estimate, and the same two seeds repeat the result. That holds
// whether all the noise is drawn that way, so that the realizations share one
// circuit, or a layer of its own per realization keeps them apart: a coherent
// rotation, whose signs are drawn for each realization on a qubit of the
// circuit, and which injects nothing on an idle one, where the channel branches
// are all that noise.seed can change.
void TestRuntimeNoiseSeeds()
{
    const std::string gates = "h q[0]; h q[1]; h q[2]; cx q[0],q[1]; cx q[1],q[2]; x q[0]; h q[0]; x q[1]; h q[1]; x q[2]; h q[2];";
    const std::string measure = " measure q[0] -> c[0]; measure q[1] -> c[1]; measure q[2] -> c[2];";
    for (const char *method : {"statevector", "matrix_product_state"})
        for (const int coherent : {-1, 0, 3}) // no coherent noise, on a qubit of the circuit, on the idle fourth qubit
        {
            j::array channels{Channel("generalized_amplitude_damping", {{"gamma", 0.2}, {"excited_population", 0.0}}, {0}),
                              Channel("generalized_amplitude_damping", {{"gamma", 0.2}, {"excited_population", 0.0}}, {1}),
                              Channel("generalized_amplitude_damping", {{"gamma", 0.2}, {"excited_population", 0.0}}, {2})};
            if (coherent >= 0)
                channels.push_back(Channel("coherent_rotation", {{"rx", 0.2}, {"ry", 0.1}, {"rz", 0.3}}, {coherent}));
            const auto run = [&](const char *operation, int seed, int noiseSeed) {
                const bool counts = std::string(operation) == "execute" || std::string(operation) == "checkpoint_batch";
                auto request = Request(operation, 4, std::string(operation) == "checkpoint_batch" ? "" : counts ? gates + measure : gates, method);
                request["execution"].as_object()["seed"] = seed;
                request["noise"] = j::object{{"seed", noiseSeed}, {"channels", channels}};
                if (counts)
                    request["execution"].as_object()["shots"] = 60;
                else
                    request["noise"].as_object()["realizations"] = 20;
                if (std::string(operation) == "checkpoint_batch")
                {
                    auto suffix = request.at("circuit").as_object();
                    suffix["source"] = "OPENQASM 2.0;\nqreg q[4]; creg c[4];\n" + gates + measure;
                    request["suffixes"] = j::array{suffix};
                }
                else if (std::string(operation) == "estimate")
                    request["observables"] = j::array{"ZZII", "IXXI"};
                const auto result = Call(request);
                return std::string(operation) == "noisy_fidelity"     ? j::serialize(result.at("fidelity"))
                       : std::string(operation) == "estimate"         ? j::serialize(result.at("expectation_values"))
                       : std::string(operation) == "checkpoint_batch" ? j::serialize(result.at("results").at(0).at("counts"))
                                                                      : j::serialize(result.at("counts"));
            };
            for (const char *operation : {"noisy_fidelity", "checkpoint_batch", "estimate", "execute"})
            {
                const auto base = run(operation, 42, 1);
                Check(run(operation, 42, 1) == base, "A runtime-noise request does not repeat with its two seeds");
                // Of three other noise seeds at least two give another result: counts of 60 shots can coincide once.
                int changed = 0;
                for (const int noiseSeed : {2, 3, 77})
                    changed += run(operation, 42, noiseSeed) != base;
                Check(changed >= 2, "noise.seed has no effect on channel branches the backend draws as the circuit runs");
                changed = 0;
                for (const int seed : {43, 44, 45})
                    changed += run(operation, seed, 1) != base;
                Check(changed >= 2, "The request seed has no effect on channel branches the backend draws as the circuit runs");
            }
        }
}

// A channel instruction with one branch only, a unitary, is a gate: nothing is
// drawn for it, so a backend that samples channels evolves the circuit once for
// all its shots, as it does the circuit with the gate in its place, and under a
// noise block a realization holds as many shots as were asked for. A mixture of
// two unitaries is still drawn shot by shot.
void TestDeterministicChannelInstructions()
{
    const j::object hadamard{{"name", "h"}, {"qubits", j::array{0}}}, entangle{{"name", "cx"}, {"qubits", j::array{0, 1}}};
    const j::object flip{{"name", "x"}, {"qubits", j::array{0}}}, turn{{"name", "h"}, {"qubits", j::array{1}}};
    const j::object measure{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{0, 1}}};
    const j::array x{0, 1, 1, 0}, identity{1, 0, 0, 1};
    const auto mixture = [&](j::array probabilities, j::array unitaries) {
        return j::object{
            {"name", "channel"},
            {"qubits", j::array{0}},
            {"factors", j::array{j::object{{"kind", "unitary_mixture"}, {"probabilities", std::move(probabilities)}, {"unitaries", std::move(unitaries)}}}}};
    };
    // A list of one matrix has to be built from a value: a braced array of one array is a copy of it.
    const j::object asChannel = mixture({1.0}, j::array{j::value(x)}), drawn = mixture({0.5, 0.5}, {x, identity});
    for (const char *method : {"statevector", "matrix_product_state"})
    {
        const auto run = [&](const char *operation, const j::object &third, bool noise) {
            auto request = Request(operation, 2, "", method);
            const bool counts = std::string(operation) == "execute";
            j::array source{hadamard, entangle, third, turn};
            if (counts)
            {
                source.push_back(measure);
                request["execution"].as_object()["shots"] = 4096;
            }
            else
                request["observables"] = j::array{"ZZ", "XI", "IX"};
            request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 2}, {"num_clbits", 2}, {"source", std::move(source)}};
            if (noise)
                request["noise"] = j::object{{"seed", 5}, {"realizations", 1}, {"channels", j::array{}}};
            return Call(request);
        };
        const auto gate = run("execute", flip, false), channel = run("execute", asChannel, false);
        Check(channel.at("counts") == gate.at("counts"), "A channel with one unitary branch did not sample as the gate it is");
        Check(run("execute", drawn, false).at("counts") != gate.at("counts"), "A mixture of two unitaries sampled as one of them");
        const auto expected = run("estimate", flip, false), estimated = run("estimate", asChannel, false);
        for (size_t i = 0; i < 3; ++i)
            Check(std::abs(Real(estimated.at("expectation_values").at(i)) - Real(expected.at("expectation_values").at(i))) < 1e-12,
                  "A channel with one unitary branch changed an expectation value of the gate it is");
        // Under a noise block that asks for one realization, the shots share it; a channel that is drawn makes every shot one.
        Check(run("execute", asChannel, true).at("noise").at("realizations") == 1, "A channel with one unitary branch made every shot a realization");
        Check(run("execute", drawn, true).at("noise").at("realizations") == 4096, "A drawn channel no longer makes every shot a realization");
    }
}

// On a method that samples no channels, sampled noise injection draws every
// channel instruction into gates and resets when it builds a realization. A
// one-qubit mixture of unitaries becomes a gate there, as a Pauli channel does:
// the realization evolves deterministically. A relaxation may become a reset,
// which reads the state. On the statevector the mixture stays in the circuit
// and is drawn while it runs. Execute, estimate and a checkpoint suffix count
// the instruction the same way.
void TestLoweredChannelDraws()
{
    const j::object hadamard{{"name", "h"}, {"qubits", j::array{0}}}, entangle{{"name", "cx"}, {"qubits", j::array{0, 1}}};
    const j::object measure{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{0, 1}}};
    const double r = std::sqrt(0.5);
    const auto channel = [](j::object factor) { return j::object{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{std::move(factor)}}}; };
    const j::object pauli = channel({{"kind", "pauli"}, {"probabilities", j::array{0.6, 0.4, 0.0, 0.0}}});
    const j::object mixture =
        channel({{"kind", "unitary_mixture"}, {"probabilities", j::array{0.6, 0.4}}, {"unitaries", j::array{j::array{1, 0, 0, 1}, j::array{r, r, r, -r}}}});
    const j::object relaxation = channel({{"kind", "thermal_relaxation"}, {"duration", 0.3}, {"t1", 1.0}, {"t2", 0.8}});
    const auto circuit = [](j::array source) {
        return j::object{{"format", "instructions"}, {"num_qubits", 2}, {"num_clbits", 2}, {"source", std::move(source)}};
    };

    struct Case
    {
        const char *method;
        const j::object *instruction;
        bool stochastic;
    };

    for (const Case &entry : {Case{"path_integral", &pauli, false}, Case{"path_integral", &mixture, true}, Case{"path_integral", &relaxation, true},
                              Case{"tensor_network", &pauli, false}, Case{"tensor_network", &mixture, false}, Case{"tensor_network", &relaxation, true},
                              Case{"statevector", &pauli, false}, Case{"statevector", &mixture, true}, Case{"statevector", &relaxation, true}})
    {
        const std::string where = std::string(" on ") + entry.method;
        auto request = Request("execute", 2, "", entry.method);
        request["circuit"] = circuit({hadamard, entangle, *entry.instruction, measure});
        request["execution"].as_object()["shots"] = 4000;
        request["noise"] = j::object{{"seed", 5}, {"realizations", 400}, {"channels", j::array{}}};
        const j::object executed = Call(request);
        Check(executed.at("noise").at("stochastic_execution").as_bool() == entry.stochastic,
              ("An executed channel instruction was miscounted as drawn or not drawn while the circuit runs" + where).c_str());
        if (entry.instruction == &mixture)
        {
            // The Hadamard branch, drawn in 0.4 of the realizations, sends half of the pair to odd parity.
            const j::object counts = executed.at("counts").as_object();
            double odd = 0;
            for (const char *key : {"01", "10"})
                if (const auto *count = counts.if_contains(key))
                    odd += Real(*count);
            Check(std::abs(odd / 4000 - 0.2) < 0.06, ("A mixture of unitaries was not drawn with its probabilities" + where).c_str());
        }

        request = Request("estimate", 2, "", entry.method);
        request["circuit"] = circuit({hadamard, entangle, *entry.instruction});
        request["observables"] = j::array{"ZZ"};
        request["noise"] = j::object{{"seed", 5}, {"realizations", 8}, {"channels", j::array{}}};
        Check(Call(request).at("noise").at("stochastic_execution").as_bool() == (entry.stochastic && std::string_view(entry.method) != "statevector"),
              ("An estimated channel instruction was miscounted" + where).c_str());

        request = Request("checkpoint_batch", 2, "", entry.method);
        request["circuit"] = circuit({hadamard, entangle});
        request["suffixes"] = j::array{circuit({*entry.instruction, measure})};
        request["execution"].as_object()["shots"] = 400;
        request["noise"] = j::object{{"seed", 5}, {"realizations", 8}, {"channels", j::array{}}};
        const j::object batch = Call(request);
        Check(batch.at("noise").at("stochastic_execution").as_bool() == entry.stochastic &&
                  batch.at("results").at(0).at("stochastic_execution").as_bool() == entry.stochastic,
              ("A channel instruction of a checkpoint suffix was miscounted" + where).c_str());
    }

    // Without a noise block nothing is injected: a suffix runs as it is, and a
    // backend that samples channels draws a Pauli channel too, in every shot.
    // A density matrix applies it exactly. Under a noise block it is drawn
    // when the realization is built, which then evolves deterministically.
    for (const char *method : {"statevector", "matrix_product_state", "density_matrix"})
    {
        const bool samples = std::string(method) != "density_matrix";
        auto request = Request("checkpoint_batch", 2, "", method);
        request["circuit"] = circuit({hadamard, entangle});
        request["suffixes"] = j::array{circuit({pauli, measure}), circuit({measure})};
        request["execution"].as_object()["shots"] = 2000;
        const j::object plain = Call(request);
        const j::object drawn = plain.at("results").at(0).as_object();
        Check(drawn.at("stochastic_execution").as_bool() == samples,
              (std::string("A suffix without noise misreported the Pauli channel it draws in each shot on ") + method).c_str());
        Check(!plain.at("results").at(1).at("stochastic_execution").as_bool(), "A suffix of measurements alone was reported as stochastic");
        // The bit flip of probability 0.4 sends that share of the pair to odd parity.
        double odd = 0;
        for (const char *key : {"01", "10"})
            if (const auto *count = drawn.at("counts").as_object().if_contains(key))
                odd += Real(*count);
        Check(std::abs(odd / 2000 - 0.4) < 0.05, (std::string("A suffix without noise did not draw its Pauli channel on ") + method).c_str());
        if (samples)
        {
            request["suffixes"] = j::array{circuit({pauli, measure})};
            request["noise"] = j::object{{"seed", 5}, {"realizations", 8}, {"channels", j::array{}}};
            Check(!Call(request).at("results").at(0).at("stochastic_execution").as_bool(),
                  (std::string("A Pauli channel drawn when the realization is built was counted as drawn while it runs on ") + method).c_str());
        }
    }
}

void TestNoisyEstimateResetStreams()
{
    for (const char *method : {"statevector", "matrix_product_state"})
        for (const char *kind : {"t1", "t1_2q"})
            for (int seedMode = 0; seedMode < 6; ++seedMode)
            {
                auto request = Estimate("h q[0]; cx q[0],q[1];", {"ZI", "IZ"}, Channel(kind, {{"gamma", 0.5}}, {1}), method, 2);
                auto &execution = request["execution"].as_object();
                auto &noise = request["noise"].as_object();
                execution.erase("seed");
                noise.erase("seed");
                noise["realizations"] = 2000;
                if (seedMode == 1 || seedMode == 2 || seedMode == 5)
                    execution["seed"] = seedMode == 1 ? 0 : 5;
                if (seedMode == 3 || seedMode == 4 || seedMode == 5)
                    noise["seed"] = seedMode == 3 ? 0 : 23;

                const auto result = Call(request);
                const auto &values = result.at("expectation_values").as_array();
                Check(std::abs(Real(values[0])) < 0.1 && std::abs(Real(values[1]) - 0.5) < 0.1,
                      "Native noise estimates reused injected errors or reset outcomes");
                if (seedMode == 0)
                {
                    Check(result.at("seed") != Call(request).at("seed"), "Unseeded native estimates reused the same seed");
                    execution["seed"] = result.at("seed");
                }
                SameExpectations(result, Call(request));
            }
}
} // namespace

namespace
{
j::object ReadoutRequest(const char *operation, const char *method, const std::string &body, size_t bits = 2)
{
    auto request = Request("execute", 2, body, method, bits);
    if (std::string(operation) == "checkpoint_batch")
    {
        request["suffixes"] = j::array{request.at("circuit")};
        request["circuit"] = Request("execute", 2, "", method, bits).at("circuit");
        request["operation"] = operation;
    }
    request["noise"] =
        j::object{{"seed", 456}, {"realizations", 1}, {"channels", j::array{Channel("readout", {{"p_meas1_prep0", 1.0}, {"p_meas0_prep1", 0.0}})}}};
    return request;
}

j::value ReadoutCounts(const j::object &result)
{
    return result.at("operation") == "checkpoint_batch" ? result.at("results").at(0).at("counts") : result.at("counts");
}

void TestRoutedCheckpointSuffixes()
{
    // One CZ crosses each cut along the path 4-2-1-0-5-3. These gates commute
    // and are their own inverses, so applying the graph twice removes it.
    const std::string graph = "cz q[4],q[2]; cz q[1],q[0]; cz q[5],q[3]; cz q[2],q[1]; cz q[0],q[5];";
    std::string prepare, undo = graph;
    for (int q = 0; q < 6; ++q)
    {
        const auto angle = std::to_string(1.2 + 0.1 * q);
        const auto target = ") q[" + std::to_string(q) + "];";
        prepare += "ry(" + angle + target;
        undo += "ry(-" + angle + target;
    }
    for (const char *method : {"matrix_product_state", "matrix_product_operator"})
    {
        const bool mpo = std::string_view(method) == "matrix_product_operator";
        const size_t width = mpo ? 7 : 12;
        auto request = Request("checkpoint_batch", width, prepare + graph, method, 2);
        request["simulator"].as_object()["options"] = j::object{{"max_bond_dimension", mpo ? 4 : 2}, {"gate_fusion", true}};
        const auto suffix = [&](const char *measure) { return Request("execute", width, undo + measure, method, 2).at("circuit"); };
        // Wire 6 first appears in a suffix. Only the middle suffix flips it.
        const auto terminal = suffix("measure q[0]->c[0]; measure q[6]->c[1];");
        const auto dynamic = suffix("measure q[0]->c[0]; if(c==0) x q[6]; measure q[6]->c[1];");
        request["suffixes"] = j::array{terminal, dynamic, terminal};
        const auto clean = Call(request).at("results").as_array();
        Check(clean.at(0).at("counts") == j::object{{"00", 80}} && clean.at(1).at("counts") == j::object{{"01", 80}} &&
                  clean.at(2).at("counts") == clean.at(0).at("counts"),
              "A restored checkpoint lost its routed state between terminal and dynamic suffixes");

        // Ten shots per realization can share a head; one per realization runs
        // directly from the restored map. Both must feed readout into control.
        for (int realizations : {8, 80})
        {
            request["noise"] = j::object{{"realizations", realizations}, {"seed", 23}, {"channels", j::array{Channel("readout", {{"probability", 0.5}})}}};
            const auto noisy = Call(request).at("results").as_array();
            for (size_t i = 0; i < noisy.size(); ++i)
            {
                const auto &counts = noisy[i].at("counts").as_object();
                Check(counts.size() == 2 && counts.contains(i == 1 ? "01" : "00") && counts.contains("10"),
                      "A noisy routed checkpoint lost the measured bit or the suffix-only wire");
            }
        }

        request.erase("noise");
        request["simulator"].as_object().at("options").as_object()["disable_optimized_swapping"] = true;
        Check(Call(request).at("results").at(0).at("counts").as_object().contains("10"),
              "The disabled layout unexpectedly preserved the graph at its minimum bond dimension");
    }
}

void TestReadoutExecution()
{
    for (const char *method : {"statevector", "matrix_product_state", "density_matrix", "matrix_product_operator"})
    {
        for (const char *operation : {"execute", "checkpoint_batch"})
        {
            for (bool optimize : {false, true})
            {
                const std::pair<const char *, const char *> cases[] = {{"measure q[0]->c[2]; measure q[1]->c[0];", "0010"},
                                                                       {"measure q[0]->c[0]; measure q[0]->c[1];", "1100"},
                                                                       {"measure q[0]->c[0]; measure q[1]->c[0];", "0000"},
                                                                       {"measure q[0]->c[0]; if(c==1) x q[1]; measure q[1]->c[1];", "1100"},
                                                                       {"x q[1]; measure q[1]->c[0]; if(c==1) measure q[0]->c[1];", "1100"},
                                                                       {"if(c==1) measure q[0]->c[0];", "0000"}};
                for (const auto &[body, expected] : cases)
                {
                    auto request = ReadoutRequest(operation, method, body, 4);
                    request["simulator"].as_object()["options"] = j::object{{"optimize_circuit", optimize}};
                    Call(request, true, true);
                    Check(ReadoutCounts(Call(request)) == j::object{{expected, 80}}, "Measurement-time readout or classical control is incorrect");
                }
            }
            for (const int realizations : {1, 128})
            {
                auto request = ReadoutRequest(operation, method, "measure q[0]->c[0];");
                request["execution"].as_object()["shots"] = 128;
                request["noise"].as_object()["realizations"] = realizations;
                request["noise"].as_object()["channels"] = j::array{Channel("readout", {{"probability", 0.5}})};
                const auto counts = ReadoutCounts(Call(request));
                Check(counts == ReadoutCounts(Call(request)), "Seeded readout changed");
                Check(counts.as_object().size() == 2, "Readout draws repeated across shots");
                const double zeros = Real(counts.at("00"));
                Check(zeros > 24 && zeros < 104 && zeros + Real(counts.at("10")) == 128, "Readout flips are not independent per shot");
                request["noise"].as_object()["seed"] = 999;
                Check(counts == ReadoutCounts(Call(request)), "Noise injection seed changed the explicit readout stream");
                request["execution"].as_object().erase("seed");
                const auto fallback = Call(request);
                Check(fallback.at("seed") == 999, "Public noise seed was not inherited");
                request["execution"].as_object()["seed"] = 999;
                Check(ReadoutCounts(fallback) == ReadoutCounts(Call(request)), "Implicit and explicit simulator seeds disagree");
                request["execution"].as_object().erase("seed");
                request["simulator"].as_object()["options"] = j::object{{"seed", 0}};
                const auto zero = Call(request);
                Check(zero.at("seed") == 0, "Explicit zero seed lost precedence");
                request["noise"].as_object()["seed"] = 456;
                Check(ReadoutCounts(zero) == ReadoutCounts(Call(request)), "Simulator option seed did not control readout");
            }
        }
    }
}

void TestFixedBackendNoisyShots()
{
    // A sampled noise realization is chosen at injection time. Multiplying its
    // shots must preserve that choice, while different realizations remain
    // independent. Basis-state circuits make this comparison exact, with the
    // single-shot execution path as the reference.
    // Amplitude damping (t1) has no branch drawn without the state: only a
    // method that does not sample channels draws it at injection, as a reset.
    for (const char *method : {"statevector", "matrix_product_state", "path_integral", "tensor_network"})
    {
        j::array channels{Channel("bit_flip", {{"probability", 0.5}}), Channel("thermal_relaxation", {{"duration", std::log(2.0)}, {"t1", 1.0}, {"t2", 1.0}})};
        if (std::string_view(method) == "tensor_network")
            channels.emplace_back(Channel("t1", {{"gamma", 0.5}}));
        for (const auto &channel : channels)
        {
            for (size_t realizations : {size_t{1}, size_t{64}})
            {
                auto request = Request("execute", 1, "x q[0]; measure q->c;", method);
                request["noise"] = j::object{{"seed", 23}, {"realizations", realizations}, {"channels", j::array{channel}}};
                request["execution"].as_object()["shots"] = realizations;
                const auto reference = Call(request).at("counts").as_object();
                request["execution"].as_object()["shots"] = 32 * realizations;
                const auto result = Call(request);
                const auto &counts = result.at("counts").as_object();
                Check(counts.size() == reference.size(), "Shot reuse changed the sampled noise realizations");
                for (const auto &entry : reference)
                    Near(Real(counts.at(entry.key())), 32 * Real(entry.value()));
                Check(counts.size() == (realizations == 1 ? 1 : 2), "Distinct noise realizations reused one injected error");
                Check(result.at("noise").at("realizations").to_number<size_t>() == realizations, "Shot reuse changed the realization count");
                Check(result.at("counts") == Call(request).at("counts"), "Seeded noisy shots are not reproducible");
            }
        }
    }

    // Where channels are sampled from the state, amplitude damping is drawn as
    // each shot runs: one realization does not freeze it.
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        auto request = Request("execute", 1, "x q[0]; measure q->c;", method);
        request["noise"] = j::object{{"seed", 23}, {"realizations", 1}, {"channels", j::array{Channel("t1", {{"gamma", 0.5}})}}};
        request["execution"].as_object()["shots"] = 4096;
        const auto result = Call(request);
        const auto &counts = result.at("counts").as_object();
        Check(counts.size() == 2 && std::abs(Real(counts.at("0")) / 4096 - 0.5) < 0.05, "Amplitude damping was not drawn per shot");
        Check(result.at("counts") == Call(request).at("counts"), "Seeded shots of sampled amplitude damping are not reproducible");
    }

    // A sampled relaxation reset on one half of a Bell pair must not freeze the
    // other half's outcome across shots. Exact channels must retain the same
    // marginal. Exercise both gate relaxation and delay/idle injection.
    for (const char *method : {"statevector", "matrix_product_state", "density_matrix", "matrix_product_operator"})
    {
        for (bool idle : {false, true})
        {
            auto request = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q->c;", method);
            auto channel = Channel("t1_2q", {{"gamma", 1.0}});
            if (idle)
            {
                channel = Channel("idle", {{"t1", 1.0}, {"t2", 1.0}});
                request["circuit"] =
                    j::object{{"format", "instructions"},
                              {"num_qubits", 2},
                              {"source", j::array{j::object{{"name", "h"}, {"qubits", j::array{0}}}, j::object{{"name", "cx"}, {"qubits", j::array{0, 1}}},
                                                  j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", 1000.0}},
                                                  j::object{{"name", "measure"}, {"qubits", j::array{0, 1}}, {"clbits", j::array{0, 1}}}}}};
            }
            request["execution"].as_object()["shots"] = 4096;
            request["noise"] = j::object{{"seed", 23}, {"realizations", 1}, {"channels", j::array{channel}}};
            const auto result = Call(request);
            const auto &counts = result.at("counts").as_object();
            Check(counts.size() == 2 && counts.contains("00") && counts.contains("01"), "Relaxation reset froze or changed an entangled shot outcome");
            Check(std::abs(Real(counts.at("00")) / 4096 - 0.5) < 0.05, "Relaxation reset outcomes were not independent per shot");
            Near(Real(counts.at("00")) + Real(counts.at("01")), 4096);
        }
    }

    // Exact Kraus evolution may be reused, but its sampled measurement still
    // has to drive the conditional separately on every shot.
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto request = Request("execute", 2, "x q[0]; measure q[0]->c[0]; if(c==1) x q[1]; measure q[1]->c[1];", method);
        request["execution"].as_object()["shots"] = 4096;
        request["noise"] = j::object{{"evaluation", "exact"}, {"realizations", 1}, {"channels", j::array{Channel("t1", {{"gamma", 0.25}})}}};
        const auto result = Call(request);
        const auto &counts = result.at("counts").as_object();
        Check(counts.size() == 2 && counts.contains("00") && counts.contains("11"), "Exact noisy measurements lost their classical dependency");
        Check(std::abs(Real(counts.at("00")) / 4096 - 0.25) < 0.05, "Exact channel shot distribution changed");
        Near(Real(counts.at("00")) + Real(counts.at("11")), 4096);
    }
}
} // namespace

std::vector<std::string> Rows(const j::object &result)
{
    std::vector<std::string> rows;
    for (const auto &row : result.at("samples").as_array())
        rows.emplace_back(row.as_string());
    return rows;
}

j::object Native(char *result)
{
    Check(result != nullptr, "Null native result");
    const std::string text(result);
    FreeResult(result);
    return j::parse(text).as_object();
}

size_t Mismatches(const std::vector<std::string> &rows, size_t a, size_t b)
{
    size_t count = 0;
    for (const auto &row : rows)
        count += row[a] != row[b];
    return count;
}

// execute with return_samples: each sampler, noise, limits and replay.
void TestShotRows()
{
    struct Case
    {
        const char *method, *body, *strategy;
    };

    const char *bell = "h q[0]; cx q[0],q[1]; measure q -> c;";
    // The third classical bit stays unwritten.
    const char *wideBell = "h q[0]; cx q[0],q[1]; measure q[0] -> c[0]; measure q[1] -> c[1];";
    for (const auto &item : {Case{"stabilizer", wideBell, "reference_frame_v1"}, Case{"statevector", wideBell, "terminal_v1"},
                             // The CX uses measured qubit 0, so every shot replays.
                             Case{"statevector", "h q[0]; measure q[0] -> c[0]; cx q[0],q[1]; measure q[1] -> c[1];", "trajectory_v1"}})
    {
        auto request = Request("execute", 2, item.body, item.method, 3);
        request["execution"].as_object()["shots"] = 200;
        request["execution"].as_object()["return_samples"] = true;
        const auto result = Call(request);
        const auto reported = j::serialize(result.at("execution_metadata").at("sampling_strategy"));
        Check(result.at("execution_metadata").at("sampling_strategy") == item.strategy,
              ("Native rows reported " + reported + " for " + item.method + ": " + item.body).c_str());
        Check(!result.contains("counts") && result.at("shots") == 200, "Native rows changed the result shape");
        const auto rows = Rows(result);
        Check(rows.size() == 200, "Native rows lost shots");
        size_t ones = 0;
        for (const auto &row : rows)
        {
            Check(row.size() == 3 && row[2] == '0' && row[0] == row[1], "Native Bell rows lost their width or correlation");
            ones += row[0] == '1';
        }
        Check(ones > 60 && ones < 140, "Native Bell rows are not balanced");
        Check(Rows(Call(request)) == rows, "Seeded native rows did not replay");
    }

    for (const char *method : {"statevector", "stabilizer"})
    {
        auto noisy = Request("execute", 2, bell, method);
        noisy["execution"].as_object()["shots"] = 150;
        noisy["execution"].as_object()["return_samples"] = true;
        noisy["noise"] = j::object{{"mode", "pauli"},
                                   {"evaluation", "trajectories"},
                                   {"realizations", 150},
                                   {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.2}}}}};
        const auto result = Call(noisy);
        const bool frames = std::string(method) == "stabilizer";
        Check(result.at("execution_metadata").at("sampling_strategy") == (frames ? "reference_frame_v1" : "trajectory_v1"),
              "Noisy native rows reported the wrong sampler");
        Check(result.at("noise").at("realizations") == 150, "Noisy native rows lost their realizations");
        const auto rows = Rows(result);
        // Only the flip after the CX separates the qubits: about 30 of 150 rows.
        const auto split = Mismatches(rows, 0, 1);
        Check(rows.size() == 150 && split > 10 && split < 60, "Noisy native rows have the wrong error rate");
        Check(Rows(Call(noisy)) == rows, "Seeded noisy native rows did not replay");
    }

    auto estimate = Request("estimate", 1, "h q[0];");
    estimate["observables"] = j::array{"Z"};
    estimate["execution"].as_object()["return_samples"] = true;
    Check(Call(estimate, false).at("error").at("code") == "invalid_input", "return_samples applied to an estimate");
    auto huge = Request("execute", 2, bell);
    huge["execution"].as_object()["shots"] = 1000000000;
    huge["execution"].as_object()["return_samples"] = true;
    Check(Call(huge, false, true).at("error").at("code") == "invalid_input", "JSON rows exceeded the result limit");

    // Packed rows: 70 classical bits take two words per row.
    auto wide = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q[0] -> c[0]; measure q[1] -> c[69];", "statevector", 70);
    wide["execution"].as_object()["shots"] = 64;
    const auto text = j::serialize(wide);
    const auto query = Native(MaestroRunRequestSamples(text.c_str(), nullptr, 0));
    Check(query.at("ok") == true && query.at("num_clbits") == 70 && query.at("row_words") == 2 && query.at("required_words") == 128,
          "Packed row query reported the wrong size");
    std::vector<unsigned long long> words(128, ~0ULL);
    Check(Native(MaestroRunRequestSamples(text.c_str(), words.data(), 127)).at("ok") == false, "Packed rows accepted a short buffer");
    const auto packed = Native(MaestroRunRequestSamples(text.c_str(), words.data(), words.size()));
    Check(packed.at("ok") == true && !packed.contains("samples") && packed.at("row_words") == 2, "Packed rows changed the result shape");
    Check(packed.at("execution_metadata").at("sampling_strategy") == "terminal_v1", "Packed rows reported the wrong sampler");
    wide["execution"].as_object()["return_samples"] = true;
    const auto rows = Rows(Call(wide));
    for (size_t shot = 0; shot < rows.size(); ++shot)
    {
        Check((words[2 * shot + 1] >> 6) == 0, "Packed rows set bits beyond the register");
        for (size_t bit = 0; bit < 70; ++bit)
            Check(((words[2 * shot + bit / 64] >> (bit % 64)) & 1ULL) == (rows[shot][bit] == '1' ? 1ULL : 0ULL), "Packed rows differ from JSON rows");
    }
    auto unknownOperation = wide;
    unknownOperation["operation"] = "estimate";
    Check(Native(MaestroRunRequestSamples(j::serialize(unknownOperation).c_str(), nullptr, 0)).at("ok") == false, "Packed rows accepted an estimate");
}

// Reference frames compiled once and sampled through the C handle.
void TestFrameSamplerHandle()
{
    auto circuit = Request("execute", 2, "h q[0]; cx q[0],q[1]; measure q[0] -> c[0]; measure q[1] -> c[69];", "stabilizer", 70).at("circuit");
    const auto text = j::serialize(j::object{
        {"schema_version", 2},
        {"circuit", circuit},
        {"simulator", j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}},
        {"noise", j::object{{"mode", "pauli"}, {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.2}}}}}}});
    char *error = nullptr;
    void *sampler = MaestroCreateReferenceFrameSampler(text.c_str(), &error);
    Check(sampler != nullptr && error == nullptr, "Frame sampler handle did not compile");
    size_t qubits = 0, clbits = 0;
    Check(MaestroReferenceFrameSamplerShape(sampler, &qubits, &clbits) == 1 && qubits == 2 && clbits == 70, "Frame sampler reported the wrong shape");
    const size_t shots = 500;
    std::vector<unsigned long long> first(2 * shots), again(2 * shots), other(2 * shots);
    Check(MaestroReferenceFrameSampleBits(sampler, shots, 9, first.data(), first.size()) == 1, "Frame sampler rows failed");
    Check(MaestroReferenceFrameSampleBits(sampler, shots, 9, again.data(), again.size()) == 1 && again == first, "Seeded frame rows did not replay");
    Check(MaestroReferenceFrameSampleBits(sampler, shots, 10, other.data(), other.size()) == 1 && other != first, "Frame seeds reused one stream");
    Check(MaestroReferenceFrameSampleBits(sampler, shots, 9, other.data(), other.size() - 1) == 0, "Frame rows accepted a short buffer");
    std::map<std::pair<unsigned long long, unsigned long long>, unsigned long long> histogram;
    size_t split = 0;
    for (size_t shot = 0; shot < shots; ++shot)
    {
        ++histogram[{first[2 * shot], first[2 * shot + 1]}];
        split += (first[2 * shot] & 1ULL) != ((first[2 * shot + 1] >> 5) & 1ULL);
    }
    Check(split > 60 && split < 140, "Frame rows have the wrong error rate");
    std::vector<unsigned long long> distinct(2 * shots), counts(shots);
    size_t written = 0;
    Check(MaestroReferenceFrameSampleCountsBits(sampler, shots, 9, distinct.data(), counts.data(), shots, &written) == 1, "Frame counts failed");
    Check(written == histogram.size(), "Frame counts and rows disagree on distinct outcomes");
    for (size_t entry = 0; entry < written; ++entry)
        Check(histogram[{distinct[2 * entry], distinct[2 * entry + 1]}] == counts[entry], "Frame counts are not the histogram of the same rows");
    Check(MaestroReferenceFrameSampleCountsBits(sampler, shots, 9, distinct.data(), counts.data(), shots - 1, &written) == 0,
          "Frame counts accepted a short buffer");
    MaestroDestroyReferenceFrameSampler(sampler);
    MaestroDestroyReferenceFrameSampler(nullptr);

    // An omitted simulator is the QCSim stabilizer, so a Clifford circuit
    // compiles and a non-Clifford one fails for its gates.
    const auto plain = j::serialize(j::object{{"schema_version", 2}, {"circuit", circuit}});
    sampler = MaestroCreateReferenceFrameSampler(plain.c_str(), nullptr);
    Check(sampler != nullptr, "An omitted simulator did not compile a Clifford circuit to frames");
    MaestroDestroyReferenceFrameSampler(sampler);
    auto t = Request("execute", 1, "t q[0]; measure q -> c;", "stabilizer").at("circuit");
    const auto nonClifford = j::serialize(j::object{{"schema_version", 2}, {"circuit", t}});
    Check(MaestroCreateReferenceFrameSampler(nonClifford.c_str(), nullptr) == nullptr, "A non-Clifford circuit compiled to frames");
    error = nullptr;
    Check(MaestroCreateReferenceFrameSampler(nonClifford.c_str(), &error) == nullptr && error != nullptr, "Frame sampler failure lost its error");
    const auto failure = Native(error).at("error").as_object();
    Check(failure.at("code") == "unsupported_capability", "Frame sampler failure has the wrong code");
    Check(std::string(failure.at("message").as_string()).find("Clifford gates") != std::string::npos,
          "A non-Clifford circuit was rejected for its simulator, not its gates");
    size_t ignored = 0;
    Check(MaestroReferenceFrameSamplerShape(nullptr, &ignored, &ignored) == 0 && MaestroReferenceFrameSampleBits(nullptr, 1, 0, nullptr, 0) == 0,
          "Null frame sampler accepted");

    // The handle accepts what an execute request accepts, and a candidate list
    // admits frames only when it includes the QCSim stabilizer.
    const auto compile = [&](const j::object &simulator, const j::object &noise, const char *code) {
        j::object request{{"schema_version", 2}, {"circuit", circuit}, {"simulator", simulator}};
        if (!noise.empty())
            request["noise"] = noise;
        char *failure = nullptr;
        void *handle = MaestroCreateReferenceFrameSampler(j::serialize(request).c_str(), &failure);
        const bool compiled = handle != nullptr;
        MaestroDestroyReferenceFrameSampler(handle);
        if (failure)
            Check(code && Native(failure).at("error").at("code") == code, "Frame sampler rejected a request with the wrong code");
        return compiled;
    };
    const auto automatic = [](const char *method) {
        return j::object{{"backend", "qcsim"},
                         {"method", "statevector"},
                         {"selection", "automatic"},
                         {"candidates", j::array{j::object{{"backend", "qcsim"}, {"method", method}}}}};
    };
    const j::object fixedStabilizer{{"backend", "qcsim"}, {"method", "stabilizer"}};
    Check(compile(automatic("stabilizer"), {}, nullptr), "Candidates with the stabilizer did not admit frames");
    Check(!compile(automatic("statevector"), {}, "unsupported_capability"), "Frames ignored a candidate list without the stabilizer");
    Check(!compile(fixedStabilizer, j::object{{"mode", "pauli"}}, "invalid_input"), "Frames accepted noise without channels");
    const j::object flip{{"mode", "pauli"}, {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.2}}}}};
    Check(!compile(automatic("stabilizer"), flip, "unsupported_capability"), "Frames accepted noise without fixed selection");
}

void TestCliffordPhaseFrames()
{
    const double pi = std::acos(-1.);
    const auto gate = [](const char *name, int qubit) { return j::object{{"name", name}, {"qubits", j::array{qubit}}}; };
    const auto measure = [](int qubit) { return j::object{{"name", "measure"}, {"qubits", j::array{qubit}}, {"clbits", j::array{qubit}}}; };
    const auto execute = [&](j::array source, size_t qubits) {
        auto request = Request("execute", qubits, "", "stabilizer");
        request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", qubits}, {"num_clbits", qubits}, {"source", std::move(source)}};
        request["simulator"].as_object()["options"] = j::object{{"counts_policy", "frame_v1"}};
        return request;
    };

    struct Phase
    {
        const char *name;
        double angle;
        const char *equivalent;
    };

    for (const Phase phase : {Phase{"p", 0, ""},
                              {"p", pi / 2, "s"},
                              {"p", pi, "z"},
                              {"p", -pi / 2, "sdg"},
                              {"p", -pi, "z"},
                              {"p", 2 * pi, ""},
                              {"p", pi / 2 + 5e-11, "s"},
                              {"u1", 3 * pi / 2, "sdg"},
                              {"id", 0, ""}})
    {
        // Measure X for I/Z or Y for S/Sdg to distinguish the phase on |+>.
        // A second qubit supplies random bits to compare the seeded streams.
        j::array source{gate("h", 0)};
        auto phaseGate = gate(phase.name, 0);
        if (std::string_view(phase.name) != "id")
            phaseGate["params"] = j::array{phase.angle};
        source.push_back(phaseGate);
        if (std::string_view(phase.equivalent) == "s" || std::string_view(phase.equivalent) == "sdg")
            source.push_back(gate("sdg", 0));
        source.push_back(gate("h", 0));
        source.push_back(gate("h", 1));
        source.push_back(measure(0));
        source.push_back(measure(1));
        auto request = execute(source, 2);
        if (*phase.equivalent)
            source[1] = gate(phase.equivalent, 0);
        else
            source.erase(source.begin() + 1);
        auto named = execute(std::move(source), 2);
        const auto counts = Call(request);
        Check(counts.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1" && counts.at("counts") == Call(named).at("counts"),
              "Clifford phase frame counts differ from the named gate");
        request["execution"].as_object()["return_samples"] = true;
        named["execution"].as_object()["return_samples"] = true;
        const auto rows = Call(request);
        Check(rows.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1" && rows.at("samples") == Call(named).at("samples"),
              "Clifford phase frame rows differ from the named gate");

        const auto input = j::serialize(j::object{{"schema_version", 2}, {"circuit", request.at("circuit")}});
        void *sampler = MaestroCreateReferenceFrameSampler(input.c_str(), nullptr);
        Check(sampler != nullptr, "The reference frame handle refused a Clifford phase");
        const auto expected = Rows(rows);
        std::vector<unsigned long long> packed(expected.size());
        const bool sampled = MaestroReferenceFrameSampleBits(sampler, packed.size(), request.at("execution").at("seed").to_number<uint64_t>(), packed.data(),
                                                             packed.size()) == 1;
        MaestroDestroyReferenceFrameSampler(sampler);
        Check(sampled, "The reference frame handle failed to sample a Clifford phase");
        for (size_t shot = 0; shot < packed.size(); ++shot)
            Check(packed[shot] == (expected[shot][0] - '0') + 2ULL * (expected[shot][1] - '0'), "Packed Clifford phase rows differ from execute");
    }

    auto outside =
        execute({gate("h", 0), j::object{{"name", "p"}, {"qubits", j::array{0}}, {"params", j::array{pi / 2 + 2e-10}}}, gate("h", 0), measure(0)}, 1);
    outside["simulator"] = j::object{
        {"selection", "automatic"},
        {"candidates", j::array{j::object{{"backend", "qcsim"}, {"method", "statevector"}}, j::object{{"backend", "qcsim"}, {"method", "stabilizer"}}}}};
    Check(Call(outside).at("execution_metadata").at("method") == "statevector", "Out-of-tolerance phase did not fall back to the statevector");
    const auto nonClifford = j::serialize(j::object{{"schema_version", 2}, {"circuit", outside.at("circuit")}, {"simulator", outside.at("simulator")}});
    Check(MaestroCreateReferenceFrameSampler(nonClifford.c_str(), nullptr) == nullptr, "The reference frame handle rounded a non-Clifford phase");

    // The original identity is a physical gate location for the noise model.
    auto noisy = execute({gate("id", 0), measure(0)}, 1);
    noisy["noise"] = j::object{{"mode", "pauli"}, {"realizations", 80}, {"channels", j::array{Channel("bit_flip", {{"probability", 1}})}}};
    const auto result = Call(noisy);
    Check(result.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1" && result.at("counts") == j::object{{"1", 80}},
          "Reference frames dropped gate noise on an identity");
}

// Rows honor automatic selection and candidate lists as counts do, and packed
// noisy rows are the JSON rows of the same request.
void TestRowSelection()
{
    const auto automatic = [](j::object request, const char *method) {
        auto &simulator = request["simulator"].as_object();
        simulator["selection"] = "automatic";
        simulator["candidates"] = j::array{j::object{{"backend", "qcsim"}, {"method", method}}};
        request["execution"].as_object()["shots"] = 100;
        request["execution"].as_object()["return_samples"] = true;
        return request;
    };
    const char *bell = "h q[0]; cx q[0],q[1]; measure q -> c;";
    auto result = Call(automatic(Request("execute", 2, bell), "statevector"));
    Check(result.at("execution_metadata").at("sampling_strategy") != "reference_frame_v1", "Rows used frames that the candidate list excludes");
    Check(result.at("execution_metadata").at("method") == "statevector" && Rows(result).size() == 100, "Rows left the candidate list");
    result = Call(automatic(Request("execute", 2, bell), "stabilizer"));
    Check(result.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1", "Rows skipped frames that the candidate list admits");
    // A non-Clifford circuit runs on the candidate, not on the requested method.
    result = Call(automatic(Request("execute", 2, "t q[0]; h q[0]; cx q[0],q[1]; measure q -> c;"), "matrix_product_state"));
    Check(result.at("execution_metadata").at("method") == "matrix_product_state", "Rows ran outside the candidate list");
    const auto rows = Rows(result);
    Check(rows.size() == 100 && Mismatches(rows, 0, 1) == 0, "Candidate rows lost their correlation");
    // The list replaces the requested backend, so a QCSim stabilizer candidate
    // admits frames whatever that backend is.
    auto composite = automatic(Request("execute", 2, bell), "stabilizer");
    composite["simulator"].as_object()["backend"] = "composite_qcsim";
    for (const bool samples : {true, false})
    {
        composite["execution"].as_object()["return_samples"] = samples;
        // Seeded counts take frames only on request.
        composite["simulator"].as_object()["options"] = j::object{{"counts_policy", samples ? "auto" : "frame_v1"}};
        const auto metadata = Call(composite).at("execution_metadata").as_object();
        Check(metadata.at("sampling_strategy") == "reference_frame_v1" && metadata.at("backend") == "qcsim" && metadata.at("method") == "stabilizer",
              "A stabilizer candidate under another requested backend did not admit frames");
    }
    // Sampling reduction splits rows into disjoint measurement cones as it does
    // counts, so it keeps the network executor instead of frames or one session.
    for (const char *method : {"stabilizer", "statevector"})
    {
        auto pairs = Request("execute", 4, "h q[0]; cx q[0],q[1]; h q[2]; cx q[2],q[3]; measure q -> c;", method);
        pairs["execution"].as_object()["shots"] = 64;
        pairs["execution"].as_object()["return_samples"] = true;
        pairs["simulator"].as_object()["options"] = j::object{{"enable_sampling_reduction", true}};
        result = Call(pairs);
        Check(result.at("sampling_components") == 2 && result.at("execution_metadata").at("sampling_strategy") != "reference_frame_v1",
              "Rows ignored sampling reduction");
        const auto split = Rows(result);
        Check(split.size() == 64 && Mismatches(split, 0, 1) == 0 && Mismatches(split, 2, 3) == 0, "Reduced rows lost their correlations");
    }

    // Packed noisy rows, from frames (a realization per shot) and from the
    // trajectory fallback (shared realizations).
    for (const size_t realizations : {120, 30})
    {
        auto noisy = Request("execute", 2, bell, "stabilizer");
        noisy["execution"].as_object()["shots"] = 120;
        noisy["noise"] = j::object{{"mode", "pauli"},
                                   {"evaluation", "trajectories"},
                                   {"realizations", realizations},
                                   {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.2}}}}};
        const auto text = j::serialize(noisy);
        std::vector<unsigned long long> words(120);
        const auto packed = Native(MaestroRunRequestSamples(text.c_str(), words.data(), words.size()));
        Check(packed.at("ok") == true && packed.at("noise").at("realizations") == realizations, "Packed noisy rows failed");
        Check((packed.at("execution_metadata").at("sampling_strategy") == "reference_frame_v1") == (realizations == 120),
              "Packed noisy rows reported the wrong sampler");
        noisy["execution"].as_object()["return_samples"] = true;
        const auto json = Rows(Call(noisy));
        for (size_t shot = 0; shot < json.size(); ++shot)
            Check(((words[shot] & 1ULL) != 0) == (json[shot][0] == '1') && ((words[shot] & 2ULL) != 0) == (json[shot][1] == '1'),
                  "Packed noisy rows differ from their JSON rows");
    }
}

void TestMultinomialCountReplay()
{
    for (const char *method : {"statevector", "density_matrix", "path_integral", "matrix_product_state", "matrix_product_operator", "extended_stabilizer"})
    {
        auto request = Request("execute", 3, "h q[0]; t q[0]; h q[0]; cx q[0],q[1]; measure q[0] -> c[0];", method);
        auto &execution = request["execution"].as_object();
        execution["shots"] = 4096;
        execution.erase("seed");
        const auto fresh = Call(request);
        const auto policy = fresh.at("execution_metadata").at("configured_options").at("counts_policy");
        Check(policy == "multinomial_v1", "Unseeded terminal count policy is missing from replay metadata");
        auto &simulator = request["simulator"].as_object();
        execution["seed"] = fresh.at("seed");
        simulator["options"] = j::object{{"counts_policy", policy}};
        Check(Call(request).at("counts") == fresh.at("counts"), "Native terminal counts failed seed and policy replay");
        execution["seed"] = 0;
        simulator["options"] = j::object{{"counts_policy", "auto"}};
        const auto seeded = Call(request);
        Check(seeded.at("execution_metadata").at("configured_options").at("counts_policy") == "multinomial_v1",
              "Seed zero prevented automatic terminal count sampling");
        simulator["options"] = j::object{{"counts_policy", "multinomial_v1"}};
        Check(Call(request).at("counts") == seeded.at("counts"), "Seeded automatic counts differ from the explicit multinomial policy");
        if (std::string_view(method) == "statevector")
        {
            // The explicitly requested ordinary sampler is reproducible too.
            simulator["options"] = j::object{{"counts_policy", "legacy"}, {"max_simulators", 1}};
            const auto ordinary = Call(request).at("counts");
            Check(Call(request).at("counts") == ordinary, "Explicit ordinary statevector counts did not replay");
        }
    }
}

// SimpleExecute's counts_policy: frames for eligible Clifford counts under
// auto with or without a seed, on request under frame_v1, never under legacy.
void TestLegacyCountsPolicy()
{
    GetMaestroObjectWithMute();
    const auto catalog = Native(MaestroGetCapabilitiesJson());
    int backend = -1;
    for (const auto &entry : catalog.at("backends").as_array())
        if (entry.at("name") == "qcsim")
            backend = entry.at("legacy_id").to_number<int>();
    Check(backend >= 0, "Missing QCSim backend");

    struct Simulator
    {
        unsigned long handle = CreateSimpleSimulator(2);

        ~Simulator()
        {
            DestroySimpleSimulator(handle);
        }
    } simulator;

    Check(simulator.handle != 0 && RemoveAllOptimizationSimulatorsAndAdd(simulator.handle, backend, 2) == 1, "Cannot configure a legacy stabilizer");
    const char *circuit = "OPENQASM 2.0; qreg q[2]; creg c[2]; h q[0]; cx q[0],q[1]; measure q->c;";
    const auto run = [&](const j::object &options) {
        auto *raw = SimpleExecute(simulator.handle, circuit, j::serialize(options).c_str());
        Check(raw != nullptr, "Legacy execution failed");
        const auto result = j::parse(raw).as_object();
        FreeResult(raw);
        uint64_t total = 0;
        for (const auto &entry : result.at("counts").as_object())
        {
            Check(entry.key() == "00" || entry.key() == "11", "Legacy Bell counts lost their correlation");
            total += entry.value().to_number<uint64_t>();
        }
        Check(total == 300, "Legacy counts lost shots");
        return result;
    };
    const auto framed = [](const j::object &result) {
        const auto *strategy = result.if_contains("sampling_strategy");
        return strategy && *strategy == "reference_frame_v1";
    };
    Check(framed(run({{"shots", 300}})), "Unseeded legacy Clifford counts did not use frames");
    Check(!framed(run({{"shots", 300}, {"counts_policy", "legacy"}})), "Legacy policy used frames");
    const auto seededFrames = run({{"shots", 300}, {"seed", 5}});
    Check(framed(seededFrames), "Seeded automatic counts did not select frames");
    Check(run({{"shots", 300}, {"seed", 5}}).at("counts") == seededFrames.at("counts"), "Seeded automatic frame counts did not replay");
    const auto explicitFrames = run({{"shots", 300}, {"seed", 5}, {"counts_policy", "frame_v1"}});
    Check(framed(explicitFrames) && explicitFrames.at("method") == "stabilizer", "frame_v1 did not select frames");
    Check(run({{"shots", 300}, {"seed", 5}, {"counts_policy", "frame_v1"}}).at("counts") == explicitFrames.at("counts"), "Seeded legacy frames did not replay");
    for (const auto &policy : j::array{"frames", 1, nullptr})
    {
        auto *raw = SimpleExecute(simulator.handle, circuit, j::serialize(j::object{{"shots", 10}, {"counts_policy", policy}}).c_str());
        const bool rejected = raw == nullptr;
        if (raw)
            FreeResult(raw);
        Check(rejected, "Malformed legacy counts_policy was accepted");
    }

    // Dynamic stabilizer execution defaults to logical shot streams. An
    // explicit earlier policy must not leak into the next call on a handle.
    const char *dynamic = "OPENQASM 2.0; qreg q[2]; creg c[2]; h q[0]; measure q[0] -> c[0]; h q[0]; cx q[0],q[1]; measure q[1] -> c[1];";
    const auto counts = [&](unsigned long handle, const j::object &options) {
        auto *raw = SimpleExecute(handle, dynamic, j::serialize(options).c_str());
        Check(raw != nullptr, "Legacy dynamic execution failed");
        const auto result = j::parse(raw).as_object();
        FreeResult(raw);
        return result.at("counts");
    };
    const j::object omitted{{"shots", 400}, {"seed", 7}, {"max_simulators", 1}, {"counts_policy", "legacy"}};
    auto chosen = omitted;
    chosen["trajectory_policy"] = "shot_v1";
    Simulator fresh;
    Check(fresh.handle != 0 && RemoveAllOptimizationSimulatorsAndAdd(fresh.handle, backend, 2) == 1, "Cannot configure a legacy stabilizer");
    const auto defaults = counts(fresh.handle, omitted);
    const auto logical = counts(simulator.handle, chosen);
    Check(logical == defaults, "Omitting trajectory_policy did not select logical shot streams");
    chosen["trajectory_policy"] = "block_v1";
    counts(simulator.handle, chosen);
    Check(counts(simulator.handle, omitted) == defaults, "A reused handle kept an earlier explicit trajectory_policy");

    Check(RemoveAllOptimizationSimulatorsAndAdd(fresh.handle, backend, 0) == 1, "Cannot configure a legacy statevector");
    const j::object damping{{"name", "channel"}, {"qubits", j::array{0}}, {"factors", j::array{j::object{{"kind", "amplitude_damping"}, {"gamma", 0.5}}}}};
    j::array program{j::object{{"name", "x"}, {"qubits", j::array{0}}}, damping};
    const auto estimate = [&](const char *options) {
        const auto result = Native(SimpleEstimate(fresh.handle, j::serialize(program).c_str(), "Z", options));
        return Real(result.at("expectation_values").at(0));
    };
    Near(estimate("{}"), 0.);
    Near(std::abs(estimate(R"({"terminal_channel_policy":"trajectories","seed":9})")), 1.);
    Near(estimate("{}"), 0.);
    program.emplace_back(j::object{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{1}}});
    const auto measured = Native(SimpleExecute(fresh.handle, j::serialize(program).c_str(), R"({"shots":512,"seed":9})"));
    const auto &histogram = measured.at("counts").as_object();
    const double decayed = Real(histogram.at("00"));
    Check(decayed + Real(histogram.at("01")) == 512 && std::abs(decayed / 512 - 0.5) < 0.1,
          "Legacy channel sampler lost the damped population or the handle's output width");
    program[1].as_object()["factors"] = j::array{};
    Check(!SimpleExecute(fresh.handle, j::serialize(program).c_str(), "{}"), "Legacy execution accepted an empty channel");

    // A measurement conditioned on the initially clear bit must leave H;H coherent.
    const j::object h{{"name", "h"}, {"qubits", j::array{0}}};
    j::object read{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{0}}, {"conditional_reg", j::array{1}}};
    program = {h, read, h};
    Near(estimate("{}"), 1.);
    read.erase("conditional_reg");
    read["readout_error"] = 1.;
    const j::object readSecond{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{1}}};
    program = {readSecond, read};
    const auto flipped = Native(SimpleExecute(fresh.handle, j::serialize(program).c_str(), R"({"shots":8})"));
    Check(Real(flipped.at("counts").at("10")) == 8, "Legacy JSON lost the measurement readout error");
    // The flipped record is visible to a later conditional measurement.
    const j::object x{{"name", "x"}, {"qubits", j::array{0}}};
    const j::object guarded{{"name", "measure"}, {"qubits", j::array{0}}, {"clbits", j::array{1}}, {"conditional_reg", 0}};
    program = {read, x, guarded};
    const auto feedback = Native(SimpleExecute(fresh.handle, j::serialize(program).c_str(), R"({"shots":8})"));
    Check(Real(feedback.at("counts").at("11")) == 8, "Legacy JSON lost the measurement predicate or its destination bit");
}

void TestAutomaticMixedStateNoise()
{
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto request = Estimate("x q[0];", {"Z"}, Channel("bit_flip", {{"probability", 0.25}}), method);
        auto result = Call(request);
        Near(Real(result.at("expectation_values").at(0)), -0.5);
        Check(result.at("noise").at("realizations") == 1 && result.at("noise").at("requested_realizations").is_null(),
              "Deterministic mixed-state noise did not choose one automatic realization");
        request["noise"].as_object()["realizations"] = 3;
        result = Call(request);
        Check(result.at("noise").at("realizations") == 3 && result.at("noise").at("realizations_policy") == "explicit",
              "Explicit mixed-state realizations were discarded");
        for (const auto &automatic : j::array{nullptr, "auto"})
        {
            request["noise"].as_object()["realizations"] = automatic;
            Check(Call(request).at("noise").at("realizations") == 1, "Automatic JSON realization spelling changed behavior");
        }

        request = Estimate("h q[0];", {"Z"}, Channel("coherent_rotation", {{"rx", 0.0}, {"ry", std::acos(-1.0) / 2}, {"rz", 0.0}}), method);
        result = Call(request);
        Check(result.at("noise").at("realizations") == 100 && result.at("noise").at("stochastic_noise").as_bool(),
              "Exact channels suppressed coherent disorder averaging");
        Check(std::abs(Real(result.at("expectation_values").at(0))) < 0.4, "Coherent default retained a single disorder state");
        Check(!result.at("noise").at("approximations").as_array().empty(), "Mixed coherent sampling approximation was hidden");
        request["noise"].as_object()["realizations"] = 1;
        result = Call(request);
        Near(std::abs(Real(result.at("expectation_values").at(0))), 1.0);
        Check(result.at("realization_standard_errors").is_null(), "A single sampled disturbance claimed zero uncertainty");

        request = Request("estimate", 2, "h q[0]; measure q[0]->c[0]; if(c==1) x q[1];", method);
        request["observables"] = j::array{"IZ"};
        result = Call(request);
        Check(std::abs(Real(result.at("expectation_values").at(0))) < 0.4, "Dynamic mixed-state estimate retained one measurement branch");
        Check(result.at("execution_metadata").at("measurement_trajectories") == 100, "Dynamic branch averaging metadata missing");

        request = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1];", method);
        request["suffixes"] = j::array{Request("execute", 2, "reset q[0]; measure q->c;", method).at("circuit"),
                                       Request("execute", 2, "cx q[0],q[1]; h q[0]; measure q->c;", method).at("circuit")};
        request["execution"].as_object()["shots"] = 512;
        result = Call(request);
        const auto &outputs = result.at("results").as_array();
        Check(outputs.at(0).at("sampling_strategy") == "terminal_v1" && outputs.at(1).at("sampling_strategy") == "terminal_v1",
              "Mixed-state checkpoint suffixes did not use terminal sampling");
        Check(outputs.at(0).at("counts").as_object().size() == 2 && outputs.at(1).at("counts") == j::object{{"00", 512}},
              "Checkpoint suffix sampling lost its mixed state or overwrote the saved prefix");
        Check(result.at("results") == Call(request).at("results"), "Checkpoint terminal sampling did not replay its seed");

        request["suffixes"] = j::array{Request("execute", 2, "measure q[0]->c[0]; if(c==1) x q[1]; measure q->c;", method).at("circuit")};
        request["noise"] = j::object{{"channels", j::array{Channel("bit_flip", {{"probability", 0.0}})}}};
        result = Call(request);
        // Each shot samples its branch exactly: stochastic, but no approximation.
        const auto &approximations = result.at("noise").at("approximations").as_array();
        Check(result.at("noise").at("stochastic_execution").as_bool() && result.at("results").at(0).at("stochastic_execution").as_bool() &&
                  std::find(approximations.begin(), approximations.end(), j::value("finite_measurement_trajectories")) == approximations.end(),
              "Checkpoint dynamic suffix misreported its measurement branches");
        request["operation"] = "execute";
        request["circuit"] = Request("execute", 2, "h q[0]; measure q[0]->c[0]; if(c==1) x q[1]; measure q->c;", method).at("circuit");
        request.erase("suffixes");
        result = Call(request);
        const auto &execute_approximations = result.at("noise").at("approximations").as_array();
        Check(result.at("noise").at("stochastic_execution").as_bool() && std::find(execute_approximations.begin(), execute_approximations.end(),
                                                                                   j::value("finite_measurement_trajectories")) == execute_approximations.end(),
              "Dynamic execute labelled exact branch sampling an approximation");
    }

    // Pure-state estimates: a reset before any other operation on its wire
    // leaves |0>, so the estimate stays a single deterministic evaluation.
    auto leading = Request("estimate", 2, "reset q[0]; reset q[1]; h q[0]; cx q[0],q[1];", "statevector");
    leading["observables"] = j::array{"XX"};
    auto result = Call(leading);
    Near(Real(result.at("expectation_values").at(0)), 1.0);
    Check(result.at("execution_metadata").at("estimate_evaluation") == "deterministic" && result.at("execution_metadata").at("measurement_trajectories") == 0,
          "A leading pure-state reset turned the estimate into trajectory averaging");
    auto later = Request("estimate", 2, "h q[0]; cx q[0],q[1]; reset q[0];", "statevector");
    later["observables"] = j::array{"IZ"};
    result = Call(later);
    Check(result.at("execution_metadata").at("estimate_evaluation") == "trajectory_average" &&
              result.at("execution_metadata").at("measurement_trajectories") == 100,
          "A collapsing pure-state reset did not average its branches");
    Check(std::abs(Real(result.at("expectation_values").at(0))) < 0.4, "Pure-state reset branches were not averaged");

    // One sampled coherent disturbance has no estimable fidelity uncertainty.
    auto fidelity = Request("noisy_fidelity", 1, "h q[0];");
    fidelity["noise"] =
        j::object{{"mode", "coherent"}, {"realizations", 1}, {"channels", j::array{Channel("coherent_rotation", {{"rx", 0.1}, {"ry", 0.0}, {"rz", 0.0}})}}};
    result = Call(fidelity);
    Check(result.at("standard_error").is_null(), "A single sampled fidelity claimed zero uncertainty");
    fidelity["noise"].as_object()["realizations"] = 4;
    Check(!Call(fidelity).at("standard_error").is_null(), "Sampled fidelity lost its standard error");

    // Pure-state checkpoints batch terminal suffixes too, keeping the prefix.
    auto checkpoint = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1];");
    checkpoint["suffixes"] =
        j::array{Request("execute", 2, "measure q->c;").at("circuit"), Request("execute", 2, "cx q[0],q[1]; h q[0]; measure q->c;").at("circuit"),
                 Request("execute", 2, "reset q[0]; measure q->c;").at("circuit")};
    checkpoint["execution"].as_object()["shots"] = 400;
    result = Call(checkpoint);
    const auto &outputs = result.at("results").as_array();
    Check(outputs.at(0).at("sampling_strategy") == "terminal_v1" && outputs.at(0).at("counts").as_object().size() == 2,
          "Pure-state terminal checkpoint suffix was not batch sampled");
    Check(outputs.at(1).at("counts") == j::object{{"00", 400}}, "Pure-state terminal checkpoint sampling overwrote the prefix");
    Check(outputs.at(2).at("sampling_strategy") == "trajectory_v1" && outputs.at(2).at("counts").as_object().size() == 2,
          "A pure-state suffix reset shared one branch");

    // A dynamic suffix evolves its deterministic head once and still samples
    // its branch per shot: H H on q1 is the identity, then feedback clears q1.
    for (const char *method : {"statevector", "density_matrix", "matrix_product_operator"})
    {
        auto dynamic = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1];", method);
        dynamic["suffixes"] = j::array{Request("execute", 2, "h q[1]; h q[1]; measure q[0]->c[0]; if(c==1) x q[1]; measure q->c;", method).at("circuit")};
        dynamic["execution"].as_object()["shots"] = 600;
        // Keep the result alive: at() returns a reference into it.
        result = Call(dynamic);
        const auto &counts = result.at("results").at(0).at("counts").as_object();
        Check(counts.size() == 2 && counts.at("00").as_int64() > 200 && counts.at("10").as_int64() > 200, "A shared dynamic suffix head changed its branches");
    }

    // JSON noisy_fidelity covers mixed states and every sampled layer.
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto mixed = Request("noisy_fidelity", 1, "x q[0];", method);
        mixed["noise"] = j::object{{"channels", j::array{Channel("bit_flip", {{"probability", 0.25}})}}};
        result = Call(mixed);
        Near(Real(result.at("fidelity")), 0.75);
        Check(result.at("noise").at("realizations") == 1 && result.at("noise").at("evaluation") == "exact_channels",
              "Mixed-state noisy fidelity did not evolve exact channels once");
    }
    auto sampled = Request("noisy_fidelity", 1, "x q[0];");
    sampled["noise"] = j::object{{"realizations", 2000}, {"channels", j::array{Channel("bit_flip", {{"probability", 0.25}})}}};
    result = Call(sampled);
    Check(std::abs(Real(result.at("fidelity")) - 0.75) < 0.04 && !result.at("standard_error").is_null(), "Sampled Pauli noisy fidelity is wrong");

    // Automatic candidate lists stay inside the list. Without a cost model the
    // first listed candidate that can hold the register runs; Composer builds
    // have one and may pick any listed candidate.
    const auto automatic = [](size_t qubits, const std::string &body, std::initializer_list<const char *> methods) {
        auto request = Request("execute", qubits, body);
        auto &simulator = request["simulator"].as_object();
        simulator["selection"] = "automatic";
        j::array candidates;
        for (const char *method : methods)
            candidates.push_back(j::object{{"backend", "qcsim"}, {"method", method}});
        simulator["candidates"] = std::move(candidates);
        return request;
    };
    for (const char *body : {"h q[0]; t q[0]; measure q -> c;", "h q[0]; measure q -> c;"})
    {
        const auto chosen = Call(automatic(1, body, {"density_matrix", "statevector"})).at("execution_metadata").at("method");
#ifdef MAESTRO_ENABLE_COMPOSER
        Check(chosen == "density_matrix" || chosen == "statevector", "Automatic selection ran a backend outside its candidate list");
#else
        Check(chosen == "density_matrix", "Automatic selection without a cost model skipped the first listed candidate");
#endif
    }
    std::string wide;
    for (size_t qubit = 0; qubit < 40; qubit += 2)
        wide += "x q[" + std::to_string(qubit) + "]; ";
    wide += "measure q -> c;";
    result = Call(automatic(40, wide, {"density_matrix", "matrix_product_operator"}));
    Check(result.at("execution_metadata").at("method") == "matrix_product_operator" && result.at("counts").as_object().size() == 1,
          "An impossible density matrix was chosen over a listed MPO");

    // The Clifford shortcut moves only to a listed (backend, stabilizer) pair.
    const auto listed = [](size_t qubits, const std::string &body, std::initializer_list<std::pair<const char *, const char *>> pairs) {
        auto request = Request("execute", qubits, body);
        auto &simulator = request["simulator"].as_object();
        simulator["selection"] = "automatic";
        j::array candidates;
        for (const auto &[backend, method] : pairs)
            candidates.push_back(j::object{{"backend", backend}, {"method", method}});
        simulator["candidates"] = std::move(candidates);
        return request;
    };
    const std::string clifford = "h q[0]; cx q[0],q[1]; measure q -> c;";
    result = Call(listed(2, clifford, {{"qcsim", "density_matrix"}, {"qcsim", "stabilizer"}}));
    Check(result.at("execution_metadata").at("backend") == "qcsim" && result.at("execution_metadata").at("method") == "stabilizer",
          "A listed QCSim stabilizer was not used for a Clifford circuit");
    bool aer = true;
    try
    {
        auto probe = Request("execute", 2, clifford, "stabilizer");
        probe["simulator"].as_object()["backend"] = "aer";
        Call(probe);
    }
    catch (const std::exception &)
    {
        aer = false; // Aer is not built in
    }
    if (aer)
    {
        result = Call(listed(2, clifford, {{"qcsim", "density_matrix"}, {"aer", "stabilizer"}}));
        Check(result.at("execution_metadata").at("backend") == "aer" && result.at("execution_metadata").at("method") == "stabilizer",
              "The Clifford shortcut ran an unlisted stabilizer pair");
    }

    // When no listed candidate can hold the register, report it instead of
    // running an unlisted placeholder.
    Call(listed(40, wide, {{"qcsim", "density_matrix"}, {"quest", "statevector"}}), false);
    // A one-entry list too: it runs its sole candidate or reports failure.
    result = Call(listed(1, "h q[0]; t q[0]; measure q -> c;", {{"qcsim", "density_matrix"}}));
    Check(result.at("execution_metadata").at("method") == "density_matrix", "A sole listed candidate did not run");
    bool quest = true;
    try
    {
        auto probe = Request("execute", 1, "h q[0]; measure q -> c;");
        probe["simulator"].as_object()["backend"] = "quest";
        Call(probe);
    }
    catch (const std::exception &)
    {
        quest = false; // QuEST is not available here
    }
    if (!quest)
        Call(listed(1, "h q[0]; t q[0]; measure q -> c;", {{"quest", "statevector"}}), false);
    else
    {
        // QuEST ends the process when a register exceeds the machine's memory;
        // Maestro refuses the register before asking for it.
        auto oversized = Request("execute", 40, wide);
        oversized["simulator"].as_object()["backend"] = "quest";
        Check(Call(oversized, false).at("error").at("code") == "insufficient_resources", "An oversized QuEST register was not refused");
    }

    // noise.prefix applies deterministic exact noise to the checkpoint prefix once.
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto prefixed = Request("checkpoint_batch", 1, "x q[0];", method);
        prefixed["suffixes"] = j::array{Request("execute", 1, "measure q -> c;", method).at("circuit")};
        prefixed["execution"].as_object()["shots"] = 4000;
        prefixed["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("bit_flip", {{"probability", 0.25}})}}};
        result = Call(prefixed);
        Check(result.at("noise_scope") == "prefix_and_suffix", "Prefix noise scope missing");
        const auto &counts = result.at("results").at(0).at("counts").as_object();
        Check(std::abs(static_cast<double>(counts.at("1").as_int64()) / 4000 - 0.75) < 0.03, "Prefix noise was not applied once");
        prefixed["noise"].as_object()["prefix"] = false;
        Check(Call(prefixed).at("results").at(0).at("counts") == j::object{{"1", 4000}}, "An ideal prefix gained noise");
    }
    auto sampledPrefix = Request("checkpoint_batch", 1, "x q[0];");
    sampledPrefix["suffixes"] = j::array{Request("execute", 1, "measure q -> c;").at("circuit")};
    sampledPrefix["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("bit_flip", {{"probability", 0.25}})}}};
    Call(sampledPrefix, false); // a pure-state prefix would freeze one sampled draw
    auto coherentPrefix = Request("checkpoint_batch", 1, "x q[0];", "density_matrix");
    coherentPrefix["suffixes"] = sampledPrefix.at("suffixes");
    coherentPrefix["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("coherent_rotation", {{"rx", 0.1}, {"ry", 0.0}, {"rz", 0.0}})}}};
    Call(coherentPrefix, false);
    auto prefixElsewhere = Request("execute", 1, "x q[0]; measure q -> c;", "density_matrix");
    prefixElsewhere["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("bit_flip", {{"probability", 0.25}})}}};
    Call(prefixElsewhere, false);

    // Capabilities describe the realization policy, prefix noise and selection.
    char *catalogText = MaestroGetCapabilitiesJson();
    const auto catalog = j::parse(catalogText).as_object();
    FreeResult(catalogText);
    const j::object pathIntegral{{"backend", "qcsim"}, {"method", "path_integral"}};
    const auto &channelSamplers = catalog.at("noise").at("sampled_channel_configurations").as_array();
    Check(std::find(channelSamplers.begin(), channelSamplers.end(), j::value(pathIntegral)) != channelSamplers.end(),
          "Path integral channel capabilities missing from discovery");
    const auto &probabilities = catalog.at("noisy_prob").at("supported_configurations").as_array();
    for (const auto *family : {"sampled_channel_configurations", "exact_configurations"})
        for (const auto &pair : catalog.at("noise").at(family).as_array())
            Check(std::find(probabilities.begin(), probabilities.end(), pair) != probabilities.end(), "Noisy probability missing for a channel backend");
    Check(catalog.at("noise").at("realizations").at("accepts") == j::array{"positive_integer", "null", "auto"} &&
              catalog.at("noise").at("checkpoint_prefix").at("field") == "prefix" && !catalog.at("noise").at("exact_configurations").as_array().empty(),
          "Capabilities omit the noise realization policy");
    const auto &strategies = catalog.at("sampling_strategies").as_array();
    Check(std::find(strategies.begin(), strategies.end(), j::value("mixed_v1")) != strategies.end() &&
              catalog.at("estimate").at("dynamic_measurement_trajectories") == 100 &&
              !catalog.at("noisy_fidelity").at("exact_configurations").as_array().empty() && catalog.at("automatic_selection").is_object(),
          "Capabilities omit estimate, fidelity or selection rules");
}

// Batched extended-stabilizer frames support automatic counts, rows and
// checkpoint suffixes with supplied or generated seeds. Metadata retains the
// dispatch policy needed to replay a mixture of frames and fallback suffixes.
void TestExtendedFrameRequests()
{
    const char *body = "h q[0]; t q[0]; cx q[0],q[1]; h q[1]; t q[1]; h q[1]; measure q -> c;";
    const j::object noise{{"mode", "pauli"},
                          {"evaluation", "trajectories"},
                          {"channels", j::array{Channel("depolarizing", {{"probability", 0.05}}), Channel("bit_flip", {{"probability", 0.1}}, j::array{1})}}};
    const auto prepare = [&](const char *operation, const char *source, bool seeded, const char *policy, bool rows) {
        auto request = Request(operation, 2, source, "extended_stabilizer");
        request["noise"] = noise;
        auto &execution = request["execution"].as_object();
        execution["shots"] = 400;
        if (!seeded)
            execution.erase("seed");
        if (rows)
            execution["return_samples"] = true;
        if (policy)
            request["simulator"].as_object()["options"] = j::object{{"counts_policy", policy}};
        return request;
    };
    // The ordinary counts executor reports no strategy.
    const auto strategy = [](const j::object &result) {
        const auto *value = result.at("execution_metadata").as_object().if_contains("sampling_strategy");
        return value ? std::string(value->as_string()) : std::string();
    };
    const auto replay = [](j::object request, const j::object &result) {
        request["execution"].as_object()["seed"] = result.at("seed");
        request["simulator"].as_object()["options"] =
            j::object{{"counts_policy", result.at("execution_metadata").at("configured_options").at("counts_policy")}};
        return Call(request);
    };
    for (const bool rows : {false, true})
    {
        const auto request = prepare("execute", body, false, nullptr, rows);
        const auto result = Call(request);
        Check(strategy(result) == "extended_frame_v1", "Unseeded native extended_stabilizer shots did not use frames");
        Check(result.at("execution_metadata").at("configured_options").at("counts_policy") == "frame_v1", "Frame results do not report their policy");
        const auto again = replay(request, result);
        Check(strategy(again) == "extended_frame_v1" && (rows ? Rows(again) == Rows(result) : again.at("counts") == result.at("counts")),
              "Native frame shots did not replay from their seed and policy");
        if (rows)
            Check(Rows(result).size() == 400, "Native frame rows lost shots");
        else
        {
            uint64_t total = 0;
            for (const auto &entry : result.at("counts").as_object())
                total += entry.value().as_int64();
            Check(total == 400, "Native frame counts lost shots");
        }
        const auto seeded = prepare("execute", body, true, nullptr, rows);
        const auto seededResult = Call(seeded);
        Check(strategy(seededResult) == "extended_frame_v1", "A seeded auto request did not select frames");
        Check(rows ? Rows(Call(seeded)) == Rows(seededResult) : Call(seeded).at("counts") == seededResult.at("counts"),
              "Seeded automatic extended frames did not replay");
        const auto opted = Call(prepare("execute", body, true, "frame_v1", rows));
        Check(strategy(opted) == "extended_frame_v1", "frame_v1 did not opt a seeded request in");
    }

    // The trajectory memory budget applies to extended_stabilizer frames.
    auto budgeted = prepare("execute", body, false, nullptr, false);
    budgeted["simulator"].as_object()["options"] = j::object{{"trajectory_max_memory_mb", 128}};
    Check(strategy(Call(budgeted)) == "extended_frame_v1", "A budgeted extended_stabilizer request did not use frames");

    // Checkpoint suffixes after an ideal gate-only prefix.
    auto checkpoint = prepare("checkpoint_batch", "h q[0]; t q[0]; cx q[0],q[1];", false, nullptr, false);
    checkpoint["suffixes"] =
        j::array{Request("execute", 2, "h q[1]; t q[1]; h q[1]; measure q -> c;").at("circuit"), Request("execute", 2, "measure q -> c;").at("circuit")};
    auto batch = Call(checkpoint);
    for (const auto &suffix : batch.at("results").as_array())
    {
        Check(suffix.at("sampling_strategy") == "extended_frame_v1", "Checkpoint suffixes did not use frames");
        uint64_t total = 0;
        for (const auto &entry : suffix.at("counts").as_object())
            total += entry.value().as_int64();
        Check(total == 400, "Checkpoint frame counts lost shots");
    }
    Check(batch.at("execution_metadata").at("configured_options").at("counts_policy") == "auto", "Checkpoint frames lost their dispatch policy");
    const auto again = replay(checkpoint, batch);
    Check(again.at("results") == batch.at("results"), "Checkpoint frame suffixes did not replay");

    // An ineligible suffix follows the ordinary path even when another suffix
    // uses frames. The single returned policy must replay both distributions.
    auto mixed = checkpoint;
    mixed["noise"].as_object()["realizations"] = 2;
    mixed["suffixes"].as_array().push_back(Request("execute", 2, "measure q[0] -> c[0]; if(c==1) x q[1]; measure q -> c;").at("circuit"));
    const auto mixedBatch = Call(mixed);
    Check(mixedBatch.at("execution_metadata").at("configured_options").at("counts_policy") == "auto" &&
              mixedBatch.at("results").at(0).at("sampling_strategy") == "extended_frame_v1" &&
              mixedBatch.at("results").as_array().back().at("sampling_strategy") != "extended_frame_v1",
          "Mixed checkpoint suffixes did not preserve their frame and fallback choices");
    Check(replay(mixed, mixedBatch).at("results") == mixedBatch.at("results"), "Mixed checkpoint frame and ordinary suffixes did not replay");

    // Coherent noise excludes frames for every suffix. Automatic requests
    // still use the fast terminal fallback, independent of seed presence.
    auto noFrames = checkpoint;
    noFrames["noise"] =
        j::object{{"mode", "coherent"}, {"realizations", 1}, {"channels", j::array{Channel("coherent_rotation", {{"rx", 0.1}, {"ry", 0.0}, {"rz", 0.0}})}}};
    const auto ordinaryBatch = Call(noFrames);
    Check(ordinaryBatch.at("execution_metadata").at("configured_options").at("counts_policy") == "multinomial_v1",
          "An unframed checkpoint did not record its fallback count policy");
    for (const auto &suffix : ordinaryBatch.at("results").as_array())
        Check(suffix.at("sampling_strategy") == "terminal_v1", "An unframed terminal checkpoint replayed its suffix");
    Check(replay(noFrames, ordinaryBatch).at("results") == ordinaryBatch.at("results"), "Unframed checkpoint suffixes did not replay");

    // The frame handle: any extended_stabilizer circuit, independent noise per shot.
    auto circuit = Request("execute", 2, "h q[0]; t q[0]; cx q[0],q[1]; measure q[0] -> c[0]; measure q[1] -> c[69];", "extended_stabilizer", 70).at("circuit");
    const auto text = j::serialize(j::object{
        {"schema_version", 2}, {"circuit", circuit}, {"simulator", j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}}}, {"noise", noise}});
    char *error = nullptr;
    void *sampler = MaestroCreateReferenceFrameSampler(text.c_str(), &error);
    Check(sampler != nullptr && error == nullptr, "An extended_stabilizer frame handle did not compile");
    size_t qubits = 0, clbits = 0;
    Check(MaestroReferenceFrameSamplerShape(sampler, &qubits, &clbits) == 1 && qubits == 2 && clbits == 70, "Extended frame handle shape");
    const size_t shots = 600;
    std::vector<unsigned long long> first(2 * shots), second(2 * shots);
    Check(MaestroReferenceFrameSampleBits(sampler, shots, 5, first.data(), first.size()) == 1 &&
              MaestroReferenceFrameSampleBits(sampler, shots, 5, second.data(), second.size()) == 1 && first == second,
          "Extended frame handle rows did not replay");
    std::map<std::pair<unsigned long long, unsigned long long>, unsigned long long> histogram;
    size_t ones = 0;
    for (size_t shot = 0; shot < shots; ++shot)
    {
        ++histogram[{first[2 * shot], first[2 * shot + 1]}];
        ones += first[2 * shot] & 1ULL;
    }
    // H T on |0> gives P(1) = 1/2, moved little by the noise.
    Check(ones > 220 && ones < 380, "Extended frame handle rows have the wrong distribution");
    std::vector<unsigned long long> distinct(2 * shots), counts(shots);
    size_t written = 0;
    Check(MaestroReferenceFrameSampleCountsBits(sampler, shots, 5, distinct.data(), counts.data(), shots, &written) == 1 && written == histogram.size(),
          "Extended frame handle counts failed");
    for (size_t entry = 0; entry < written; ++entry)
        Check(histogram[{distinct[2 * entry], distinct[2 * entry + 1]}] == counts[entry], "Extended frame counts are not the histogram of its rows");
    MaestroDestroyReferenceFrameSampler(sampler);
    const auto budgetedHandle = j::serialize(
        j::object{{"schema_version", 2},
                  {"circuit", circuit},
                  {"simulator", j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}, {"options", j::object{{"trajectory_max_memory_mb", 128}}}}},
                  {"noise", noise}});
    sampler = MaestroCreateReferenceFrameSampler(budgetedHandle.c_str(), nullptr);
    Check(sampler != nullptr, "An extended frame handle rejected its memory budget");
    MaestroDestroyReferenceFrameSampler(sampler);
    // The handle's budget is soft, as execute's: a shot that alone exceeds
    // it runs beyond it with the rows of an ample budget.
    std::string rotations;
    for (int q = 0; q < 17; ++q)
        rotations += "ry(1.2) q[" + std::to_string(q) + "]; ";
    const auto wide = Request("execute", 17, rotations + "measure q -> c;", "extended_stabilizer").at("circuit");
    std::vector<unsigned long long> tight(2), ample(2);
    for (const auto &[megabytes, rows] : {std::pair<int, std::vector<unsigned long long> *>{1, &tight}, {128, &ample}})
    {
        const auto handle = j::serialize(
            j::object{{"schema_version", 2},
                      {"circuit", wide},
                      {"simulator",
                       j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}, {"options", j::object{{"trajectory_max_memory_mb", megabytes}}}}}});
        sampler = MaestroCreateReferenceFrameSampler(handle.c_str(), nullptr);
        Check(sampler != nullptr && MaestroReferenceFrameSampleBits(sampler, 2, 7, rows->data(), rows->size()) == 1,
              "An extended frame handle failed a shot above its budget");
        MaestroDestroyReferenceFrameSampler(sampler);
    }
    Check(tight == ample, "The extended frame handle's budget changed its rows");
    // Classical control keeps scalar trajectories: no frame handle.
    auto controlled =
        Request("execute", 1, "h q[0]; t q[0]; measure q[0] -> c[0]; if(c==1) x q[0]; measure q[0] -> c[0];", "extended_stabilizer").at("circuit");
    error = nullptr;
    Check(MaestroCreateReferenceFrameSampler(
              j::serialize(
                  j::object{{"schema_version", 2}, {"circuit", controlled}, {"simulator", j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}}}})
                  .c_str(),
              &error) == nullptr &&
              error != nullptr,
          "Classical control compiled to extended frames");
    FreeResult(error);
}

// The QCSim Pauli propagator applies channels to the observable it propagates.
// One execution then gives the ensemble a density matrix gives: Pauli-type
// noise by default, relaxation on request, and channels with no sampled form.
void TestPauliPropagatorExactNoise()
{
    const char *propagator = "pauli_propagator";
    const std::string body = "h q[0]; cx q[0],q[1]; ry(0.7) q[1]; rx(0.4) q[0];";
    const j::array observables{"ZZ", "XI", "IY", "ZI", "XX"};
    const auto run = [&](const j::object &channel, const char *evaluation, const char *expected, int realizations, bool compare) {
        auto request = Estimate(body, observables, channel, propagator, 2);
        if (evaluation)
            request["noise"].as_object()["evaluation"] = evaluation;
        const auto result = Call(request);
        Check(result.at("noise").at("evaluation") == expected && result.at("noise").at("realizations") == realizations,
              "Pauli propagator noise resolved to the wrong evaluation");
        if (compare)
        {
            auto reference = Estimate(body, observables, channel, "density_matrix", 2);
            SameExpectations(result, Call(reference));
            Check(result.at("execution_metadata").at("estimate_evaluation") == "deterministic", "Exact propagator noise averaged trajectories");
        }
        return result;
    };
    // Diagonal in the Pauli basis: exact by default, one realization.
    run(Channel("depolarizing", {{"probability", 0.2}}, {0, 1}), nullptr, "exact_channels", 1, true);
    run(Channel("pauli", {{"px", 0.05}, {"py", 0.1}, {"pz", 0.2}}, {1}), nullptr, "exact_channels", 1, true);
    run(Channel("dephasing", {{"probability", 0.15}}, {0}), nullptr, "exact_channels", 1, true);
    run(Channel("phase_damping", {{"gamma", 0.3}}, {1}), nullptr, "exact_channels", 1, true);
    run(Channel("gate_depolarizing_2q", {{"probability", 0.1}}, {0, 1}), nullptr, "exact_channels", 1, true);
    // The caller can still sample them.
    run(Channel("depolarizing", {{"probability", 0.2}}, {0, 1}), "trajectories", "trajectories", 100, false);

    // Relaxation keeps its trajectories unless exact evaluation is requested;
    // exact evaluation keeps the calibrated T2 above T1.
    const auto thermal = Channel("thermal_relaxation", {{"duration", 1.0}, {"t1", 3.0}, {"t2", 5.0}, {"excited_population", 0.1}}, {0, 1});
    auto result = run(thermal, nullptr, "trajectories", 100, false);
    auto approximations = result.at("noise").at("approximations").as_array();
    Check(std::find(approximations.begin(), approximations.end(), j::value("thermal_T2_clamped_to_T1")) != approximations.end(),
          "Sampled propagator relaxation hid its T2 clamp");
    result = run(thermal, "exact", "exact_channels", 1, true);
    approximations = result.at("noise").at("approximations").as_array();
    Check(std::find(approximations.begin(), approximations.end(), j::value("thermal_T2_clamped_to_T1")) == approximations.end(),
          "Exact propagator relaxation reported a T2 clamp");
    run(Channel("t1", {{"gamma", 0.3}}, {0}), nullptr, "trajectories", 100, false);
    run(Channel("t1", {{"gamma", 0.3}}, {0}), "exact", "exact_channels", 1, true);
    // No sampled form exists for this one: exact, where it was rejected before.
    run(Channel("generalized_amplitude_damping", {{"gamma", 0.3}, {"excited_population", 0.2}}, {1}), nullptr, "exact_channels", 1, true);
    // Coherent disorder is still sampled.
    result = run(Channel("coherent_rotation", {{"rx", 0.0}, {"ry", 0.3}, {"rz", 0.0}}, {0}), nullptr, "exact_channels", 100, false);
    Check(result.at("noise").at("stochastic_noise").as_bool(), "Exact propagator channels suppressed coherent averaging");

    // Circuit channel instructions run in place, without a noise block.
    const auto instructions = [&](const char *method) {
        auto request = Request("estimate", 2, "", method);
        const double a = std::sqrt(0.7), b = std::sqrt(0.3);
        request["circuit"].as_object()["format"] = "instructions";
        request["circuit"].as_object()["source"] = j::array{
            j::object{{"name", "h"}, {"qubits", j::array{0}}}, j::object{{"name", "cx"}, {"qubits", j::array{0, 1}}},
            j::object{{"name", "kraus"}, {"qubits", j::array{1}}, {"operators", j::array{j::array{1, 0, 0, a}, j::array{0, b, 0, 0}}}},
            j::object{
                {"name", "pauli_channel"}, {"qubits", j::array{0, 1}}, {"probabilities", j::array{0.7, 0.12, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0, 0.08, 0, 0, 0}}},
            j::object{{"name", "ry"}, {"qubits", j::array{0}}, {"params", j::array{0.6}}}};
        request["observables"] = observables;
        return Call(request);
    };
    SameExpectations(instructions(propagator), instructions("density_matrix"));

    // An unrecorded reset is a deterministic channel: one evaluation, no
    // measurement trajectories, and terminal counts from one recorded circuit.
    auto reset = Request("estimate", 2, "h q[0]; cx q[0],q[1]; reset q[0]; h q[0];", propagator);
    reset["observables"] = j::array{"XI", "IZ"};
    result = Call(reset);
    Near(Real(result.at("expectation_values").at(0)), 1.0);
    Near(Real(result.at("expectation_values").at(1)), 0.0);
    Check(result.at("execution_metadata").at("estimate_evaluation") == "deterministic" && result.at("execution_metadata").at("measurement_trajectories") == 0,
          "A reset on the Pauli propagator averaged measurement trajectories");
    auto counts = Request("execute", 2, "h q[0]; cx q[0],q[1]; reset q[0]; measure q->c;", propagator);
    counts["execution"].as_object()["shots"] = 2000;
    result = Call(counts);
    const auto &histogram = result.at("counts").as_object();
    Check(histogram.size() == 2 && histogram.contains("00") && histogram.contains("01") && std::abs(histogram.at("00").as_int64() - 1000) < 150,
          "Reset counts on the Pauli propagator lost the mixed partner");

    // Checkpoint suffixes sample from the saved prefix without replaying it,
    // a reset included, and a noisy prefix is evolved once as exact channels.
    auto checkpoint = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1];", propagator);
    checkpoint["suffixes"] = j::array{Request("execute", 2, "reset q[0]; measure q->c;", propagator).at("circuit"),
                                      Request("execute", 2, "cx q[0],q[1]; h q[0]; measure q->c;", propagator).at("circuit")};
    checkpoint["execution"].as_object()["shots"] = 512;
    result = Call(checkpoint);
    const auto &outputs = result.at("results").as_array();
    Check(outputs.at(0).at("sampling_strategy") == "terminal_v1" && outputs.at(1).at("sampling_strategy") == "terminal_v1",
          "Pauli propagator checkpoint suffixes did not use terminal sampling");
    Check(outputs.at(0).at("counts").as_object().size() == 2 && outputs.at(1).at("counts") == j::object{{"00", 512}},
          "Pauli propagator checkpoint sampling lost its mixed state or overwrote the saved prefix");
    checkpoint["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("depolarizing", {{"probability", 0.75}}, {1})}}};
    result = Call(checkpoint);
    Check(result.at("noise").at("evaluation") == "exact_channels" && result.at("results").at(1).at("counts").as_object().size() > 1,
          "A noisy Pauli propagator prefix was not evolved as exact channels");
    // Relaxation on the prefix is sampled by default there, which a prefix
    // evolved once cannot be; exact evaluation applies it.
    checkpoint["noise"] = j::object{{"prefix", true}, {"channels", j::array{Channel("t1", {{"gamma", 0.2}}, {0})}}};
    Check(Call(checkpoint, false).at("error").at("code") == "unsupported_capability", "A sampled relaxation prefix was accepted on the propagator");
    checkpoint["noise"].as_object()["evaluation"] = "exact";
    Check(Call(checkpoint).at("noise").at("evaluation") == "exact_channels", "An exact relaxation prefix was refused on the propagator");

    // Fidelity reads P(0...0) of the mixed state, up to the documented width.
    const auto fidelity = [&](const char *method, size_t qubits) {
        auto request = Request("noisy_fidelity", qubits, "h q[0]; cx q[0],q[1]; ry(0.7) q[1];", method);
        request["noise"] = j::object{{"channels", j::array{Channel("depolarizing", {{"probability", 0.2}}, {0, 1})}}};
        return request;
    };
    result = Call(fidelity(propagator, 2));
    Near(Real(result.at("fidelity")), Real(Call(fidelity("density_matrix", 2)).at("fidelity")));
    Check(result.at("noise").at("evaluation") == "exact_channels" && result.at("noise").at("realizations") == 1 && Real(result.at("standard_error")) == 0.0,
          "Exact propagator fidelity was sampled");
    Check(Call(fidelity(propagator, 25), false).at("error").at("code") == "unsupported_capability", "A wide propagator fidelity was not refused");

    // Automatic evaluation follows what the channels do to the circuit.
    const auto approximated = [](const j::object &output, const char *name) {
        const auto &list = output.at("noise").at("approximations").as_array();
        return std::find(list.begin(), list.end(), j::value(name)) != list.end();
    };
    // Thermal relaxation towards equal populations only scales terms: exact,
    // with the calibrated T2 that sampled relaxation would clamp to T1.
    const auto unital = Channel("thermal_relaxation", {{"duration", 1.0}, {"t1", 1.0}, {"t2", 2.0}, {"excited_population", 0.5}}, {0, 1});
    result = run(unital, nullptr, "exact_channels", 1, true);
    Check(result.at("noise").at("approximations").as_array().empty(), "Unital relaxation on the propagator reported an approximation");
    const auto spectators = [&](const std::string &gates, const char *method) {
        auto request = Request("estimate", 3, gates, method);
        request["observables"] = j::array{"XII", "ZII", "YII"};
        // A zero T1 probability on the gated qubit, T1 on a qubit no gate
        // touches, and idle relaxation in a circuit without delays.
        request["noise"] = j::object{{"seed", 23},
                                     {"channels", j::array{Channel("depolarizing", {{"probability", 0.1}}, {0}), Channel("t1", {{"gamma", 0.0}}, {0}),
                                                           Channel("t1", {{"gamma", 0.3}}, {1}), Channel("idle", {{"t1", 50.0}, {"t2", 60.0}}, {2})}}};
        return Call(request);
    };
    result = spectators("h q[0]; ry(0.7) q[0];", propagator);
    Check(result.at("noise").at("evaluation") == "exact_channels" && result.at("noise").at("realizations") == 1 &&
              result.at("noise").at("approximations").as_array().empty(),
          "Relaxation that never acts on the circuit kept its trajectories");
    SameExpectations(result, spectators("h q[0]; ry(0.7) q[0];", "density_matrix"));
    result = spectators("h q[0]; ry(0.7) q[0]; h q[1];", propagator);
    Check(result.at("noise").at("evaluation") == "trajectories" && approximated(result, "sampled_T1_reset"), "Relaxation on a gated qubit was not sampled");

    // A Kraus instruction cannot be sampled, so a relaxation model beside it
    // is evaluated exactly too instead of refusing the request.
    const double keep = std::sqrt(0.7), decay = std::sqrt(0.3);
    const j::object damping{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::array{1, 0, 0, keep}, j::array{0, decay, 0, 0}}}};
    const auto instructed = [&](const char *method, const char *evaluation) {
        auto request = Request("estimate", 1, "", method);
        request["circuit"].as_object()["format"] = "instructions";
        request["circuit"].as_object()["source"] =
            j::array{j::object{{"name", "h"}, {"qubits", j::array{0}}}, j::object{{"name", "ry"}, {"qubits", j::array{0}}, {"params", j::array{0.6}}}, damping};
        request["observables"] = j::array{"Z", "X"};
        request["noise"] = j::object{{"channels", j::array{Channel("t1", {{"gamma", 0.2}}, {0})}}};
        if (evaluation)
            request["noise"].as_object()["evaluation"] = evaluation;
        return request;
    };
    result = Call(instructed(propagator, nullptr));
    Check(result.at("noise").at("evaluation") == "exact_channels" && result.at("noise").at("realizations") == 1 && !approximated(result, "sampled_T1_reset"),
          "A Kraus instruction beside relaxation was not evaluated exactly");
    SameExpectations(result, Call(instructed("density_matrix", nullptr)));
    Check(Call(instructed(propagator, nullptr), true, true).at("valid").as_bool(), "A Kraus instruction beside relaxation did not validate");
    Check(Call(instructed(propagator, "trajectories"), false).at("error").at("code") == "unsupported_capability", "A Kraus instruction was sampled");
    // The same in a checkpoint, where the instruction sits in a suffix and
    // only the suffixes say what the relaxation acts on.
    const auto measured = [&](j::array source, size_t qubits) {
        j::array clbits, targets;
        for (size_t q = 0; q < qubits; ++q)
        {
            targets.emplace_back(q);
            clbits.emplace_back(q);
        }
        source.emplace_back(j::object{{"name", "measure"}, {"qubits", targets}, {"clbits", clbits}});
        return j::object{{"format", "instructions"}, {"num_qubits", qubits}, {"num_clbits", qubits}, {"source", source}};
    };
    auto suffixed = Request("checkpoint_batch", 1, "h q[0];", propagator);
    suffixed["suffixes"] = j::array{measured(j::array{damping}, 1)};
    suffixed["noise"] = j::object{{"channels", j::array{Channel("t1", {{"gamma", 0.2}}, {0})}}};
    result = Call(suffixed);
    Check(result.at("noise").at("evaluation") == "exact_channels" && result.at("results").at(0).at("sampling_strategy") == "terminal_v1" &&
              result.at("results").at(0).at("realizations") == 1,
          "A Kraus instruction in a checkpoint suffix was not evaluated exactly");
    auto idle = Request("checkpoint_batch", 2, "h q[0]; h q[1];", propagator);
    idle["suffixes"] = j::array{Request("execute", 2, "ry(0.3) q[0]; measure q->c;", propagator).at("circuit")};
    idle["noise"] = j::object{{"channels", j::array{Channel("depolarizing", {{"probability", 0.1}}, {0}), Channel("t1", {{"gamma", 0.3}}, {1})}}};
    result = Call(idle);
    Check(result.at("noise").at("evaluation") == "exact_channels" && !result.at("noise").at("stochastic_noise").as_bool() &&
              result.at("noise").at("approximations").as_array().empty() && result.at("results").at(0).at("realizations") == 1,
          "Relaxation that no checkpoint suffix draws kept its trajectories");
    idle["suffixes"].as_array().emplace_back(Request("execute", 2, "h q[1]; measure q->c;", propagator).at("circuit"));
    result = Call(idle);
    Check(result.at("noise").at("evaluation") == "trajectories" && approximated(result, "sampled_T1_reset") &&
              approximated(result, "finite_noise_realizations"),
          "Relaxation that a checkpoint suffix draws was not sampled");

    // The propagator holds no state: amplitude queries are refused when the
    // request is validated, with or without noise, not when it runs.
    for (const char *operation : {"amplitudes", "statevector", "inner_product", "mirror_fidelity"})
        for (const bool noisy : {false, true})
        {
            auto request = Request(operation, 1, "h q[0];", propagator);
            if (std::string(operation) == "inner_product")
            {
                const auto other = request.at("circuit");
                request["other_circuit"] = other;
            }
            if (noisy)
                request["noise"] = j::object{{"channels", j::array{Channel("depolarizing", {{"probability", 0.1}}, {0})}}};
            for (const bool validate : {true, false})
                Check(Call(request, false, validate).at("error").at("code") == "unsupported_capability",
                      "An amplitude query on the propagator was not refused");
        }
    auto probabilities = Request("probabilities", 1, "h q[0];", propagator);
    probabilities["noise"] = j::object{{"channels", j::array{Channel("depolarizing", {{"probability", 0.1}}, {0})}}};
    Check(Call(probabilities, true, true).at("valid").as_bool(), "Noisy probabilities on the propagator did not validate");
    Near(Real(Call(probabilities).at("probabilities").at(0)), 0.5);

    // A truncation threshold in effect is reported beside exact channels.
    const auto truncates = [&](const j::object &options) {
        auto request = Estimate(body, observables, Channel("depolarizing", {{"probability", 0.05}}, {0, 1}), propagator, 2);
        if (!options.empty())
            request["simulator"].as_object()["options"] = options;
        const auto output = Call(request);
        Check(output.at("noise").at("evaluation") == "exact_channels", "A truncated propagator request changed its evaluation");
        return approximated(output, "Pauli_truncation");
    };
    Check(!truncates({}) && !truncates({{"pp_coefficient_threshold", 0}}) && !truncates({{"pp_max_pauli_weight", 2}}),
          "An untruncated propagator request reported truncation");
    Check(truncates({{"pp_coefficient_threshold", 1e-3}}) && truncates({{"pp_max_pauli_weight", 1}}), "Active Pauli truncation was not reported");

    // Checkpoint counts under the legacy policy keep the per-shot replay of
    // earlier releases, which draws readout errors shot by shot; auto samples
    // the recorded state once.
    const auto replayed = [&](const char *policy, bool readout) {
        auto request = Request("checkpoint_batch", 2, "h q[0]; cx q[0],q[1];", propagator);
        auto suffix = measured(j::array{}, 2);
        if (readout)
            suffix["source"].as_array().back().as_object()["readout_error"] = 0.1;
        request["suffixes"] = j::array{suffix};
        if (policy)
            request["simulator"].as_object()["options"] = j::object{{"counts_policy", policy}};
        request["execution"].as_object()["shots"] = 256;
        const auto output = Call(request).at("results").at(0).as_object();
        int64_t total = 0;
        for (const auto &entry : output.at("counts").as_object())
            total += entry.value().as_int64();
        Check(total == 256 && (readout || output.at("counts").as_object().size() == 2), "Checkpoint counts on the propagator are wrong");
        return output.at("sampling_strategy") == "trajectory_v1";
    };
    Check(!replayed(nullptr, false) && !replayed(nullptr, true) && !replayed("multinomial_v1", true), "Automatic propagator checkpoints replayed their shots");
    Check(replayed("legacy", false) && replayed("legacy", true), "Legacy propagator checkpoints did not replay their shots");

    // Discovery lists the supported request forms even when the optional GPU plugin is absent.
    char *text = MaestroGetCapabilitiesJson();
    const auto catalog = j::parse(text).as_object();
    FreeResult(text);
    const auto lists = [&](const j::value &configurations, const char *backend) {
        for (const auto &entry : configurations.as_array())
            if (entry.at("backend") == backend && entry.at("method") == propagator)
                return true;
        return false;
    };
    const auto &capabilities = catalog.contains("capabilities") ? catalog.at("capabilities").as_object() : catalog;
    const auto advertised = [&](const char *backend) {
        return lists(capabilities.at("noise").at("exact_configurations"), backend) &&
               lists(capabilities.at("noisy_fidelity").at("exact_configurations"), backend) &&
               lists(capabilities.at("noise").at("checkpoint_prefix").at("supported_configurations"), backend);
    };
    Check(advertised("qcsim"), "Capabilities omit exact QCSim Pauli propagation");
#ifdef __linux__
    Check(advertised("gpu"), "Capabilities omit exact GPU Pauli propagation");
    const auto &requirements = capabilities.at("noise").at("gpu_plugin_requirements");
    Check(requirements.at("statevector").at("symbols") == j::array{"StateVectorApplyKrausTrajectory"} &&
              requirements.at("matrix_product_state").at("symbols") == j::array{"MPSApplyKrausTrajectory"} &&
              requirements.at("pauli_propagator").at("symbols") == j::array{"PauliPropAddReset", "PauliPropAddKrausChannel"} &&
              requirements.at("statevector").at("probe") == "MaestroSamplesQuantumChannels" &&
              requirements.at("pauli_propagator").at("probe") == "MaestroSupportsQuantumChannels",
          "GPU channel capabilities must name their runtime requirements");
#endif
}

// The extended stabilizer settings through native requests and the legacy C
// calls: QCSim's pruning (extended_stabilizer_amplitude_tolerance,
// extended_stabilizer_max_components) and Aer's approximation and sampling.
// ry(0.2)|0> = cos(0.1)|0> + sin(0.1)|1>: the |1> component has amplitude
// 0.0998, so 1 comes up with probability 0.00997 and <Z> = cos(0.2).
static void TestExtendedStabilizerSettings()
{
    const char *tolerance = "extended_stabilizer_amplitude_tolerance";
    const char *cap = "extended_stabilizer_max_components";
    const char *error = "extended_stabilizer_approximation_error";
    const char *measured = "ry(0.2) q[0]; measure q[0] -> c[0];";
    const size_t shots = 6000; // 60 ones expected, standard deviation 8
    const auto prepare = [&](const char *operation, const char *body, j::object options, const char *backend = "qcsim") {
        auto request = Request(operation, 1, body, "extended_stabilizer");
        auto &simulator = request["simulator"].as_object();
        simulator["backend"] = backend;
        simulator["options"] = std::move(options);
        if (std::string(operation) == "execute")
            request["execution"].as_object()["shots"] = shots;
        return request;
    };
    const auto ones = [](const j::object &result) {
        const auto *count = result.at("counts").as_object().if_contains("1");
        return count ? count->to_number<uint64_t>() : uint64_t{0};
    };
    const auto exact = [&](const j::object &result) { return ones(result) > 20 && ones(result) < 110; };
    const auto failure = [](const j::object &request) { return std::string(Call(request, false, true).at("error").at("code").as_string()); };

    // Pruning by tolerance and by cap. A tolerance of zero drops nothing: it
    // is the exact simulation, which QCSim's approximate policy cannot say.
    Check(exact(Call(prepare("execute", measured, {}))), "The extended stabilizer does not run exactly by default");
    Check(exact(Call(prepare("execute", measured, {{tolerance, 0.05}}))), "A tolerance below the amplitude dropped it");
    const auto pruned = Call(prepare("execute", measured, {{tolerance, 0.2}}));
    Check(ones(pruned) == 0, "A tolerance above the amplitude kept it");
    Check(pruned.at("execution_metadata").at("configured_options").as_object().contains(tolerance), "The result does not report the pruning tolerance");
    Check(ones(Call(prepare("execute", measured, {{cap, 1}}))) == 0, "A cap of one component kept two");
    Check(exact(Call(prepare("execute", measured, {{cap, 2}}))), "A cap of two components dropped one");
    Check(exact(Call(prepare("execute", measured, {{tolerance, 0}}))), "A tolerance of zero did not run exactly");
    Check(exact(Call(prepare("execute", measured, {{tolerance, 0.0}, {cap, 2}}))), "A zero tolerance with a cap of two dropped a component");
    Check(ones(Call(prepare("execute", measured, {{tolerance, 0}, {cap, 1}}))) == 0, "A zero tolerance took the cap away");

    // Estimates prune as executions do.
    const auto expectation = [&](j::object options) {
        auto request = prepare("estimate", "ry(0.2) q[0];", std::move(options));
        request["observables"] = j::array{"Z"};
        return Real(Call(request).at("expectation_values").as_array().at(0));
    };
    Near(expectation({}), std::cos(0.2));
    Near(expectation({{tolerance, 0}}), std::cos(0.2));
    Near(expectation({{tolerance, 0.05}}), std::cos(0.2));
    Near(expectation({{tolerance, 0.2}}), 1.);
    Near(expectation({{cap, 1}}), 1.);

    // Values out of range, and the settings on a method that does not read them.
    for (const auto &options : {j::object{{tolerance, 1}}, j::object{{tolerance, -0.1}}, j::object{{tolerance, "0.1"}}, j::object{{cap, 0}},
                                j::object{{cap, 1.5}}, j::object{{cap, -1}}})
        Check(failure(prepare("execute", measured, options)) == "invalid_input", "An extended stabilizer pruning value out of range was accepted");
    for (const char *method : {"statevector", "stabilizer", "matrix_product_state"})
    {
        auto request = prepare("execute", measured, {{tolerance, 0.1}});
        request["simulator"].as_object()["method"] = method;
        Check(failure(request) == "unsupported_capability", "A method without components accepted the pruning tolerance");
    }

    // Discovery.
    char *text = MaestroGetCapabilitiesJson();
    Check(text != nullptr, "Cannot read capabilities");
    const auto catalog = j::parse(text).as_object();
    FreeResult(text);
    const auto &capabilities = catalog.contains("capabilities") ? catalog.at("capabilities").as_object() : catalog;
    bool aer = false;
    for (const auto &backend : capabilities.at("backends").as_array())
        aer = aer || backend.at("name") == "aer";
    const auto option = [&](const char *name) {
        for (const auto &entry : capabilities.at("options").as_array())
            if (entry.at("name") == name)
                return entry.as_object();
        throw std::runtime_error(std::string("Capabilities lack the option ") + name);
    };
    const j::array qcsimOnly{j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}}};
    const j::array aerOnly = aer ? j::array{j::object{{"backend", "aer"}, {"method", "extended_stabilizer"}}} : j::array{};
    Check(option(tolerance).at("minimum") == 0 && option(tolerance).at("exclusiveMaximum") == 1 &&
              option(tolerance).at("supported_configurations") == qcsimOnly,
          "Capabilities misreport the pruning tolerance");
    Check(option(cap).at("minimum") == 1 && option(cap).at("supported_configurations") == qcsimOnly, "Capabilities misreport the component cap");
    Check(option(error).at("exclusiveMinimum") == 0 && option(error).at("maximum") == 1 && option(error).at("default") == 0.05 &&
              option(error).at("supported_configurations") == aerOnly,
          "Capabilities misreport Aer's approximation error");
    Check(option("extended_stabilizer_sampling_method").at("enum") == j::array{"resampled_metropolis", "metropolis", "norm_estimation"} &&
              option("extended_stabilizer_sampling_method").at("default") == "resampled_metropolis",
          "Capabilities misreport Aer's sampling methods");
    for (const auto &[name, value] :
         {std::pair{"extended_stabilizer_metropolis_mixing_time", 5000}, std::pair{"extended_stabilizer_norm_estimation_samples", 100},
          std::pair{"extended_stabilizer_norm_estimation_repetitions", 3}})
        Check(option(name).at("minimum") == 1 && option(name).at("default") == value && option(name).at("supported_configurations") == aerOnly,
              "Capabilities misreport an Aer sampling count");

    // Batched frames run exactly, so a pruned noisy run keeps scalar
    // trajectories and reports the pruning; a zero tolerance keeps the frames.
    const j::object noise{{"mode", "pauli"}, {"evaluation", "trajectories"}, {"channels", j::array{Channel("depolarizing", {{"probability", 1e-9}})}}};
    const auto noisy = [&](j::object options) {
        auto request = prepare("execute", measured, std::move(options));
        request["noise"] = noise;
        return Call(request);
    };
    const auto frames = [](const j::object &result) {
        const auto *strategy = result.at("execution_metadata").as_object().if_contains("sampling_strategy");
        return strategy && *strategy == "extended_frame_v1";
    };
    const auto reportsPruning = [](const j::object &result) {
        for (const auto &value : result.at("noise").at("approximations").as_array())
            if (value == "extended_stabilizer_pruning")
                return true;
        return false;
    };
    for (const auto &options : {j::object{}, j::object{{tolerance, 0}}})
    {
        const auto result = noisy(options);
        Check(frames(result) && !reportsPruning(result) && exact(result), "An exact noisy extended stabilizer run left the frames");
    }
    for (const auto &options : {j::object{{tolerance, 0.2}}, j::object{{cap, 1}}})
    {
        const auto result = noisy(options);
        Check(!frames(result) && reportsPruning(result) && ones(result) == 0, "A pruned noisy extended stabilizer run did not prune on trajectories");
    }
    const auto handle = [&](j::object options, std::string &code) {
        const auto request =
            j::serialize(j::object{{"schema_version", 2},
                                   {"circuit", Request("execute", 1, measured, "extended_stabilizer").at("circuit")},
                                   {"simulator", j::object{{"backend", "qcsim"}, {"method", "extended_stabilizer"}, {"options", std::move(options)}}},
                                   {"noise", noise}});
        char *message = nullptr;
        void *sampler = MaestroCreateReferenceFrameSampler(request.c_str(), &message);
        if (message)
        {
            code = std::string(j::parse(message).at("error").at("code").as_string());
            FreeResult(message);
        }
        const bool compiled = sampler != nullptr;
        if (sampler)
            MaestroDestroyReferenceFrameSampler(sampler);
        return compiled;
    };
    std::string code;
    Check(handle({}, code) && handle({{tolerance, 0}}, code), "An exact extended stabilizer frame handle did not compile");
    Check(!handle({{tolerance, 0.2}}, code) && code == "unsupported_capability", "A pruned extended stabilizer compiled to exact frames");
    Check(!handle({{cap, 8}}, code) && code == "unsupported_capability", "A capped extended stabilizer compiled to exact frames");

    // Aer has its own settings, under Aer's names. Each backend ignores the
    // other's, so a request that may run the other one is refused.
    Check(failure(prepare("execute", measured, {{error, 0.1}})) == "unsupported_capability",
          "The QCSim extended stabilizer accepted Aer's approximation error");
    if (aer)
    {
        Check(failure(prepare("execute", measured, {{tolerance, 0.1}}, "aer")) == "unsupported_capability", "Aer accepted QCSim's pruning tolerance");
        for (const auto &options :
             {j::object{{error, 0}}, j::object{{error, 1.5}}, j::object{{error, "0.1"}}, j::object{{"extended_stabilizer_sampling_method", "gibbs"}},
              j::object{{"extended_stabilizer_metropolis_mixing_time", 0}}, j::object{{"extended_stabilizer_norm_estimation_samples", 2147483648LL}},
              j::object{{"extended_stabilizer_norm_estimation_repetitions", 1.5}}})
            Check(failure(prepare("execute", measured, options, "aer")) == "invalid_input", "An Aer extended stabilizer value out of range was accepted");
        // h t h |0> gives 1 with probability sin^2(pi/8) = 0.146. The mixing
        // time and the norm estimates are cut to keep the test short: Aer's
        // defaults walk 5000 steps for a sample.
        const char *magic = "h q[0]; t q[0]; h q[0]; measure q[0] -> c[0];";
        for (const auto &options :
             {j::object{{error, 0.04}, {"extended_stabilizer_sampling_method", "metropolis"}, {"extended_stabilizer_metropolis_mixing_time", 100}},
              j::object{{"extended_stabilizer_sampling_method", "resampled_metropolis"}, {"extended_stabilizer_metropolis_mixing_time", 100}},
              j::object{{"extended_stabilizer_sampling_method", "norm_estimation"},
                        {"extended_stabilizer_norm_estimation_samples", 40},
                        {"extended_stabilizer_norm_estimation_repetitions", 2}}})
        {
            auto request = prepare("execute", magic, options, "aer");
            request["execution"].as_object()["shots"] = 200;
            Call(request, true, true);
            const auto result = Call(request);
            // 29 expected, standard deviation 5.
            Check(ones(result) > 8 && ones(result) < 60, "Aer's extended stabilizer sampled the wrong distribution under its settings");
            const auto &metadata = result.at("execution_metadata").as_object();
            Check(metadata.at("backend") == "aer" && metadata.at("method") == "extended_stabilizer", "An Aer extended stabilizer request ran elsewhere");
            for (const auto &entry : options)
                Check(metadata.at("configured_options").as_object().contains(entry.key()), "The result does not report an Aer extended stabilizer setting");
        }
        // A candidate list replaces the requested pair. One that may run the
        // other backend's extended stabilizer refuses the setting; a list
        // with both takes neither family.
        const j::object qcsimCandidate{{"backend", "qcsim"}, {"method", "extended_stabilizer"}},
            aerCandidate{{"backend", "aer"}, {"method", "extended_stabilizer"}};
        const auto listed = [&](const char *backend, j::object options, j::array candidates) {
            auto request = prepare("execute", measured, std::move(options), backend);
            request["simulator"].as_object()["selection"] = "automatic";
            request["simulator"].as_object()["candidates"] = std::move(candidates);
            return request;
        };
        Check(failure(listed("qcsim", {{tolerance, 0.1}}, {aerCandidate})) == "invalid_input", "Pruning was accepted with only Aer to run it");
        Check(failure(listed("qcsim", {{tolerance, 0.1}}, {qcsimCandidate, aerCandidate})) == "invalid_input", "Pruning was accepted with Aer as a candidate");
        Check(failure(listed("aer", {{error, 0.1}}, {qcsimCandidate})) == "invalid_input", "Aer's error was accepted with only QCSim to run it");
        Check(failure(listed("aer", {{error, 0.1}}, {aerCandidate, qcsimCandidate})) == "invalid_input", "Aer's error was accepted with QCSim as a candidate");
        Call(listed("qcsim", {{tolerance, 0.1}}, {qcsimCandidate}), true, true);
        Call(listed("aer", {{error, 0.1}}, {aerCandidate}), true, true);
        Call(listed("qcsim", {}, {qcsimCandidate, aerCandidate}), true, true);
    }

    // The legacy calls take the same keys, and a missing one restores the
    // default on a handle that had it.
    GetMaestroObjectWithMute();
    int qcsim = -1;
    for (const auto &backend : capabilities.at("backends").as_array())
        if (backend.at("name") == "qcsim")
            qcsim = backend.at("legacy_id").to_number<int>();
    const int extendedStabilizer = 5; // Simulators::SimulationType::kExtendedStabilizer

    struct Legacy
    {
        unsigned long handle = CreateSimpleSimulator(1);

        ~Legacy()
        {
            DestroySimpleSimulator(handle);
        }
    } legacy;

    Check(legacy.handle != 0 && RemoveAllOptimizationSimulatorsAndAdd(legacy.handle, qcsim, extendedStabilizer) == 1,
          "Cannot configure a legacy extended stabilizer");
    const std::string qasm = std::string("OPENQASM 2.0; qreg q[1]; creg c[1]; ") + measured;
    const auto legacyOnes = [&](j::object options, bool &accepted) {
        options["shots"] = shots;
        options["seed"] = 5;
        char *raw = SimpleExecute(legacy.handle, qasm.c_str(), j::serialize(options).c_str());
        accepted = raw != nullptr;
        if (!raw)
            return uint64_t{0};
        const auto result = j::parse(raw).as_object();
        FreeResult(raw);
        Check(result.at("method") == "extended_stabilizer", "A legacy extended stabilizer request ran another method");
        const auto *count = result.at("counts").as_object().if_contains("1");
        return count ? count->to_number<uint64_t>() : uint64_t{0};
    };
    const auto legacyExpectation = [&](j::object options, bool &accepted) {
        char *raw = SimpleEstimate(legacy.handle, "OPENQASM 2.0; qreg q[1]; ry(0.2) q[0];", "Z", j::serialize(options).c_str());
        accepted = raw != nullptr;
        if (!raw)
            return 0.;
        const auto result = j::parse(raw).as_object();
        FreeResult(raw);
        return Real(result.at("expectation_values").as_array().at(0));
    };
    bool accepted = false;
    uint64_t count = legacyOnes({}, accepted);
    Check(accepted && count > 20 && count < 110, "The legacy extended stabilizer does not run exactly by default");
    Check(legacyOnes({{tolerance, 0.2}}, accepted) == 0 && accepted, "Legacy execution ignored the pruning tolerance");
    count = legacyOnes({}, accepted);
    Check(accepted && count > 20 && count < 110, "A legacy call without the tolerance kept that of the call before");
    Check(legacyOnes({{cap, 1}}, accepted) == 0 && accepted, "Legacy execution ignored the component cap");
    count = legacyOnes({{tolerance, 0}}, accepted);
    Check(accepted && count > 20 && count < 110, "A legacy zero tolerance did not run exactly");
    Near(legacyExpectation({{tolerance, 0.2}}, accepted), 1.);
    Check(accepted, "Legacy estimation refused the pruning tolerance");
    Near(legacyExpectation({}, accepted), std::cos(0.2));
    Near(legacyExpectation({{cap, 1}}, accepted), 1.);
    for (const auto &options : {j::object{{tolerance, 1}}, j::object{{tolerance, "half"}}, j::object{{tolerance, true}}, j::object{{cap, 0}},
                                j::object{{cap, 2.5}}, j::object{{error, 0.1}}, j::object{{"extended_stabilizer_sampling_method", "metropolis"}}})
    {
        legacyOnes(options, accepted);
        Check(!accepted, "Legacy execution accepted an extended stabilizer setting it cannot honor");
        legacyExpectation(options, accepted);
        Check(!accepted, "Legacy estimation accepted an extended stabilizer setting it cannot honor");
    }
    // The refusals changed nothing.
    Near(legacyExpectation({}, accepted), std::cos(0.2));
}

void TestRequestNoiseAndOptions()
{
    TestExtendedFrameRequests();
    TestExtendedStabilizerSettings();
    TestAutomaticMixedStateNoise();
    TestPauliPropagatorExactNoise();
    TestShotRows();
    TestFrameSamplerHandle();
    TestCliffordPhaseFrames();
    TestRowSelection();
    TestLegacyCountsPolicy();
    TestMultinomialCountReplay();
    TestReadoutExecution();
    TestRoutedCheckpointSuffixes();
    TestThermalApproximation();
    TestPathIntegralNoisyProbability();
    TestBackendNoisyProbability();
    TestNoisyProbabilityDelayOrder();
    TestSingleNoisyState();
    TestEntangledChainReadout();
    TestPauliMeasurementFeedback();
    TestSampledChannelRequests();
    TestRuntimeNoiseSeeds();
    TestDeterministicChannelInstructions();
    TestLoweredChannelDraws();
    TestFixedBackendNoisyShots();
    TestNoisyEstimateResetStreams();
    const double duration = 0.3, t1 = 1, t2 = 0.6, excited = 0.1;
    auto thermal = Channel("thermal_relaxation", {{"duration", duration}, {"t1", t1}, {"t2", t2}, {"excited_population", excited}});
    auto request = Estimate("h q[0];", {"X", "Z"}, thermal);
    auto result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), std::exp(-duration / t2));
    Near(Real(result.at("expectation_values").at(1)), (1 - 2 * excited) * (1 - std::exp(-duration / t1)));
    request["simulator"].as_object()["method"] = "matrix_product_operator";
    SameExpectations(result, Call(request));

    auto two = thermal;
    two["kind"] = "thermal_relaxation_2q";
    request = Estimate("x q[0]; cx q[0],q[1];", {"ZI", "IZ"}, two, "density_matrix", 2);
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), -1 + 2 * (1 - excited) * (1 - std::exp(-duration / t1)));
    Near(Real(result.at("expectation_values").at(1)), -1);
    request = Estimate("h q[0];", {"X"}, Channel("phase_damping", {{"gamma", 0.36}}));
    Near(Real(Call(request).at("expectation_values").at(0)), 0.8);
    request = Estimate("x q[0];", {"Z"}, Channel("generalized_amplitude_damping", {{"gamma", 0.4}, {"excited_population", 0.25}}));
    Near(Real(Call(request).at("expectation_values").at(0)), -0.4);

    // Idle relaxation is applied to delay duration, not to each ordinary gate.
    request = Estimate("", {"X", "Y", "Z"}, Channel("idle", {{"t1", t1}, {"t2", t2}, {"excited_population", excited}, {"detuning_hz", 0.25}}));
    auto gate = j::object{{"name", "h"}, {"qubits", j::array{0}}};
    auto delay = j::object{{"name", "delay"}, {"qubits", j::array{0}}, {"duration", duration}};
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", 1}, {"source", j::array{gate, delay}}};
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), std::exp(-duration / t2) * std::cos(2 * std::acos(-1.0) * 0.25 * duration));
    Near(Real(result.at("expectation_values").at(2)), (1 - 2 * excited) * (1 - std::exp(-duration / t1)));
    delay["duration"] = duration / 2;
    request["circuit"].as_object()["source"] = j::array{gate, delay, delay};
    SameExpectations(result, Call(request));

    // A spectator rotation has a known effect; selecting the wrong qubit fails.
    request = Estimate("h q[1]; x q[0];", {"IX"}, Channel("crosstalk", {{"strength", 0.3}}, {0, 1}), "statevector", 2);
    Near(Real(Call(request).at("expectation_values").at(0)), std::cos(0.3));

    // One-shot noise realizations may run on several networks; each keeps its
    // own seed, so seeded counts must not depend on the worker count. Stabilizer
    // and MPS requests also accept the realization memory budget.
    for (const char *method : {"statevector", "density_matrix", "stabilizer", "matrix_product_state"})
    {
        auto noisy = Request("execute", 2, "h q[0]; cx q[0],q[1]; h q[1]; measure q->c;", method);
        noisy["execution"].as_object()["shots"] = 96;
        noisy["noise"] = j::object{{"channels", j::array{Channel("depolarizing", {{"probability", 0.2}})}}, {"seed", 31}, {"realizations", 96}};
        noisy["simulator"].as_object()["options"] = j::object{{"max_simulators", 1}, {"trajectory_max_memory_mb", 64}};
        if (std::string(method) == "matrix_product_state")
            noisy["simulator"].as_object()["options"].as_object()["max_bond_dimension"] = 4;
        const auto serial = Call(noisy).at("counts");
        noisy["simulator"].as_object()["options"].as_object()["max_simulators"] = 4;
        Check(Call(noisy).at("counts") == serial, "Parallel native noise realizations changed seeded counts");
    }
    // An explicit trajectory policy is accepted for the non-dense methods it now opts in.
    for (const char *method : {"stabilizer", "extended_stabilizer", "matrix_product_state", "matrix_product_operator"})
    {
        auto opted = Request("execute", 1, "h q[0]; measure q->c; reset q[0]; h q[0]; measure q->c;", method);
        opted["simulator"].as_object()["options"] = j::object{{"trajectory_policy", "shot_v1"}, {"max_simulators", 1}};
        const auto serial = Call(opted).at("counts");
        opted["simulator"].as_object()["options"].as_object()["max_simulators"] = 4;
        Check(Call(opted).at("counts") == serial, "An explicit trajectory policy left non-dense counts worker-dependent");
    }

    // Noise targets lie in the declared register, so a crosstalk spectator can
    // never fall outside a fixed native register, checkpoint suffixes included.
    request = Request("checkpoint_batch", 1, "h q[0];");
    request["suffixes"] = j::array{Request("execute", 1, "h q[0]; measure q->c;").at("circuit")};
    request["noise"] = j::object{{"channels", j::array{Channel("crosstalk", {{"strength", 0.3}}, {0, 1})}}, {"seed", 23}};
    for (bool validate : {false, true})
    {
        const auto error = Call(request, false, validate).at("error").as_object();
        Check(std::string(error.at("message").as_string()).find("Noise target is invalid") != std::string::npos,
              "A noise target outside the declared register was accepted");
    }

    const j::array correlated{Channel("correlated_ar1", {{"phi", 0.5}, {"sigma_eta", 0.4}}),
                              Channel("correlated_ou", {{"sigma", 0.4}, {"alpha", 2}, {"gate_time", 0.1}}),
                              Channel("correlated_ou_band", {{"sigma", 0.4}, {"alpha", 2}, {"gate_time", 0.1}}),
                              Channel("multi_correlated_ou", {{"bands", j::array{j::array{0.4, 2}, j::array{0.2, 5}}}, {"gate_time", 0.1}}),
                              Channel("one_over_f", {{"total_power", 0.2}, {"f_min", 0.1}, {"f_max", 10}, {"num_bands", 8}, {"gate_time", 0.1}})};
    for (const auto &value : correlated)
    {
        auto channel = value.as_object();
        request = Estimate("h q[0];", {"X"}, channel, "statevector");
        request["noise"].as_object()["realizations"] = 16;
        result = Call(request);
        SameExpectations(result, Call(request));
        Check(Real(result.at("expectation_values").at(0)) < 0.999, "Correlated channel had no effect");
        request["noise"].as_object()["seed"] = 24;
        Check(std::abs(Real(result.at("expectation_values").at(0)) - Real(Call(request).at("expectation_values").at(0))) > 1e-8,
              "Correlated noise seed had no effect");
        channel["after_1q"] = false;
        channel["after_2q"] = false;
        request["noise"].as_object()["channels"] = j::array{channel};
        Near(Real(Call(request).at("expectation_values").at(0)), 1);
        channel["unused_parameter"] = 1;
        request["noise"].as_object()["channels"] = j::array{channel};
        Check(Call(request, false, true).at("error").at("code") == "invalid_input", "Unknown correlated parameter accepted");
    }
    for (auto bad : j::array{Channel("thermal_relaxation", {{"duration", 1}, {"t1", 1}, {"t2", 3}}), Channel("idle", {{"t1", 0}, {"t2", 1}}),
                             Channel("correlated_ou", {{"sigma", -1}, {"alpha", 2}, {"gate_time", 0.1}}),
                             Channel("multi_correlated_ou", {{"bands", j::array{}}, {"gate_time", 0.1}}),
                             Channel("one_over_f", {{"total_power", 1}, {"f_min", 0.1}, {"f_max", 10}, {"num_bands", 0}, {"gate_time", 0.1}}),
                             Channel("crosstalk", {{"strength", 0.3}})})
    {
        request = Estimate("h q[0];", {"X"}, bad.as_object());
        Check(Call(request, false, true).at("error").at("code") == "invalid_input", "Unphysical noise accepted");
    }

    request = Estimate("h q[0];", {"X", "Z"}, Channel("pauli", {{"px", 0}, {"py", 0}, {"pz", 0.25}}), "statevector");
    request["noise"].as_object()["mode"] = "analytical";
    result = Call(request);
    Near(Real(result.at("expectation_values").at(0)), 0.5);
    Near(Real(result.at("expectation_values").at(1)), 0);
    Check(result.at("noise").at("evaluation") == "analytical_approximation", "Analytical approximation not identified");
    request["operation"] = "execute";
    request.erase("observables");
    Call(request, false, true);

    // Optimize only after channels have been placed on the original gate stream.
    for (const char *method : {"density_matrix", "matrix_product_operator", "statevector", "matrix_product_state"})
    {
        for (const auto &channel : j::array{Channel("t1", {{"gamma", 0.36}}), Channel("pauli", {{"px", 0}, {"py", 0}, {"pz", 0.25}}),
                                            Channel("coherent_rotation", {{"rx", 0.2}, {"ry", 0.1}, {"rz", 0.3}})})
        {
            request = Estimate("h q[0]; h q[0]; x q[0]; x q[0];", {"X", "Y", "Z"}, channel.as_object(), method);
            request["noise"].as_object()["realizations"] = 16;
            request["simulator"].as_object()["options"] = j::object{{"optimize_circuit", false}};
            result = Call(request);
            request["simulator"].as_object()["options"] = j::object{{"optimize_circuit", true}};
            SameExpectations(result, Call(request));
        }
    }

    // A real option effect: bond dimension two retains a Bell pair, one cannot.
    request = Request("probabilities", 2, "h q[0]; cx q[0],q[1];", "matrix_product_state");
    request["simulator"].as_object()["options"] = j::object{{"max_bond_dimension", 2}};
    result = Call(request);
    Near(Real(result.at("probabilities").at(0)), 0.5);
    Near(Real(result.at("probabilities").at(3)), 0.5);
    request["simulator"].as_object()["options"] = j::object{{"max_bond_dimension", 1}};
    Check(std::abs(Real(Call(request).at("probabilities").at(0)) - 0.5) > 0.2, "MPS bond bound had no effect");
    auto aliased = request;
    aliased["simulator"].as_object()["options"] = j::object{{"matrix_product_state_max_bond_dimension", 1}};
    Check(Call(aliased).at("probabilities") == Call(request).at("probabilities"), "Option alias changed semantics");
}
