// Native request contract for instruction-level noise, two-qubit rotations,
// observable mirror fidelity, adjoint differentiation and the result-size bound.
// No Python or GPU.
#include "../maestrolib/Interface.h"
#include <algorithm>
#include <boost/json.hpp>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
namespace j = boost::json;
void Check(bool, const char *);
void Near(double, double);
double Real(const j::value &);
j::object Request(const char *, size_t, const std::string &, const char * = "statevector", size_t = 0);
j::object Call(const j::object &, bool = true, bool = false);

namespace
{
j::object Instructions(const char *operation, size_t qubits, j::array source, const char *method = "statevector")
{
    auto request = Request(operation, qubits, "", method);
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", qubits}, {"source", std::move(source)}};
    return request;
}

j::object Gate(const char *name, j::array qubits, j::array params = {})
{
    j::object gate{{"name", name}, {"qubits", std::move(qubits)}};
    if (!params.empty())
        gate["params"] = std::move(params);
    return gate;
}

std::string ErrorCode(const j::object &response)
{
    return std::string(response.at("error").at("code").as_string().c_str());
}

uint64_t Count(const j::object &response, const char *bits)
{
    const auto &counts = response.at("counts").as_object();
    const auto *value = counts.if_contains(bits);
    return value ? value->to_number<uint64_t>() : 0;
}

void TestTwoQubitRotationInstructions()
{
    for (const char *name : {"rzz", "rxx"})
    {
        auto instructions = Instructions("estimate", 2, {Gate("h", {0}), Gate("ry", {1}, {0.4}), Gate(name, {0, 1}, {0.7})});
        auto qasm = Request("estimate", 2, std::string("h q[0]; ry(0.4) q[1]; ") + name + "(0.7) q[0],q[1];");
        const j::array observables{"XX", "YY", "ZZ", "XI", "IZ", "YZ"};
        instructions["observables"] = observables;
        qasm["observables"] = observables;
        const auto left = Call(instructions).at("expectation_values").as_array();
        const auto right = Call(qasm).at("expectation_values").as_array();
        for (size_t i = 0; i < left.size(); ++i)
            Near(Real(left[i]), Real(right[i]));
        // Conditional rotations expand into conditional gates.
        auto conditional = Gate(name, {0, 1}, {0.7});
        conditional["conditional_reg"] = 0;
        Call(Instructions("execute", 2, {conditional, Gate("measure", {0, 1})}));
    }
    auto request = Instructions("estimate", 2, {Gate("rzz", {0, 1})});
    request["observables"] = j::array{"ZZ"};
    Check(ErrorCode(Call(request, false)) == "invalid_input", "rzz without an angle was accepted");
    request = Instructions("estimate", 2, {Gate("rxx", {0}, {0.1})});
    request["observables"] = j::array{"ZZ"};
    Check(ErrorCode(Call(request, false)) == "invalid_input", "One-qubit rxx was accepted");
}

void TestInstructionNoiseFields()
{
    // Per-measurement readout flips recorded results, symmetrically or not.
    auto measure = Gate("measure", {0});
    measure["readout_error"] = 1;
    Check(Count(Call(Instructions("execute", 1, {measure})), "1") == 80, "Symmetric readout_error was not applied");
    measure["readout_error"] = j::object{{"p_meas1_prep0", 0}, {"p_meas0_prep1", 1}};
    Check(Count(Call(Instructions("execute", 1, {Gate("x", {0}), measure})), "0") == 80, "Asymmetric readout_error was not applied");
    measure["readout_error"] = j::object{{"p_meas1_prep0", 0}, {"p_meas0_prep1", 0}};
    Check(Count(Call(Instructions("execute", 1, {Gate("x", {0}), measure})), "1") == 80, "Zero readout_error changed counts");
    // A NoiseModel readout composes with the measurement's own rates.
    measure["readout_error"] = 1;
    auto composed = Instructions("execute", 1, {measure});
    composed["noise"] = j::object{{"channels", j::array{j::object{{"kind", "readout"}, {"targets", j::array{0}}, {"probability", 1}}}}};
    Check(Count(Call(composed), "0") == 80, "Model and measurement readout did not compose");

    measure["readout_error"] = 0.5;
    auto estimate = Instructions("estimate", 1, {measure});
    estimate["observables"] = j::array{"Z"};
    Check(ErrorCode(Call(estimate, false)) == "unsupported_capability", "Readout on an estimate was silently ignored");
    // Operations which remove terminal measurements still reject their readout:
    // adjoint differentiation, batched or not, and nested overlap/evolution circuits.
    for (const char *operation : {"adjoint_expectation_values", "adjoint_jacobian", "adjoint_vjp"})
    {
        auto adjoint = Instructions(operation, 1, {Gate("ry", {0}, {0.4}), measure});
        adjoint["observables"] = j::array{"Z"};
        if (std::string(operation) == "adjoint_vjp")
            adjoint["cotangents"] = j::array(1, j::array{1});
        for (const bool validate : {false, true})
            Check(ErrorCode(Call(adjoint, false, validate)) == "unsupported_capability", "Readout on an adjoint operation was silently ignored");
        const j::object batch{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{adjoint}}};
        Check(ErrorCode(Call(batch, false)) == "unsupported_capability", "Readout in a batched adjoint operation was silently ignored");
    }
    const auto measured = Instructions("estimate", 1, {Gate("ry", {0}, {0.4}), measure}).at("circuit");
    const auto unannotated = Instructions("estimate", 1, {Gate("ry", {0}, {0.4}), Gate("measure", {0})}).at("circuit");
    auto overlap = Instructions("inner_product", 1, {Gate("ry", {0}, {0.4})});
    auto evolve = Instructions("incremental_evolve", 1, {Gate("ry", {0}, {0.4})});
    evolve["steps"] = j::array{1};
    evolve["observables"] = j::array{"Z"};
    for (auto *nested : {&overlap, &evolve})
    {
        const char *field = nested == &overlap ? "other_circuit" : "step_circuit";
        (*nested)[field] = measured;
        for (const bool validate : {false, true})
            Check(ErrorCode(Call(*nested, false, validate)) == "unsupported_capability", "Readout in a nested circuit was silently ignored");
        // A terminal measurement without readout is still removed and accepted.
        (*nested)[field] = unannotated;
        Call(*nested);
    }
    for (const auto &value : {j::value(1.5), j::value(-0.1), j::value("0.1"), j::value(j::object{{"p_meas1_prep0", 0.1}})})
    {
        measure["readout_error"] = value;
        Check(ErrorCode(Call(Instructions("execute", 1, {measure}), false)) == "invalid_input", "Invalid readout_error was accepted");
    }
    auto gate = Gate("x", {0});
    gate["readout_error"] = 0.1;
    Check(ErrorCode(Call(Instructions("execute", 1, {gate}), false)) == "invalid_input", "readout_error on a gate was accepted");

    // Noise models skip noiseless gates, including expanded rotations.
    const j::object flip{{"realizations", 4}, {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 1}}}}};
    auto noisy = Instructions("execute", 1, {Gate("x", {0}), Gate("measure", {0})});
    noisy["noise"] = flip;
    Check(Count(Call(noisy), "0") == 80, "Gate noise was not applied");
    gate = Gate("x", {0});
    gate["noiseless"] = true;
    noisy = Instructions("execute", 1, {gate, Gate("measure", {0})});
    noisy["noise"] = flip;
    Check(Count(Call(noisy), "1") == 80, "A noiseless gate received gate noise");
    gate["noiseless"] = false;
    noisy = Instructions("execute", 1, {gate, Gate("measure", {0})});
    noisy["noise"] = flip;
    Check(Count(Call(noisy), "0") == 80, "noiseless=false exempted a gate");
    measure = Gate("measure", {0});
    measure["noiseless"] = true;
    Check(ErrorCode(Call(Instructions("execute", 1, {measure}), false)) == "invalid_input", "noiseless on a measurement was accepted");
    gate["noiseless"] = 1;
    Check(ErrorCode(Call(Instructions("execute", 1, {gate}), false)) == "invalid_input", "A non-boolean noiseless was accepted");
}

void TestPauliChannelInstructions()
{
    const auto channel = [](j::array probabilities, j::array qubits = {0}) {
        return j::object{{"name", "pauli_channel"}, {"qubits", std::move(qubits)}, {"probabilities", std::move(probabilities)}};
    };
    // Mixed-state methods apply the channel exactly, without a noise block.
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto estimate = Instructions("estimate", 1, {channel({0.25, 0.25, 0.25, 0.25})}, method);
        estimate["observables"] = j::array{"Z"};
        Near(Real(Call(estimate).at("expectation_values").at(0)), 0);
        Check(Count(Call(Instructions("execute", 1, {channel({0, 1, 0, 0}), Gate("measure", {0})}, method)), "1") == 80, "Exact Pauli channel was not applied");
    }
    // A backend with channel trajectories draws one branch per shot. A tensor
    // network can draw this Pauli at noise injection, once per realization.
    for (const char *method : {"statevector", "matrix_product_state", "path_integral", "tensor_network"})
    {
        auto execute = Instructions("execute", 1, {channel({0.5, 0.5, 0, 0}), Gate("measure", {0})}, method);
        if (std::string(method) == "tensor_network")
            Check(ErrorCode(Call(execute, false)) == "unsupported_capability", "Pure-state channel ran without sampling");
        else
        {
            const auto plain = Call(execute);
            Check(Count(plain, "0") + Count(plain, "1") == 80 && Count(plain, "0") > 20 && Count(plain, "1") > 20,
                  "A channel was not drawn per shot by a method that samples channels");
        }
        execute["noise"] = j::object{{"realizations", 80}};
        const auto response = Call(execute);
        Check(Count(response, "0") + Count(response, "1") == 80 && Count(response, "0") > 20 && Count(response, "1") > 20,
              "Sampled Pauli channel did not mix outcomes");
        Check(response.at("noise").at("evaluation") == "trajectories", "Pauli sampling was not reported as trajectories");
    }
    // Two-qubit channel order: base-4 digit k selects the Pauli on qubits[k].
    j::array xi(16, 0.0);
    xi[1] = 1.0; // XI: X on qubits[0]
    Check(Count(Call(Instructions("execute", 2, {channel(xi, {1, 0}), Gate("measure", {0, 1})}, "density_matrix")), "01") == 80,
          "Two-qubit Pauli channel order changed");

    for (const auto &bad : {j::array{0.5, 0.6, 0, 0}, j::array{1, 0, 0}, j::array{-0.1, 1.1, 0, 0}})
        Check(ErrorCode(Call(Instructions("execute", 1, {channel(bad)}, "density_matrix"), false)) == "invalid_input",
              "Invalid Pauli probabilities were accepted");
    auto conditional = channel({1, 0, 0, 0});
    conditional["conditional_reg"] = 0;
    Check(ErrorCode(Call(Instructions("execute", 1, {conditional}, "density_matrix"), false)) == "invalid_input", "Conditional channel was accepted");
    // A Kraus channel whose branches need the state (amplitude damping, here
    // of |1> with probability 0.36) is sampled by the methods that sample
    // channels and refused by the other pure-state methods. One that is a
    // mixture of unitaries is drawn at injection by any of them.
    const j::object damping{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::array{1, 0, 0, 0.8}, j::array{0, 0.6, 0, 0}}}};
    auto kraus = Instructions("execute", 1, {Gate("x", {0}), damping, Gate("measure", {0})}, "tensor_network");
    kraus["noise"] = j::object{{"realizations", 4}};
    Check(ErrorCode(Call(kraus, false)) == "unsupported_capability", "A Kraus channel that needs the state was sampled by a method that cannot");
    for (const char *method : {"statevector", "matrix_product_state", "path_integral"})
    {
        kraus["simulator"].as_object()["method"] = method;
        const auto sampled = Call(kraus);
        Check(Count(sampled, "0") + Count(sampled, "1") == 80 && Count(sampled, "0") > 10 && Count(sampled, "1") > 30,
              "A Kraus channel was not sampled from the state");
    }
    auto flip = Instructions("execute", 1,
                             {j::object{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array(1, j::array{0, 1, 1, 0})}}, Gate("measure", {0})},
                             "path_integral");
    flip["noise"] = j::object{{"realizations", 4}};
    Check(Count(Call(flip), "1") == 80, "A unitary Kraus channel did not apply the supplied flip");
    // Exact model noise keeps circuit channels: bit flip 0.1 after x, then a
    // Kraus flip with probability 0.36, gives <Z> = -(0.8)(0.28).
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto exact =
            Instructions("estimate", 1,
                         {Gate("x", {0}),
                          j::object{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::array{0.8, 0, 0, 0.8}, j::array{0, 0.6, 0.6, 0}}}}},
                         method);
        exact["observables"] = j::array{"Z"};
        exact["noise"] =
            j::object{{"evaluation", "exact"}, {"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.1}}}}};
        Near(Real(Call(exact).at("expectation_values").at(0)), -0.8 * 0.28);
    }
    // An empty noise model still needs channels from somewhere.
    auto empty = Instructions("execute", 1, {Gate("x", {0}), Gate("measure", {0})});
    empty["noise"] = j::object{{"realizations", 4}};
    Check(ErrorCode(Call(empty, false)) == "invalid_input", "An empty noise block without circuit channels was accepted");
    empty["noise"] = j::object{{"channels", j::array{}}};
    Check(ErrorCode(Call(empty, false)) == "invalid_input", "An empty channel list without circuit channels was accepted");
}

void TestObservableMirrorFidelity()
{
    const std::string body = "h q[0]; cx q[0],q[1]; rx(0.3) q[1]; ry(0.8) q[0];";
    auto request = Request("mirror_fidelity", 2, body);
    Near(Real(Call(request).at("fidelity")), 1);
    request["observables"] = j::array{"ZZ", "ZI", "XX", "IZ"};
    auto response = Call(request);
    const auto &values = response.at("expectation_values").as_array();
    Check(values.size() == 4 && !response.contains("fidelity"), "Observable mirror fidelity has the wrong shape");
    Near(Real(values[0]), 1);
    Near(Real(values[1]), 1);
    Near(Real(values[2]), 0);
    Near(Real(values[3]), 1);
    request = Request("mirror_fidelity", 2, body, "matrix_product_state");
    request["observables"] = j::array{"ZZ"};
    Near(Real(Call(request).at("expectation_values").at(0)), 1);
    request["observables"] = j::array{"ZZZ"};
    Check(ErrorCode(Call(request, false)) == "invalid_input", "A mismatched mirror observable was accepted");

    // Mirror expectations need no pure-state overlap, so mixed-state methods
    // evaluate them as Python does. Plain mirror fidelity remains pure-state only.
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        request = Request("mirror_fidelity", 2, body, method);
        request["observables"] = j::array{"ZZ", "ZI", "XX", "IZ"};
        const auto mixed = Call(request).at("expectation_values").as_array();
        Check(mixed.size() == 4, "Mixed-state mirror observables have the wrong shape");
        Near(Real(mixed[0]), 1);
        Near(Real(mixed[1]), 1);
        Near(Real(mixed[2]), 0);
        Near(Real(mixed[3]), 1);
        Call(request, true, true);
        request.erase("observables");
        Check(ErrorCode(Call(request, false)) == "unsupported_capability", "Mixed-state mirror fidelity was accepted");
    }
}

void TestUnitaryPreparationValidation()
{
    auto measured = Request("inner_product", 2, "h q[0]; measure q[0] -> c[0]; x q[1];");
    measured["other_circuit"] = Request("inner_product", 2, "x q[1];").at("circuit");
    Near(Real(Call(measured).at("inner_product").at(0)), 1.0 / std::sqrt(2.0));
    std::swap(measured.at("circuit"), measured.at("other_circuit"));
    Near(Real(Call(measured).at("inner_product").at(0)), 1.0 / std::sqrt(2.0));

    auto mirror = Request("mirror_fidelity", 2, "h q[0]; measure q[0] -> c[0]; x q[1];");
    Near(Real(Call(mirror).at("fidelity")), 1.0);
    mirror["observables"] = j::array{"ZZ"};
    Near(Real(Call(mirror).at("expectation_values").at(0)), 1.0);

    auto channel = Gate("pauli_channel", {0});
    channel["probabilities"] = j::array{0, 1, 0, 0};
    const auto invalidChannel = Instructions("mirror_fidelity", 2, {Gate("x", {0}), channel}).at("circuit");
    const auto invalidMeasurement = Request("mirror_fidelity", 2, "h q[0]; measure q[0] -> c[0]; cx q[0],q[1];").at("circuit");
    const auto invalidReset = Request("inner_product", 2, "x q[0]; reset q[0];").at("circuit");
    const auto rejected = [](const j::object &request, const char *name) {
        for (bool validate : {true, false})
        {
            const auto response = Call(request, false, validate);
            Check(ErrorCode(response) == "unsupported_capability", "Non-unitary preparation returned the wrong error code");
            const auto &message = response.at("error").at("message").as_string();
            Check(message.find(name) != j::string::npos, "Error did not identify the unsupported operation");
            Check(message.find("unitary preparation") != j::string::npos && message.find("SimulationType") == j::string::npos,
                  "Overlap and mirror diagnostics should explain the preparation requirement without suggesting a simulator change");
        }
    };
    mirror["circuit"] = invalidMeasurement;
    rejected(mirror, "measurement");
    mirror.erase("observables");
    mirror["circuit"] = Request("mirror_fidelity", 2, "h q[0]; measure q[0] -> c[0]; if(c==1) measure q[1] -> c[1];").at("circuit");
    rejected(mirror, "conditional measurement");
    mirror["circuit"] = invalidChannel;
    rejected(mirror, "channel");
    auto overlap = Request("inner_product", 2, "x q[0];");
    overlap["other_circuit"] = invalidReset;
    rejected(overlap, "reset");
    std::swap(overlap.at("circuit"), overlap.at("other_circuit"));
    rejected(overlap, "reset");
}

double Expectation(const std::string &body, const char *observable)
{
    auto request = Request("estimate", 2, body);
    request["observables"] = j::array{observable};
    return Real(Call(request).at("expectation_values").at(0));
}

void TestAdjointDifferentiation()
{
    const auto body = [](double a, double b, double c) {
        return "ry(" + std::to_string(a) + ") q[0]; cx q[0],q[1]; rz(" + std::to_string(b) + ") q[1]; rx(" + std::to_string(c) + ") q[1];";
    };
    const double params[3] = {0.4, 0.2, 0.9};
    auto request = Request("adjoint_jacobian", 2, body(params[0], params[1], params[2]));
    request["observables"] = j::array{"ZI", j::object{{"terms", j::array{j::array{0.5, "ZZ"}, j::array{2, "XI"}}}}, j::object{{"probabilities", j::array{1}}}};
    const auto response = Call(request);
    Check(response.at("num_parameters").to_number<int>() == 3 && response.at("num_values").to_number<int>() == 4, "Adjoint shape metadata changed");
    Check(response.at("circuit_parameters").as_array().size() == 3, "Circuit parameters were not reported");
    const auto &jacobian = response.at("jacobian").at(0).as_array();
    // Central differences of the native estimate agree with the adjoint sweep.
    const double h = 1e-5;
    for (size_t k = 0; k < 3; ++k)
    {
        double plus[3] = {params[0], params[1], params[2]}, minus[3] = {params[0], params[1], params[2]};
        plus[k] += h;
        minus[k] -= h;
        const auto fd = [&](const char *pauli) {
            return (Expectation(body(plus[0], plus[1], plus[2]), pauli) - Expectation(body(minus[0], minus[1], minus[2]), pauli)) / (2 * h);
        };
        Check(std::abs(fd("ZI") - Real(jacobian[0].at(k))) < 1e-6, "Adjoint Jacobian differs from finite differences");
        Check(std::abs(0.5 * fd("ZZ") + 2 * fd("XI") - Real(jacobian[1].at(k))) < 1e-6, "Weighted observable Jacobian differs");
        // P(q1=1) = (1 - <IZ>) / 2.
        Check(std::abs(-0.5 * fd("IZ") - Real(jacobian[3].at(k))) < 1e-6, "Probability Jacobian differs");
    }

    request = Request("adjoint_expectation_values", 2, body(params[0], params[1], params[2]));
    request["observables"] = j::array{"ZI"};
    request["parameter_rows"] = j::array{j::array{0, 0, 0}, j::array{std::acos(-1.0), 0, 0}};
    const auto rows = Call(request).at("expectation_values").as_array();
    Near(Real(rows[0].at(0)), 1);
    Near(Real(rows[1].at(0)), -1);

    request = Request("adjoint_vjp", 2, body(params[0], params[1], params[2]));
    request["observables"] = j::array{"ZI", j::object{{"terms", j::array{j::array{0.5, "ZZ"}, j::array{2, "XI"}}}}};
    request["cotangents"] = j::array(1, j::array{2, -1});
    const auto vjp = Call(request).at("vjp").at(0).as_array();
    for (size_t k = 0; k < 3; ++k)
        Near(Real(vjp[k]), 2 * Real(jacobian[0].at(k)) - Real(jacobian[1].at(k)));

    // Validation reports shapes; malformed requests fail before computation.
    request = Request("adjoint_jacobian", 2, body(params[0], params[1], params[2]));
    request["observables"] = j::array{"ZI", j::object{{"probabilities", j::array{0, 1}}}};
    const auto validated = Call(request, true, true);
    Check(validated.at("valid").as_bool() && validated.at("num_values").to_number<int>() == 5, "Adjoint validation lost its shape");
    const auto rejected = [&](j::object document, const char *code, const char *message) {
        Check(ErrorCode(Call(document, false, true)) == code, message);
        Check(ErrorCode(Call(document, false)) == code, message);
    };
    auto bad = request;
    bad["parameter_rows"] = j::array(1, j::array{1, 2});
    rejected(bad, "invalid_input", "A short parameter row was accepted");
    bad = request;
    bad["operation"] = "adjoint_vjp";
    rejected(bad, "invalid_input", "A VJP without cotangents was accepted");
    bad["cotangents"] = j::array(1, j::array{1, 0});
    rejected(bad, "invalid_input", "Short cotangents were accepted");
    bad = request;
    bad["max_output_elements"] = 4;
    rejected(bad, "invalid_input", "Adjoint output ignored max_output_elements");
    bad = request;
    bad["observables"] = j::array{j::object{{"probabilities", j::array{0, 0}}}};
    rejected(bad, "invalid_input", "Repeated probability qubits were accepted");
    bad["observables"] = j::array{j::object{{"terms", j::array{}}}};
    rejected(bad, "invalid_input", "An empty weighted observable was accepted");
    bad["observables"] = j::array{j::object{{"terms", j::array(1, j::array{1, "Z"})}}};
    rejected(bad, "invalid_input", "A short Pauli term was accepted");
    bad = request;
    bad["cotangents"] = j::array(1, j::array{1});
    rejected(bad, "invalid_input", "cotangents were accepted by a Jacobian");
    bad = request;
    bad["simulator"].as_object()["method"] = "matrix_product_state";
    rejected(bad, "unsupported_capability", "Adjoint differentiation accepted MPS");
    bad = request;
    bad["noise"] = j::object{{"channels", j::array{j::object{{"kind", "bit_flip"}, {"targets", j::array{0}}, {"probability", 0.1}}}}};
    rejected(bad, "unsupported_capability", "Adjoint differentiation accepted noise");
    bad = Request("adjoint_jacobian", 2, "measure q[0] -> c[0]; rx(0.1) q[0];");
    bad["observables"] = j::array{"ZI"};
    rejected(bad, "invalid_input", "Adjoint differentiation accepted a mid-circuit measurement");
    bad = request;
    bad["operation"] = "estimate";
    bad["parameter_rows"] = j::array(1, j::array{1, 2, 3});
    bad["observables"] = j::array{"ZI"};
    rejected(bad, "invalid_input", "parameter_rows was accepted by estimate");

    // Terminal measurements are ignored, as for estimate, and batches work.
    request = Request("adjoint_jacobian", 1, "rx(0.1) q[0]; measure q[0] -> c[0];");
    request["observables"] = j::array{"Z"};
    Near(Real(Call(request).at("jacobian").at(0).at(0).at(0)), -std::sin(0.1));
    const j::object batch{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{request}}};
    Near(Real(Call(batch).at("results").at(0).at("expectation_values").at(0).at(0)), std::cos(0.1));
}

std::string RawRun(const j::object &request)
{
    char *result = MaestroRunRequestJson(j::serialize(request).c_str());
    Check(result != nullptr, "Null native result");
    std::string output(result);
    FreeResult(result);
    return output;
}

// One-shot counts of an all-|0> register: one key of `clbits` characters, so the
// serialized result grows by exactly one byte per classical bit.
j::object WideCounts(size_t qubits, size_t clbits, size_t shots)
{
    j::array source;
    for (size_t q = 0; q < qubits; ++q)
        source.emplace_back(j::object{{"name", "h"}, {"qubits", j::array{q}}});
    for (size_t q = 0; q < qubits; ++q)
        source.emplace_back(j::object{{"name", "measure"}, {"qubits", j::array{q}}, {"clbits", j::array{q}}});
    auto request = Request("execute", qubits, "");
    request["circuit"] = j::object{{"format", "instructions"}, {"num_qubits", qubits}, {"num_clbits", clbits}, {"source", std::move(source)}};
    request["execution"] = j::object{{"shots", shots}, {"seed", 7}};
    return request;
}

// max_result_bytes bounds the whole emitted document. Member results are checked
// before the batch envelope and "ok" are added, so a result just under the limit
// must still be refused once that envelope would take it over.
void TestResultEnvelopeLimit(uint64_t limit)
{
    // Distinct outcomes of eight random qubits, each one a 1e6-bit counts key.
    const auto keys = Call(WideCounts(8, 8, 256)).at("counts").as_object().size();
    const size_t clbits = std::min<size_t>(1000000, (limit - 600000) / keys);
    auto bulk = WideCounts(8, clbits, 256);
    j::object batch{{"schema_version", 2}, {"operation", "batch"}, {"requests", j::array{bulk, WideCounts(1, 1, 1)}}};
    size_t tune = 1;
    bool boundary = false;
    for (int attempt = 0; attempt < 12 && !boundary; ++attempt)
    {
        Check(tune >= 1 && tune <= 1000000, "Result-limit probe left the classical register range");
        batch["requests"].as_array()[1] = WideCounts(1, tune, 1);
        const auto output = RawRun(batch);
        Check(output.size() <= limit, "A native result exceeded max_result_bytes");
        const auto value = j::parse(output).as_object();
        if (value.at("ok").as_bool())
        {
            // Aim the member results at the middle of the envelope's overhang.
            const auto results = j::serialize(value.at("results")).size();
            const auto envelope = output.size() - results;
            const auto target = static_cast<int64_t>(limit - envelope / 2);
            tune = static_cast<size_t>(static_cast<int64_t>(tune) + target - static_cast<int64_t>(results));
            continue;
        }
        const std::string message(value.at("error").at("message").as_string().c_str());
        boundary = message == "Result exceeds native result limit";
        Check(boundary || message == "Batch results exceed native result limit", "Unexpected result-limit failure");
        if (!boundary)
            tune -= std::min<size_t>(tune - 1, 64);
    }
    Check(boundary, "The result-envelope limit was never exercised");
}

// Mixed-state counterparts of inner_product and noisy_fidelity read the prepared
// density matrix or MPO directly; pure-state methods reject them.
void TestMixedStateQueries()
{
    const double h = std::sqrt(0.5);
    for (const char *method : {"density_matrix", "matrix_product_operator"})
    {
        auto fidelity = Request("fidelity_with_statevector", 2, "h q[0]; cx q[0],q[1];", method);
        fidelity["target_statevector"] = j::array{j::array{h, 0}, j::array{0, 0}, j::array{0, 0}, j::array{h, 0}};
        Near(Real(Call(fidelity).at("fidelity")), 1);
        fidelity["target_statevector"] = j::array{j::array{1, 0}, j::array{0, 0}, j::array{0, 0}, j::array{0, 0}};
        Near(Real(Call(fidelity).at("fidelity")), 0.5);
        Call(fidelity, true, true);
        fidelity["target_statevector"] = j::array{j::array{1, 0}, j::array{1, 0}, j::array{0, 0}, j::array{0, 0}};
        Check(ErrorCode(Call(fidelity, false)) == "invalid_input", "An unnormalized target statevector was accepted");
        fidelity["target_statevector"] = j::array(1, j::array{1, 0});
        Check(ErrorCode(Call(fidelity, false)) == "invalid_input", "A target statevector of the wrong size was accepted");

        auto overlap = Request("density_matrix_overlap", 1, "h q[0];", method);
        overlap["other_circuit"] = Request("estimate", 1, "h q[0];").at("circuit");
        Near(Real(Call(overlap).at("overlap").as_array()[0]), 1);
        overlap["other_circuit"] = Request("estimate", 1, "x q[0];").at("circuit");
        Near(Real(Call(overlap).at("overlap").as_array()[0]), 0.5);
        Call(overlap, true, true);
    }
    auto pure = Request("fidelity_with_statevector", 1, "h q[0];");
    pure["target_statevector"] = j::array{j::array{1, 0}, j::array{0, 0}};
    Check(ErrorCode(Call(pure, false)) == "unsupported_capability", "A pure-state fidelity_with_statevector was accepted");
    auto misplaced = Request("execute", 1, "h q[0];");
    misplaced["target_statevector"] = j::array{j::array{1, 0}, j::array{0, 0}};
    Check(ErrorCode(Call(misplaced, false)) == "invalid_input", "target_statevector on execute was accepted");
}

void TestChannelDiagnostics(const j::object &capabilities)
{
    const j::object damping{{"name", "kraus"}, {"qubits", j::array{0}}, {"operators", j::array{j::array{1, 0, 0, 0.8}, j::array{0, 0.6, 0, 0}}}};
    const j::object pauli{{"name", "pauli_channel"}, {"qubits", j::array{0}}, {"probabilities", j::array{0.25, 0.25, 0.25, 0.25}}};
    for (const auto &entry : capabilities.at("backends").as_array())
    {
        const auto name = entry.at("name").as_string();
        if (name != "qcsim" && name != "composite_qcsim" && name != "aer" && name != "composite_aer")
            continue;
        for (const auto &method : entry.at("methods").as_array())
        {
            if (method != "statevector" && method != "matrix_product_state" && method != "path_integral")
                continue;
            for (const auto &channel : {damping, pauli})
            {
                auto request = Instructions("validate", 1, {Gate("x", {0}), channel});
                request["simulator"] = j::object{{"backend", name}, {"method", method}};
                Check(Call(request).at("valid").as_bool(), "Standalone validation rejected a channel-capable simulator");
                request["operation"] = "execute";
                Check(Call(request, true, true).at("valid").as_bool(), "Validation of the executable request disagreed");
            }
        }
    }
    for (const auto &channel : {damping, pauli})
        Check(ErrorCode(Call(Instructions("validate", 1, {channel}, "tensor_network"), false)) == "unsupported_capability",
              "Standalone validation accepted a channel the fixed backend cannot execute");

    auto mps = Instructions("diagnostics", 1, {Gate("x", {0}), damping}, "matrix_product_state");
    mps["diagnostics"] = j::array{"operator_expectation", "tensor_statistics"};
    mps["simulator"].as_object()["options"] = j::object{{"tensor_cut_statistics", true}, {"mps_environment_cache_bytes", 0}};
    mps["expectation_operators"] = j::array{j::object{{"qubit", 0}, {"matrix", j::array{1, 0, 0, -1}}}};
    Call(mps, true, true);
    auto bell = Instructions("diagnostics", 2, {Gate("h", {0}), Gate("cx", {0, 1})}, "matrix_product_state");
    bell["diagnostics"] = j::array{"tensor_statistics"};
    auto &settings = bell["simulator"].as_object()["options"].emplace_object();
    settings["tensor_cut_statistics"] = true;
    const auto stats = Call(bell).at("tensor_statistics").as_object();
    Check(Real(stats.at("peak_bond")) >= 2 && Real(stats.at("cuts")) > 0, "MPS peak or cut statistics missing");
    settings["tensor_track_peak_bond"] = false;
    settings["tensor_cut_statistics"] = false;
    const auto untracked = Call(bell).at("tensor_statistics").as_object();
    Check(!untracked.contains("peak_bond") && !untracked.contains("cuts"), "Disabled tensor diagnostics should be omitted");
    auto population = Instructions("state_probability", 1, {Gate("x", {0}), damping}, "matrix_product_state");
    population["target_state"] = "1";
    bool sawGround = false, sawExcited = false;
    for (unsigned int seed = 0; seed < 20; ++seed)
    {
        mps["execution"].as_object()["seed"] = seed;
        population["execution"].as_object()["seed"] = seed;
        const auto result = Call(mps);
        Near(Real(result.at("tensor_statistics").at("squared_norm")), 1.);
        Near(Real(result.at("tensor_statistics").at("cuts")), 0.);
        const auto z = Real(result.at("operator_expectation").at(0));
        Near(z, 1 - 2 * Real(Call(population).at("probability")));
        Near(std::abs(z), 1);
        sawGround |= z > 0;
        sawExcited |= z < 0;
        Check(result.at("execution_metadata").at("stochastic_execution").as_bool(), "MPS diagnostic omitted its channel draw");
    }
    Check(sawGround && sawExcited, "MPS diagnostics did not report both damping branches");

    for (const char *backend : {"qcsim", "gpu", "aer"})
    {
        const auto &backends = capabilities.at("backends").as_array();
        if (std::none_of(backends.begin(), backends.end(), [&](const auto &entry) { return entry.at("name") == backend; }))
            continue;
        auto density = Instructions("diagnostics", 2, {Gate("x", {0}), damping, Gate("h", {1}), Gate("s", {1})}, "density_matrix");
        density["simulator"].as_object()["backend"] = backend;
        for (const char *action : {"restore_trace", "hermitize"})
        {
            density["maintenance"] = j::array{action};
            for (bool validate : {true, false})
                Check(ErrorCode(Call(density, false, validate)) == "unsupported_capability", "A density matrix accepted MPO maintenance");
        }
        density.erase("maintenance");
        if (std::string(backend) != "aer")
            continue;
        for (const char *precision : {"single", "double"})
        {
            density["simulator"].as_object()["options"] = j::object{{"precision", precision}};
            const auto defaults = Call(density);
            Check(std::abs(Real(defaults.at("trace").at(0)) - 1.) < 1e-6 && std::abs(Real(defaults.at("purity")) - 0.5392) < 1e-6,
                  "Default Aer diagnostics failed on a damped state");
            auto details = density;
            details["diagnostics"] = j::array{"trace_of_square", "hermiticity_residual", "is_hermitian", "partial_trace"};
            details["keep_qubits"] = j::array{1, 0};
            Call(details, true, true);
            const auto measured = Call(details);
            Check(std::abs(Real(measured.at("trace_of_square").at(0)) - 0.5392) < 1e-6 && Real(measured.at("hermiticity_residual")) < 1e-9 &&
                      measured.at("is_hermitian").as_bool(),
                  "Aer mixed-state diagnostics disagree on a damped Hermitian state");
            const auto &matrix = measured.at("partial_trace").at("row_major");
            Check(std::abs(Real(matrix.at(1).at(1)) + 0.18) < 1e-6 && std::abs(Real(matrix.at(11).at(1)) + 0.32) < 1e-6,
                  "Aer partial trace changed the qubit order or conjugated the off-diagonal entries");
            details["keep_qubits"] = j::array{1};
            const auto reduced = Call(details).at("partial_trace").as_object();
            Check(reduced.at("dimension") == 2 && std::abs(Real(reduced.at("row_major").at(1).at(1)) + 0.5) < 1e-6,
                  "Aer partial trace lost the kept qubit's coherence");
            details["max_output_elements"] = 3;
            Check(ErrorCode(Call(details, false, true)) == "invalid_input", "Aer partial trace ignored the output limit");
        }
    }
}

#ifndef NO_QISKIT_AER
void TestAerMpsSnapshotShots()
{
    auto request = Request("execute", 4,
                           "h q[0]; cx q[0],q[2]; h q[1]; cx q[1],q[3]; measure q[0]->c[0]; cx q[1],q[2]; "
                           "measure q[1]->c[1]; measure q[2]->c[2]; measure q[3]->c[3];",
                           "matrix_product_state");
    request["simulator"].as_object()["backend"] = "aer";
    request["simulator"].as_object()["options"] = j::object{{"max_bond_dimension", 2}, {"max_simulators", 1}};
    request["execution"] = j::object{{"shots", 512}, {"seed", 57}};
    for (bool rows : {false, true})
    {
        request["execution"].as_object()["return_samples"] = rows;
        const auto result = Call(request);
        const char *field = rows ? "samples" : "counts";
        Check(result.at(field) == Call(request).at(field), "Aer MPS snapshot shots did not replay with the same seed");
        std::map<std::string, size_t> counts;
        if (rows)
            for (const auto &row : result.at("samples").as_array())
                ++counts[std::string(row.as_string())];
        else
            for (const auto &entry : result.at("counts").as_object())
                counts[std::string(entry.key())] = entry.value().to_number<size_t>();
        // In classical-bit order the measurement row is (a, b, a XOR b, b), with two independent fair bits.
        for (const char *row : {"0000", "0111", "1010", "1101"})
            Check(std::abs(static_cast<double>(counts[row]) / 512 - .25) < .10, "Aer MPS snapshot changed a Bell-pair branch across shots");
        Check(counts.size() == 4, "Aer MPS snapshot produced an unexpected measurement row");
    }
}

void TestAerMpsPrefixAtExecutionWidth()
{
    // The long-range Bell pair rules out both the isolated-wire and fixed-layout rank optimizations.
    // At the template register's smaller width, a bond cap of two would appear to permit terminal sampling.
    auto request = Request("execute", 5,
                           "h q[0]; cx q[0],q[3]; measure q[0]->c[0]; x q[1]; "
                           "measure q[1]->c[1]; measure q[2]->c[2]; measure q[3]->c[3]; measure q[4]->c[4];",
                           "matrix_product_state");
    auto &simulator = request["simulator"].as_object();
    simulator["backend"] = "aer";
    for (int workers : {1, 2})
    {
        simulator["options"] = j::object{{"max_bond_dimension", 2}, {"max_simulators", workers}};
        const auto result = Call(request);
        const auto low = Count(result, "01000"), high = Count(result, "11010");
        Check(low && high && low + high == 80, "Capped Aer MPS skipped the X after measuring one qubit of a Bell pair");
    }
}
#endif

// The outcomes of a checkpoint prefix's measurements are not returned, so
// readout on them is refused; suffix measurements still apply it.
void TestCheckpointPrefixReadout()
{
    auto measure = Gate("measure", {0});
    measure["readout_error"] = 1;
    auto checkpoint = Instructions("checkpoint_batch", 1, {Gate("x", {0}), measure});
    checkpoint["suffixes"] = j::array{Instructions("execute", 1, {Gate("measure", {0})}).at("circuit")};
    for (const bool validate : {false, true})
        Check(ErrorCode(Call(checkpoint, false, validate)) == "unsupported_capability", "Readout on a checkpoint prefix was silently ignored");
    checkpoint = Instructions("checkpoint_batch", 1, {Gate("x", {0})});
    checkpoint["suffixes"] = j::array{Instructions("execute", 1, {measure}).at("circuit")};
    const auto suffix = Call(checkpoint).at("results").at(0).as_object();
    Check(Count(suffix, "0") > 0 && Count(suffix, "1") == 0, "Readout on a checkpoint suffix was not applied");
}
} // namespace

void TestNativeExtensions(const j::object &capabilities)
{
    Check(capabilities.at("mixed_state_queries").at("max_target_statevector_qubits").to_number<int>() == 20, "Mixed-state queries were not advertised");
    TestMixedStateQueries();
    TestChannelDiagnostics(capabilities);
#ifndef NO_QISKIT_AER
    TestAerMpsSnapshotShots();
    TestAerMpsPrefixAtExecutionWidth();
#endif
    TestCheckpointPrefixReadout();
    bool adjoint = false;
    for (const auto &operation : capabilities.at("operations").as_array())
        adjoint = adjoint || operation == "adjoint_jacobian";
    Check(adjoint && capabilities.at("adjoint").at("max_qubits").to_number<int>() == 63, "Adjoint operations were not advertised");
    bool rzz = false;
    for (const auto &gate : capabilities.at("instructions").at("gates").as_array())
        rzz = rzz || (gate.at("name") == "rzz" && gate.at("params").to_number<int>() == 1);
    Check(rzz && capabilities.at("instructions").at("fields").at("readout_error") == j::array{"measure"}, "Instruction catalog is incomplete");
    TestTwoQubitRotationInstructions();
    TestInstructionNoiseFields();
    TestPauliChannelInstructions();
    TestObservableMirrorFidelity();
    TestUnitaryPreparationValidation();
    TestAdjointDifferentiation();
    TestResultEnvelopeLimit(capabilities.at("max_result_bytes").to_number<uint64_t>());
}
