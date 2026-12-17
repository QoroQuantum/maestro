#include "Circuit/Factory.h"
#include "Execution/Estimation.h"
#include "Execution/SimulatorConfig.h"
#include "Execution/Transforms/CausalConeTransform.h"
#include "Execution/Transforms/ObservableClustering.h"
#include "Execution/Transforms/TransformPipeline.h"
#include "qasm/QasmCirc.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>

using Circuit = Circuits::Circuit<double>;
using CircuitPtr = std::shared_ptr<Circuit>;
using Config = MaestroExecution::SimulatorConfig;
using Terms = std::vector<std::string>;

void Require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

CircuitPtr ParseQasm(const std::string &qasm)
{
    qasm::QasmToCirc<> parser;
    auto circuit = parser.ParseAndTranslate(qasm);
    Require(!parser.Failed() && circuit, "QASM did not parse");
    return circuit;
}

std::string Header(int n, bool measured = false)
{
    return "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" + std::to_string(n) + "];\n" + (measured ? "creg c[" + std::to_string(n) + "];\n" : "");
}

std::string Q(int i)
{
    return "q[" + std::to_string(i) + "]";
}

std::string Angle(std::mt19937 &rng)
{
    return std::to_string(std::uniform_real_distribution<double>(-3.0, 3.0)(rng));
}

std::string RandomQasm(int n, int gates, std::mt19937 &rng, bool measured = false)
{
    std::string qasm = Header(n, measured);
    for (int g = 0; g < gates; ++g)
    {
        const int a = static_cast<int>(rng() % n);
        int b = static_cast<int>(rng() % n);
        while (b == a)
            b = static_cast<int>(rng() % n);
        int c = static_cast<int>(rng() % n);
        while (c == a || c == b)
            c = static_cast<int>(rng() % n);
        switch (rng() % 13)
        {
        case 0:
            qasm += "h " + Q(a) + ";\n";
            break;
        case 1:
            qasm += "x " + Q(a) + ";\n";
            break;
        case 2:
            qasm += "s " + Q(a) + ";\n";
            break;
        case 3:
            qasm += "t " + Q(a) + ";\n";
            break;
        case 4:
            qasm += "rx(" + Angle(rng) + ") " + Q(a) + ";\n";
            break;
        case 5:
            qasm += "ry(" + Angle(rng) + ") " + Q(a) + ";\n";
            break;
        case 6:
            qasm += "rz(" + Angle(rng) + ") " + Q(a) + ";\n";
            break;
        case 7:
            qasm += "cx " + Q(a) + "," + Q(b) + ";\n";
            break;
        case 8:
            qasm += "cz " + Q(a) + "," + Q(b) + ";\n";
            break;
        case 9:
            qasm += "swap " + Q(a) + "," + Q(b) + ";\n";
            break;
        case 10:
            qasm += "rzz(" + Angle(rng) + ") " + Q(a) + "," + Q(b) + ";\n";
            break;
        case 11:
            qasm += "u3(" + Angle(rng) + "," + Angle(rng) + "," + Angle(rng) + ") " + Q(a) + ";\n";
            break;
        default:
            qasm += "ccx " + Q(a) + "," + Q(b) + "," + Q(c) + ";\n";
            break;
        }
    }
    if (measured)
        qasm += "measure q -> c;\n";
    return qasm;
}

Terms RandomTerms(int n, int count, std::mt19937 &rng)
{
    Terms terms;
    for (int k = 0; k < count; ++k)
    {
        std::string pauli(static_cast<size_t>(n), 'I');
        const int weight = 1 + static_cast<int>(rng() % 3);
        for (int w = 0; w < weight; ++w)
            pauli[rng() % n] = "XYZ"[rng() % 3];
        terms.push_back(pauli);
    }
    terms.push_back(std::string(static_cast<size_t>(n), 'I'));
    return terms;
}

// QAOA layer on the given edges: H everywhere, RZZ on every edge, RX everywhere.
std::string QaoaQasm(int n, const std::vector<std::pair<int, int>> &edges, double gamma = 0.7, double beta = 0.9)
{
    std::string qasm = Header(n);
    for (int i = 0; i < n; ++i)
        qasm += "h " + Q(i) + ";\n";
    for (const auto &[a, b] : edges)
        qasm += "rzz(" + std::to_string(gamma) + ") " + Q(a) + "," + Q(b) + ";\n";
    for (int i = 0; i < n; ++i)
        qasm += "rx(" + std::to_string(beta) + ") " + Q(i) + ";\n";
    return qasm;
}

std::vector<std::pair<int, int>> RingEdges(int n)
{
    std::vector<std::pair<int, int>> edges;
    for (int i = 0; i < n; ++i)
        edges.emplace_back(i, (i + 1) % n);
    return edges;
}

std::string ZZ(int n, int a, int b)
{
    std::string pauli(static_cast<size_t>(n), 'I');
    pauli[a] = pauli[b] = 'Z';
    return pauli;
}

Config CpuConfig()
{
    Config config;
    config.simulation_type = Simulators::SimulationType::kStatevector;
    config.precision = "double";
    return config;
}

void RequireClose(const std::vector<std::vector<double>> &actual, const std::vector<std::vector<double>> &expected, double tolerance, const char *message)
{
    Require(actual.size() == expected.size(), message);
    for (size_t c = 0; c < actual.size(); ++c)
    {
        Require(actual[c].size() == expected[c].size(), message);
        for (size_t t = 0; t < actual[c].size(); ++t)
            if (!(std::abs(actual[c][t] - expected[c][t]) <= tolerance))
            {
                std::cerr << message << ": circuit " << c << " term " << t << " got " << actual[c][t] << " expected " << expected[c][t] << std::endl;
                throw std::runtime_error(message);
            }
    }
}

std::vector<std::vector<double>> EstimateEach(const std::vector<CircuitPtr> &circuits, const std::vector<Terms> &terms, const Config &config)
{
    std::vector<std::vector<double>> values;
    for (size_t c = 0; c < circuits.size(); ++c)
        values.push_back(MaestroExecution::EstimateCircuit(circuits[c], terms[c], config).values);
    return values;
}

void TestConeMatchesUnion()
{
    const auto circuit = ParseQasm(QaoaQasm(100, RingEdges(100)));
    const auto source = MaestroExecution::PrepareConeSource(circuit, 0);
    const auto cone = MaestroExecution::ReduceToCone(source, {ZZ(100, 0, 99)}, false);
    Require(cone.mapping.size() == 4 && cone.paulis.front().size() == 4, "Far-apart term does not reduce to a four-qubit cone");
    Require(std::count(cone.paulis.front().begin(), cone.paulis.front().end(), 'Z') == 2, "Cone observable lost a Z");
    Require(cone.circuit != circuit && circuit->GetMaxQubitIndex() == 99, "Cone reduction touched the source");

    // The union of two cones is the cone of the pair, as CausalConeTransform computes it.
    const Terms pair{ZZ(100, 0, 1), ZZ(100, 50, 51)};
    auto copy = circuit;
    Terms paulis = pair;
    MaestroExecution::SimulatorConfig config;
    config.auto_reduce = false;
    MaestroExecution::TransformContext ctx{copy, paulis, Simulators::SimulatorType::kQCSim, config};
    MaestroExecution::TransformPipeline::Run(ctx);
    const auto joint = MaestroExecution::ReduceToCone(source, pair, false);
    Require(joint.paulis == paulis && joint.circuit->GetOperations().size() == copy->GetOperations().size(), "Union cone differs from the transform");
}

void TestPreparedEstimationGroup()
{
    using namespace MaestroExecution;
    auto circuit = ParseQasm(Header(2) + "h q[0]; h q[1];");
    Terms terms{"XI", "IX", "XI"};
    ConeSource source;
    const auto groups = ClusterObservables(circuit, terms, 1, false, 0, true, false, true, source);
    Require(groups == PackObservableSupports({{0}, {1}, {0}}, 1, 0) && groups == std::vector<std::vector<size_t>>{{0, 2}, {1}},
            "Prepared and pre-traced group membership differs");

    Terms group{terms[groups[1][0]]};
    const auto config = CpuConfig();
    TransformContext ctx{circuit, group, Simulators::SimulatorType::kQCSim, config};
    TightenEstimationGroup(ctx, 2, false, &source);
    Require(ctx.qubits_after == 1 && group == Terms{"X"}, "Prepared group did not compact its observable");
}

void TestRandomCircuits()
{
    std::mt19937 rng(7);
    std::vector<CircuitPtr> circuits;
    std::vector<Terms> terms;
    for (int k = 0; k < 12; ++k)
    {
        const int n = 4 + k % 5;
        circuits.push_back(ParseQasm(RandomQasm(n, 25 + 3 * k, rng, k % 3 == 0)));
        terms.push_back(RandomTerms(n, 9, rng));
    }
    const auto config = CpuConfig();
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, terms, config);
    RequireClose(batch.values, EstimateEach(circuits, terms, config), 1e-10, "Random circuits differ from EstimateCircuit");
    Require(batch.max_cone_qubits <= 8 && batch.batched_jobs + batch.fallback_circuits > 0, "Random circuits did not execute");

    // MPS configuration runs the same cones.
    auto mps = config;
    mps.simulation_type = Simulators::SimulationType::kMatrixProductState;
    mps.mps_use_gram_split = false;
    mps.native_options["tensor_pair_routing"] = "bond_cost";
    mps.SetMpsFusionBranchRelease(true);
    const auto cones = MaestroExecution::EstimateCircuitBatch(circuits, terms, mps, {"cones"});
    Require(cones.batched_jobs > 0, "Forced MPS cone workers were skipped");
    RequireClose(cones.values, batch.values, 1e-8, "MPS configuration differs");
    Require(mps.mps_use_gram_split == false && mps.native_options.at("tensor_pair_routing") == "bond_cost" && mps.MpsFusionBranchRelease(),
            "Cone execution cleared the caller's MPS options");
}

void TestQaoa()
{
    std::vector<CircuitPtr> circuits;
    std::vector<Terms> terms;
    // Ring and 3x4 grid; the ring includes the term between its first and last qubit.
    {
        const int n = 12;
        circuits.push_back(ParseQasm(QaoaQasm(n, RingEdges(n))));
        Terms ring;
        for (const auto &[a, b] : RingEdges(n))
            ring.push_back(ZZ(n, a, b));
        ring.push_back(std::string("Z") + std::string(n - 1, 'I'));
        terms.push_back(ring);
    }
    {
        const int rows = 3, cols = 4;
        std::vector<std::pair<int, int>> edges;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
            {
                if (c + 1 < cols)
                    edges.emplace_back(r * cols + c, r * cols + c + 1);
                if (r + 1 < rows)
                    edges.emplace_back(r * cols + c, (r + 1) * cols + c);
            }
        circuits.push_back(ParseQasm(QaoaQasm(rows * cols, edges, 0.4, 1.1)));
        Terms grid;
        for (const auto &[a, b] : edges)
            grid.push_back(ZZ(rows * cols, a, b));
        terms.push_back(grid);
    }
    const auto config = CpuConfig();
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, terms, config);
    RequireClose(batch.values, EstimateEach(circuits, terms, config), 1e-10, "QAOA differs from EstimateCircuit");
    Require(batch.fallback_circuits == 0 && batch.batched_terms == terms[0].size() + terms[1].size(), "QAOA terms were not all batched");

    // A 100-qubit ring: every edge, wraparound included, has the same expectation by symmetry.
    const int n = 100;
    const auto wide = ParseQasm(QaoaQasm(n, RingEdges(n)));
    const auto reference = MaestroExecution::EstimateCircuit(wide, {ZZ(n, 10, 11)}, config).values[0];
    const auto ring = MaestroExecution::EstimateCircuitBatch({wide}, {{ZZ(n, 0, 99), ZZ(n, 0, 1), ZZ(n, 40, 41)}}, config);
    Require(ring.fallback_circuits == 0 && ring.max_cone_qubits == 4, "Wide ring was not reduced to four-qubit cones");
    for (const auto value : ring.values[0])
        Require(std::abs(value - reference) < 1e-10, "Wide ring term differs from its symmetric edge");
}

void TestSharedAndEmpty()
{
    std::mt19937 rng(3);
    std::vector<CircuitPtr> circuits;
    for (int k = 0; k < 4; ++k)
        circuits.push_back(ParseQasm(RandomQasm(6, 30, rng)));
    const Terms shared = RandomTerms(6, 8, rng);
    const std::vector<Terms> per_circuit(circuits.size(), shared);
    const auto config = CpuConfig();
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, per_circuit, config);
    RequireClose(batch.values, EstimateEach(circuits, per_circuit, config), 1e-10, "Shared observables differ");

    const auto none = MaestroExecution::EstimateCircuitBatch({}, {}, config);
    Require(none.values.empty() && none.batched_jobs == 0 && none.fallback_circuits == 0, "Empty batch is not empty");
    const auto no_terms = MaestroExecution::EstimateCircuitBatch(circuits, std::vector<Terms>(circuits.size()), config);
    Require(no_terms.values.size() == circuits.size() && no_terms.values[0].empty(), "Circuits without observables returned values");
    const auto identity = MaestroExecution::EstimateCircuitBatch({circuits[0]}, {{"IIIIII"}}, config);
    Require(identity.values[0][0] == 1.0 && identity.batched_jobs == 0, "Identity observable is not one");
}

void TestInvalidInputs()
{
    const auto circuit = ParseQasm(Header(3) + "h q[0];\n");
    const auto config = CpuConfig();
    const auto errorMessage = [&](const std::vector<CircuitPtr> &circuits, const std::vector<Terms> &terms) -> std::string {
        try
        {
            MaestroExecution::EstimateCircuitBatch(circuits, terms, config);
        }
        catch (const std::invalid_argument &error)
        {
            return error.what();
        }
        throw std::runtime_error("Invalid batch input was accepted");
    };
    Require(errorMessage({circuit}, {}).find("one observable list per circuit") != std::string::npos, "Missing batch shape error");
    Require(errorMessage({circuit, circuit, nullptr}, {{"Z"}, {"ZIQ"}, {"Z"}}).find("batch index 1: Invalid Pauli character 'Q'") != std::string::npos,
            "An earlier invalid Pauli word should precede a later null circuit");
    Require(errorMessage({circuit, nullptr, circuit}, {{"Z"}, {"Z"}, {"ZIQ"}}).find("batch index 1: Circuit is null.") != std::string::npos,
            "An earlier null circuit should precede a later invalid Pauli word");
}

void TestRowSeeds()
{
    auto config = CpuConfig();
    config.fixed_backend = true;
    config.auto_reduce = false;
    config.enable_causal_cone_reduction = false;
    config.terminal_channel_policy = "trajectories";
    config.seed = 97;
    const auto measured = ParseQasm(Header(2, true) + "h q[0];\nmeasure q[0] -> c[0];\ncx q[0],q[1];\n");
    const std::vector<CircuitPtr> circuits{measured, measured};
    const std::vector<Terms> terms{{"IZ"}, {"IZ"}};
    const std::vector<std::optional<uint64_t>> seeds{5, 17};
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, terms, config, {}, seeds);
    for (size_t c = 0; c < circuits.size(); ++c)
    {
        auto seeded = config;
        seeded.seed = seeds[c];
        Require(batch.values[c] == MaestroExecution::EstimateCircuit(circuits[c], terms[c], seeded).values, "A seeded row differs from its own estimate");
    }

    try
    {
        MaestroExecution::EstimateCircuitBatch(circuits, terms, config, {}, std::vector<std::optional<uint64_t>>{5});
    }
    catch (const std::invalid_argument &error)
    {
        Require(std::string(error.what()).find("one seed per circuit") != std::string::npos, "Missing seed count error");
        return;
    }
    throw std::runtime_error("A short seed list was accepted");
}

void TestFallback()
{
    const auto config = CpuConfig();
    const auto unitary = ParseQasm(Header(3) + "h q[0];\ncx q[0],q[1];\n");
    const auto reset = ParseQasm(Header(3) + "h q[1];\nreset q[0];\ncx q[1],q[2];\n");
    const auto mid_measure = ParseQasm(Header(3, true) + "x q[0];\nmeasure q[0] -> c[0];\ncx q[0],q[1];\nh q[2];\n");
    const std::vector<CircuitPtr> circuits{unitary, reset, mid_measure};
    const std::vector<Terms> terms{{"ZZI", "XXI"}, {"IXX", "ZII"}, {"ZZI", "IIX"}};
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, terms, config);
    RequireClose(batch.values, EstimateEach(circuits, terms, config), 1e-10, "Fallback circuits differ");
    // The two non-unitary circuits always run whole; the unitary one takes whichever path is cheaper.
    Require(batch.fallback_circuits >= 2, "Non-unitary circuits did not fall back");

    // Cones wider than the budget use the per-circuit path.
    auto narrow = config;
    narrow.max_cluster_qubits = 2;
    const auto wide = ParseQasm(Header(4) + "h q[0];\ncx q[0],q[1];\ncx q[1],q[2];\ncx q[2],q[3];\n");
    const std::vector<Terms> wide_terms{{"IIIZ", "ZIII"}};
    const auto limited = MaestroExecution::EstimateCircuitBatch({wide}, wide_terms, narrow);
    RequireClose(limited.values, EstimateEach({wide}, wide_terms, config), 1e-10, "Wide cone fallback differs");
    // The last qubit's cone is all four qubits, over the budget, so the circuit runs whole and the first qubit's term joins it.
    Require(limited.fallback_circuits == 1 && limited.batched_jobs == 0, "Wide cones were batched");

    // A configuration that does not allow cones keeps every circuit on its own path.
    auto density = config;
    density.simulation_type = Simulators::SimulationType::kDensityMatrix;
    const auto per_circuit = MaestroExecution::EstimateCircuitBatch({unitary}, {terms[0]}, density);
    Require(per_circuit.backend == "per_circuit" && per_circuit.fallback_circuits == 1, "Density matrix did not use the per-circuit path");
}

// Nearest-neighbour brickwork: depth layers of u3 on every qubit, then cx on alternating bonds.
std::string BrickworkQasm(int n, int depth, std::mt19937 &rng)
{
    std::string qasm = Header(n);
    for (int layer = 0; layer < depth; ++layer)
    {
        for (int q = 0; q < n; ++q)
            qasm += "u3(" + Angle(rng) + "," + Angle(rng) + "," + Angle(rng) + ") " + Q(q) + ";\n";
        for (int q = layer % 2; q + 1 < n; q += 2)
            qasm += "cx " + Q(q) + "," + Q(q + 1) + ";\n";
    }
    return qasm;
}

void TestPathChoice()
{
    std::mt19937 rng(5);
    // A small register: one statevector run is cheaper than a cone per term.
    const auto six_qubits = ParseQasm(RandomQasm(6, 60, rng));
    const auto terms = RandomTerms(6, 12, rng);
    const auto config = CpuConfig();
    const auto whole = MaestroExecution::EstimateCircuitBatch({six_qubits}, {terms}, config);
    Require(whole.fallback_circuits == 1 && whole.batched_jobs == 0, "A small register ran its cones");
    RequireClose(whole.values, EstimateEach({six_qubits}, {terms}, config), 1e-10, "Small register differs");

    // Hundreds of terms, as in a molecular Hamiltonian: planning stops once the whole run wins.
    const auto many_terms = RandomTerms(6, 400, rng);
    const auto many = MaestroExecution::EstimateCircuitBatch({six_qubits, six_qubits}, {many_terms, many_terms}, config);
    Require(many.fallback_circuits == 2 && many.batched_jobs == 0, "A small register with many terms ran its cones");
    RequireClose(many.values, EstimateEach({six_qubits, six_qubits}, {many_terms, many_terms}, config), 1e-10, "Many-term small register differs");

    // Deep brickwork under an exact MPS bound: one MPS run is cheaper than 16-qubit cones.
    const int n = 60;
    const auto deep = ParseQasm(BrickworkQasm(n, 8, rng));
    Terms local;
    for (int q = 0; q + 1 < n; ++q)
        local.push_back(ZZ(n, q, q + 1));
    auto mps = config;
    mps.simulation_type = Simulators::SimulationType::kMatrixProductState;
    mps.max_bond_dimension = 64;
    const auto brick = MaestroExecution::EstimateCircuitBatch({deep}, {local}, mps);
    Require(brick.fallback_circuits == 1 && brick.batched_jobs == 0, "Deep brickwork ran its cones under an exact MPS");

    // A cone over the budget makes the circuit run whole under an exact MPS; its other terms join that run.
    auto budget = mps;
    budget.max_cluster_qubits = 8;
    const auto joined = MaestroExecution::EstimateCircuitBatch({deep}, {local}, budget);
    Require(joined.fallback_circuits == 1 && joined.batched_jobs == 0, "Terms with narrow cones did not join the whole-circuit run");

    // The same circuit under a small bond limit: the truncated run is still far cheaper than 16-qubit cones.
    mps.max_bond_dimension = 4;
    const auto truncating = MaestroExecution::EstimateCircuitBatch({deep}, {local}, mps);
    Require(truncating.fallback_circuits == 1 && truncating.batched_jobs == 0, "16-qubit cones beat a cheap truncated MPS");

    // A 6x6 grid QAOA layer under chi 64: the MPS run costs far more than its <= 8-qubit cones, which win and are exact.
    std::vector<std::pair<int, int>> edges;
    for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c)
        {
            if (c + 1 < 6)
                edges.emplace_back(r * 6 + c, r * 6 + c + 1);
            if (r + 1 < 6)
                edges.emplace_back(r * 6 + c, (r + 1) * 6 + c);
        }
    const auto grid = ParseQasm(QaoaQasm(36, edges));
    Terms cut;
    for (const auto &[a, b] : edges)
        cut.push_back(ZZ(36, a, b));
    mps.max_bond_dimension = 64;
    const auto cones = MaestroExecution::EstimateCircuitBatch({grid}, {cut}, mps, {"cones"});
    Require(cones.fallback_circuits == 0 && cones.batched_terms == cut.size() && cones.max_cone_qubits <= 8, "Grid QAOA did not run its cones");
    RequireClose(cones.values, MaestroExecution::EstimateCircuitBatch({grid}, {cut}, config).values, 1e-10, "Grid QAOA cones differ from statevector cones");
    const auto automatic = MaestroExecution::EstimateCircuitBatch({grid}, {cut}, mps);
    Require(automatic.batched_terms == cut.size() && automatic.fallback_circuits == 0, "Automatic MPS grid selection missed exact cones");
    RequireClose(automatic.values, cones.values, 1e-10, "Automatic grid cones differ");
}

void TestWholeMpsBatch()
{
    auto config = CpuConfig();
    config.simulation_type = Simulators::SimulationType::kMatrixProductState;
    config.fixed_backend = true;
    config.max_bond_dimension = 2;
    config.auto_reduce = false;
    config.enable_causal_cone_reduction = false;
    std::vector<CircuitPtr> circuits;
    std::vector<Terms> terms;
    std::vector<std::vector<double>> expected;
    for (int k = 0; k < 4; ++k)
    {
        const int n = 100 + k % 2;
        const double theta = 0.2 + 0.3 * k;
        std::string qasm = Header(n) + "ry(" + std::to_string(theta) + ") q[0];\n";
        for (int q = 1; q < n; ++q)
            qasm += "cx " + Q(q - 1) + "," + Q(q) + ";\n";
        circuits.push_back(ParseQasm(qasm));
        terms.push_back({std::string(n, 'X'), "Z" + std::string(n - 1, 'I'), ZZ(n, 0, n - 1)});
        expected.push_back({std::sin(theta), std::cos(theta), 1.0});
    }
    const auto batch = MaestroExecution::EstimateCircuitBatch(circuits, terms, config, {"whole", 2, 64});
    RequireClose(batch.values, expected, 1e-10, "100-qubit MPS batch differs from GHZ expectations");
    RequireClose(batch.values, EstimateEach(circuits, terms, config), 1e-10, "Whole MPS batch differs from serial");
    Require(batch.batched_jobs == 0 && batch.fallback_circuits == 4, "MPS was replaced by cone statevectors");
    Require(batch.fallback_workers <= 2, "Batch exceeded worker cap");
    const auto constrained = MaestroExecution::EstimateCircuitBatch(circuits, terms, config, {"whole", 4, 1});
    Require(constrained.fallback_workers == 1, "MPS batch ignored admission memory budget");
    RequireClose(constrained.values, expected, 1e-10, "Memory-limited batch differs");

    // Keep truncation semantics on an entangling circuit whose true bond
    // exceeds the configured cap, including in automatic batch mode.
    std::mt19937 rng(84);
    const auto truncated = ParseQasm(BrickworkQasm(10, 6, rng));
    const std::vector<Terms> local{{ZZ(10, 2, 3), "XXXXXXXXXX", "YIYIIIIIII"}};
    const auto normal = EstimateEach({truncated}, local, config);
    RequireClose(MaestroExecution::EstimateCircuitBatch({truncated}, local, config).values, normal, 1e-10, "Batch changed configured MPS truncation");
}

void TestTensorRegisterMemory()
{
    using Method = Simulators::SimulationType;
    constexpr size_t mib = 1 << 20;
    auto config = CpuConfig();
    config.simulation_type = Method::kMatrixProductState;
    const auto fixed = MaestroExecution::MaxRealizationBytes(config, 20, 2);
    Require(fixed > 256 * mib && fixed <= 512 * mib, "20-qubit MPS should fit two fixed workers in 1 GiB");
    const auto automatic = MaestroExecution::MaxRealizationBytes(config, 20, 4);
    Require(automatic > 512 * mib && automatic < 2 * fixed, "MPS checkpoint budgeting duplicated the active SVD workspace");
    Require(MaestroExecution::MaxRealizationBytes(config, 20) == 0, "Batch admission changed uncapped trajectory admission");

    config.simulation_type = Method::kMatrixProductOperator;
    const auto mpo = MaestroExecution::MaxRealizationBytes(config, 8, 2);
    Require(mpo > 64 * mib && mpo <= 128 * mib, "8-qubit MPO should fit eight fixed workers in 1 GiB");
    config.max_bond_dimension = 1000;
    Require(MaestroExecution::MaxRealizationBytes(config, 8, 2) == mpo, "Oversized configured cap overrode physical bond ranks");
    config.max_bond_dimension = 8;
    Require(MaestroExecution::MaxRealizationBytes(config, 8, 2) < mpo, "MPO admission ignored a smaller configured cap");
    config.max_bond_dimension.reset();
    Require(MaestroExecution::MaxRealizationBytes(config, std::numeric_limits<size_t>::max(), 2) == 0, "Unrepresentable tensor estimate was admitted");
}

void TestAdmissionAndReuse()
{
    const auto ring = ParseQasm(QaoaQasm(18, RingEdges(18)));
    auto config = CpuConfig();
    config.auto_reduce = false;
    config.native_options["max_simulators"] = "1";
    config.native_options["trajectory_max_memory_mb"] = "1";
    const auto term = ZZ(18, 3, 4);
    const auto reused = MaestroExecution::EstimateCircuitBatch({ring}, {{term, term, term}}, config, {"cones"});
    Require(reused.batched_jobs == 1 && reused.batched_terms == 3 && reused.fallback_circuits == 0, "Repeated terms did not reuse one cone with native limits");
    RequireClose(reused.values, EstimateEach({ring}, {{term, term, term}}, config), 1e-10, "Shared cone values differ");

    // Reduction-disabled auto mode used to bypass dense admission. Also check
    // density matrices, whose memory grows as 4^n, and the native memory limit.
    config.enable_causal_cone_reduction = false;
    for (const auto method : {Simulators::SimulationType::kStatevector, Simulators::SimulationType::kDensityMatrix})
    {
        config.simulation_type = method;
        const auto source = method == Simulators::SimulationType::kDensityMatrix ? ParseQasm(QaoaQasm(9, RingEdges(9))) : ring;
        try
        {
            MaestroExecution::EstimateCircuitBatch({source, source}, {{"I"}, {"XX"}}, config);
            throw std::runtime_error("Oversized dense fallback was executed");
        }
        catch (const std::invalid_argument &e)
        {
            const std::string message = e.what();
            Require(message.find("At batch index 1: ") == 0 && message.find("exceeds trajectory_max_memory_mb (effective budget 1 MiB)") != std::string::npos,
                    "Dense admission did not identify the original row and the native option limiting the register");
        }
    }

    // An 18-wire source may still have a four-wire dense fallback plan.
    config.simulation_type = Simulators::SimulationType::kStatevector;
    config.enable_causal_cone_reduction = true;
    config.max_cluster_qubits = 2;
    const auto narrow = MaestroExecution::EstimateCircuitBatch({ring, ring}, {{term}, {term}}, config, {"auto", 4});
    Require(narrow.fallback_circuits == 2 && narrow.fallback_workers == 1, "Native simulator cap did not limit fallback concurrency");
    RequireClose(narrow.values, {{reused.values[0][0]}, {reused.values[0][0]}}, 1e-10, "Small dense fallback on a wide input differs");
}

void TestFixedMpsGateDecomposition()
{
    // With bond one, CX, Rz, CX truncates after a different entangling gate
    // from the exact diagonal decomposition. Use full support to keep the cone.
    const auto circuit = ParseQasm(Header(2) + "ry(1.3) q[0]; ry(0.9) q[1]; cx q[0],q[1]; rz(0.7) q[1]; cx q[0],q[1];");
    auto mps = CpuConfig();
    mps.simulation_type = Simulators::SimulationType::kMatrixProductState;
    mps.max_bond_dimension = 1;
    mps.fixed_backend = true;
    mps.auto_reduce = false;
    mps.optimize_circuit = false;
    mps.gate_fusion = false;
    const std::vector<Terms> terms{{"XX", "XY", "YY"}};
    const auto batch = MaestroExecution::EstimateCircuitBatch({circuit}, terms, mps);
    mps.enable_causal_cone_reduction = false;
    RequireClose(batch.values, EstimateEach({circuit}, terms, mps), 1e-10, "Cone tracing changed a fixed MPS gate decomposition");
}

int main()
{
    try
    {
        TestConeMatchesUnion();
        TestPreparedEstimationGroup();
        TestRandomCircuits();
        TestQaoa();
        TestSharedAndEmpty();
        TestInvalidInputs();
        TestRowSeeds();
        TestFallback();
        TestPathChoice();
        TestWholeMpsBatch();
        TestTensorRegisterMemory();
        TestAdmissionAndReuse();
        TestFixedMpsGateDecomposition();
    }
    catch (const std::exception &e)
    {
        std::cerr << "FAILED: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "batch estimation tests passed" << std::endl;
    return 0;
}
