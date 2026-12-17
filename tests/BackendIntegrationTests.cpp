#include "Simulators/Core/Factory.h"
#include "maestrolib/Interface.h"

#include <cmath>
#include <iostream>

namespace
{
using namespace Simulators;
using Factory = SimulatorsFactory;
using Method = SimulationType;

void Check(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

auto Create(SimulatorType backend, Method method, int n, bool fused = false)
{
    auto sim = fused ? Factory::CreateSimulatorUnique(backend, method) : Factory::CreateImmediateSimulatorUnique(backend, method);
    Check(bool(sim), "simulator unavailable");
    sim->AllocateQubits(n);
    sim->Initialize();
    return sim;
}

void Filters(SimulatorType backend)
{
    auto weak = Create(backend, Method::kMatrixProductState, 2);
    weak->ApplyRy(0, 2.e-15);
    Eigen::Matrix2cd projector = Eigen::Matrix2cd::Zero();
    projector(1, 1) = 1.;
    weak->ApplyGenericOneQubitGate(0, projector);
    Check(std::abs(weak->Probability(1) - 1.) < 1.e-6, "resolved weak population was discarded");

    auto sim = Create(backend, Method::kMatrixProductState, 4);
    sim->ApplyH(0);
    sim->ApplyCX(0, 3);
    Eigen::Matrix2cd filter = Eigen::Matrix2cd::Zero();
    filter(1, 0) = std::complex<double>(0., 1.e-100);
    sim->ApplyGenericOneQubitGate(0, filter);
    Check(std::abs(sim->Probability(1) - 1.) < 1.e-6, "scaled one-site filter failed");
    Eigen::Matrix4cd pair = Eigen::Matrix4cd::Zero();
    pair(1, 2) = 1.;
    sim->ApplyGenericTwoQubitGate(3, 0, pair);
    Check(std::abs(sim->Probability(8) - 1.) < 1.e-6, "pair filter order or normalization");
    bool rejected = false;
    try
    {
        sim->ApplyGenericTwoQubitGate(3, 0, pair);
    }
    catch (const std::exception &)
    {
        rejected = true;
    }
    Check(rejected && std::abs(sim->Probability(8) - 1.) < 1.e-6, "zero branch changed the state");
}

void Measurements(SimulatorType backend)
{
    for (auto method : {Method::kMatrixProductState, Method::kMatrixProductOperator, Method::kStatevector, Method::kDensityMatrix})
    {
        auto sim = Create(backend, method, 5, true);
        sim->ApplyX(4);
        sim->ApplyX(1);
        Check(std::abs(sim->MarginalProbabilities({4}).at(1) - 1.) < 1.e-6, "local marginal");
        Check(std::abs(sim->MarginalProbabilities({4, 0}).at(1) - 1.) < 1.e-6, "marginal order");
        const Types::qubits_vector sites{4, 0, 1, 4};
        const std::vector<bool> expected{true, false, true, true};
        if (method == Method::kMatrixProductState || method == Method::kMatrixProductOperator)
        {
            const auto counts = sim->SampleCountsMany(sites, 100);
            Check(counts.size() == 1 && counts.at(expected) == 100, "ordered histogram");
        }
        if (backend == SimulatorType::kGpuSim)
        {
            Check(sim->MeasureMany(sites) == expected && sim->Measure(sites) == 13, "bulk measurement order");
            sim->ApplyReset(sites);
            Check(sim->Measure(sites) == 0, "bulk reset");
            sim->ApplyH(4);
            sim->ApplyCX(4, 3);
            const auto partial = sim->MeasureMany(sites);
            Check(partial.size() == sites.size() && partial[0] == partial[3] && !partial[1] && !partial[2] && sim->Measure({3}) == size_t(partial[0]),
                  "partial readout lost the conditional state of an unmeasured site");
            sim->ApplyReset({3, 4});
            sim->Configure("measurement_order", "written");
            sim->ApplyH(4);
            sim->ApplyCX(4, 1);
            const auto outcome = sim->MeasureMany(sites);
            Check(outcome.size() == sites.size() && outcome[0] == outcome[2] && outcome[0] == outcome[3] && !outcome[1],
                  "written collapse lost correlation or repeated positions");
            Check(sim->MeasureMany({4}) == std::vector<bool>{outcome[0]}, "single-site read after collapse");
            sim->ApplyX(4);
            Check(sim->MeasureMany({4}) == std::vector<bool>{!outcome[0]}, "gate after single-site read");
        }
    }
    for (auto method : {Method::kMatrixProductState, Method::kMatrixProductOperator})
    {
        auto wide = Create(backend, method, 65);
        wide->ApplyX(64);
        Check(std::abs(wide->MarginalProbabilities({64}).at(1) - 1.) < 1.e-6, "wide local marginal");
    }
}

void TensorOptions(SimulatorType backend)
{
    for (auto method : {Method::kMatrixProductState, Method::kMatrixProductOperator})
    {
        const bool mps = method == Method::kMatrixProductState;
        auto sim = Factory::CreateSimulatorUnique(backend, method);
        sim->Configure("tensor_cut_statistics", "true");
        sim->Configure("keep_nonzero_singular_values", "true");
        if (mps)
        {
            sim->Configure("mps_environment_cache_bytes", "0");
            sim->Configure("mps_use_gram_split", "true");
        }
        else if (backend == SimulatorType::kQCSim)
            sim->Configure("mpo_sparse_sampling", "true");
        if (backend == SimulatorType::kGpuSim)
        {
            sim->Configure("jacobi_svd_limit", "64");
            sim->Configure(mps ? "matrix_product_state_use_gesvd" : "matrix_product_operator_use_gesvd", "true");
            if (mps)
            {
                sim->Configure("mps_prefix_sampling", "true");
                sim->Configure("mps_shot_major_sampling", "true");
            }
        }
        sim->AllocateQubits(4);
        sim->Initialize();
        sim->ApplyH(0);
        sim->ApplyCX(0, 1);
        const auto initial = sim->GetTensorStatistics();
        Check(initial.observingCuts && initial.cuts > 0, "cut observer missed split");
        MaestroTensorStatistics report{};
        Check(MaestroGetTensorStatistics(sim.get(), &report) && report.observingCuts && report.cuts == initial.cuts &&
                  report.truncatedCuts == initial.truncatedCuts && report.incompleteCuts == initial.incompleteCuts &&
                  report.hasSquaredNorm == initial.squaredNorm.has_value() && report.hasCacheUsageBytes == initial.cacheUsageBytes.has_value() &&
                  report.hasSamplingExcursion == initial.samplingExcursion.has_value() && report.hasLastSvdAlgorithm == initial.lastSvdAlgorithm.has_value() &&
                  report.hasPeakBond && report.peakBond == sim->GetCurrentMaxBondDimension(),
              "C tensor statistics disagree with C++");
        Check(!ConfigureSimulator(sim.get(), "gpu_tile_qubits", "0"), "C accepted a dense setting on a chain");
        if (mps)
            Check(std::abs(initial.squaredNorm.value() - 1.) < 1.e-5, "raw MPS norm");
        if (backend == SimulatorType::kGpuSim)
            Check(initial.lastSvdAlgorithm == 0, "explicit GESVD ignored");
        auto clone = sim->Clone();
        clone->ApplyH(2);
        clone->ApplyCX(2, 3);
        Check(clone->GetTensorStatistics().cuts > initial.cuts && sim->GetTensorStatistics().cuts == initial.cuts, "cut callback shared by clones");
        clone->Configure("tensor_cut_statistics", "false");
        Check(!clone->GetTensorStatistics().observingCuts, "cut observer still active");
    }
}

QuantumChannel Damping(double p)
{
    Eigen::Matrix2cd stay = Eigen::Matrix2cd::Identity(), jump = Eigen::Matrix2cd::Zero();
    stay(1, 1) = std::sqrt(1. - p);
    jump(0, 1) = std::sqrt(p);
    return QuantumChannel({stay, jump});
}

void MixedChannels(SimulatorType backend)
{
    for (auto method : {Method::kDensityMatrix, Method::kMatrixProductOperator})
        for (bool fused : {false, true})
        {
            auto sim = Create(backend, method, 3, fused);
            if (fused)
                sim->Configure("gate_fusion", "true");
            Check(sim->SupportsSuperoperators(), "superoperators unavailable");
            sim->ApplyX(2);
            sim->ApplyQuantumChannel({2}, Damping(.25));
            sim->ApplyQuantumChannel({2}, Damping(.5));
            Eigen::Matrix4cd flip = Eigen::Matrix4cd::Identity();
            flip.col(1).swap(flip.col(3));
            sim->ApplySuperoperator({2, 0}, QuantumChannel({flip}).Superoperator());
            Check(std::abs(sim->Probability(5) - .375) < 1.e-5 && std::abs(sim->Probability(0) - .625) < 1.e-5,
                  "mixed channel order or fusion");
            bool rejected = false;
            try
            {
                sim->ApplySuperoperator({0, 0}, Eigen::MatrixXcd::Identity(16, 16));
            }
            catch (const std::exception &)
            {
                rejected = true;
            }
            Check(rejected, "duplicate superoperator target accepted");
        }
}

void Trajectories(SimulatorType backend)
{
    for (auto method : {Method::kStatevector, Method::kMatrixProductState})
    {
        Check(SamplesQuantumChannels(backend, method), "missing sampled channel classification");
        auto sim = Create(backend, method, 3);
        Check(sim->SamplesQuantumChannels() && !sim->SupportsQuantumChannels(), "incorrect runtime channel capability");
        sim->ApplyX(2);
        sim->SaveState();
        bool ground = false, excited = false;
        for (size_t seed = 0; seed < 16; ++seed)
        {
            double previous = 0.;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                sim->RestoreState();
                sim->SetSeed(seed);
                sim->ApplyQuantumChannel({2}, Damping(.5));
                const double p = sim->Probability(4);
                Check(p < 1.e-6 || std::abs(p - 1.) < 1.e-6, "trajectory produced an ensemble");
                if (attempt)
                    Check(std::abs(previous - p) < 1.e-6, "trajectory seed did not replay");
                previous = p;
                ground |= p < .5;
                excited |= p > .5;
            }
        }
        Check(ground && excited, "trajectory did not sample both damping branches");
        sim->RestoreState();
        sim->ApplyQuantumChannel({2}, QuantumChannel::AmplitudeDamping(1.));
        sim->ApplyQuantumChannel({0}, QuantumChannel::Pauli(1., 0., 0.));
        Check(std::abs(sim->Probability(1) - 1.) < 1.e-5, "thermal reset or Pauli sampling");
    }
}

void DenseBatches(SimulatorType backend)
{
    if (backend != SimulatorType::kGpuSim)
        return;
    for (auto method : {Method::kStatevector, Method::kDensityMatrix})
    {
        auto reference = Create(backend, method, 5);
        auto fused = Create(backend, method, 5, true);
        fused->Configure("gpu_tile_qubits", "1");
        fused->Configure("gate_fusion", "true");
        for (auto *sim : {reference.get(), fused.get()})
        {
            for (int i = 0; i < 80; ++i)
            {
                sim->ApplyH(i % 5);
                sim->ApplyRy((i + 1) % 5, .127);
                sim->ApplyCX((i + 4) % 5, (i + 1) % 5);
                sim->ApplyS((i + 3) % 5);
                if (method == Method::kDensityMatrix && i % 11 == 0)
                    sim->ApplyQuantumChannel({2}, Damping(.05));
            }
            sim->SaveState();
            sim->ApplyX(0);
            sim->RestoreState();
        }
        for (size_t i = 0; i < 32; ++i)
            Check(std::abs(reference->Probability(i) - fused->Probability(i)) < 1.e-4, "dense batch or restore mismatch");
        if (method == Method::kStatevector)
        {
            const auto rho = fused->LocalDensityMatrix({4, 1});
            Check(std::abs(rho.trace() - 1.) < 1.e-4, "local density trace");
            fused->ApplyQuantumChannel({4}, Damping(1.));
            fused->ApplyQuantumChannel({1}, Damping(1.));
            Check(std::abs(fused->MarginalProbabilities({4, 1})[0] - 1.) < 1.e-4, "fused trajectory normalization");
            const double norm = fused->ApplyLocalMapNorm({2}, .5 * Eigen::Matrix2cd::Identity());
            Check(std::abs(norm - .25) < 1.e-4 && std::abs(fused->TotalProbability() - .25) < 1.e-4, "local map norm");
        }
    }
}

void Routing(SimulatorType backend)
{
    for (auto method : {Method::kMatrixProductState, Method::kMatrixProductOperator})
        for (const char *mode : {"minimum_bond", "bond_cost", "cap_aware"})
        {
            auto sim = Create(backend, method, 5, true);
            sim->Configure("tensor_pair_routing", mode);
            sim->Configure("tensor_track_peak_bond", "false");
            sim->SetInitialQubitsMap({4, 3, 2, 1, 0});
            sim->ApplyH(0);
            sim->ApplyCX(0, 4);
            Check(std::abs(sim->Probability(17) - .5) < 1.e-5 && sim->GetCurrentMaxBondDimension() == 0, "native pair routing");
            auto copy = sim->Clone();
            copy->Configure("tensor_track_peak_bond", "true");
            copy->ApplyH(1);
            copy->ApplyCX(1, 3);
            Check(copy->GetCurrentMaxBondDimension() >= 2 && sim->GetCurrentMaxBondDimension() == 0, "peak bond activation on clone");
        }
}

void TensorBatches(SimulatorType backend)
{
    for (auto method : {Method::kMatrixProductState, Method::kMatrixProductOperator})
    {
        auto sim = Create(backend, method, 6, true);
        sim->Configure("gate_fusion", "true");
        sim->Configure("tensor_track_peak_bond", "false");
        if (backend == SimulatorType::kQCSim && method == Method::kMatrixProductState)
            sim->Configure("mps_stage_independent_gates", "true");
        for (int q = 0; q < 6; q += 2)
        {
            sim->ApplyH(q + 1);
            sim->ApplyCX(q + 1, q);
        }
        Check(std::abs(sim->Probability(63) - .125) < 1.e-5, "adjacent tensor pair batch");
        Check(sim->GetTensorStatistics().batchedGates >= 3, "tensor batch was bypassed");
        Check(sim->GetCurrentMaxBondDimension() == 0, "disabled peak tracking must report unavailable");
        MaestroTensorStatistics report{};
        Check(MaestroGetTensorStatistics(sim.get(), &report) && !report.hasPeakBond && !report.observingCuts && report.batchedGates >= 3,
              "C reported unavailable peak or cuts as measured values");
        sim->ApplyX(2);
        sim->ApplyCX(4, 5);
        sim->ApplySwap(0, 5);
        sim->ApplyCX(5, 1);
        Check(std::abs(sim->Probability(4) - .125) < 1.e-5, "mixed tensor batch and swap");
        sim->Configure("tensor_track_peak_bond", "true");
        const auto count = sim->GetTensorStatistics().batchedGates;
        sim->ApplyCX(2, 3);
        Check(sim->GetTensorStatistics().batchedGates == count, "batch ignored peak tracking");
    }
}

void AdjointChannels(SimulatorType backend)
{
    auto sim = Create(backend, Method::kPauliPropagator, 3);
    Check(sim->SupportsQuantumChannels() && !sim->SamplesQuantumChannels(), "Pauli channel capability");
    sim->ApplyH(0);
    sim->ApplyCX(0, 2);
    sim->ApplyReset({0});
    Check(std::abs(sim->Probability(0) - .5) < 1.e-5 && std::abs(sim->Probability(4) - .5) < 1.e-5, "reset collapsed the ensemble");
    sim->SaveState();
    sim->ApplyQuantumChannel({2}, Damping(.5));
    Check(std::abs(sim->Probability(4) - .25) < 1.e-5, "adjoint damping");
    std::vector<double> probabilities(16);
    probabilities[1] = 1.;
    sim->ApplyQuantumChannel({1, 0}, QuantumChannel::Pauli(probabilities));
    Check(std::abs(sim->Probability(6) - .25) < 1.e-5, "correlated Pauli order");
    sim->RestoreState();
    Check(std::abs(sim->Probability(4) - .5) < 1.e-5, "Pauli channel restore");
    if (backend == SimulatorType::kGpuSim)
    {
        auto wide = Create(backend, Method::kPauliPropagator, 65);
        wide->ApplyX(64);
        Check(std::abs(wide->MarginalProbabilities({64, 0}).at(1) - 1.) < 1.e-5, "wide Pauli subset");
    }
}
} // namespace

int main(int argc, char **)
{
    try
    {
        const auto backend = argc > 1 ? SimulatorType::kGpuSim : SimulatorType::kQCSim;
#ifdef __linux__
        if (argc > 1 && (!Factory::InitGpuLibraryWithMute() || !Factory::GetGpuLibrary()->Optional().MPSApplyOperatorAndNormalize))
            return 77;
#endif
        Check(EvolvesExactQuantumChannels(backend, Method::kPauliPropagator), "exact Pauli planning");
        Check(SamplesQuantumChannels(backend, Method::kStatevector) && SamplesQuantumChannels(backend, Method::kMatrixProductState),
              "native trajectory planning");
        Filters(backend);
        Measurements(backend);
        TensorOptions(backend);
        MixedChannels(backend);
        Trajectories(backend);
        DenseBatches(backend);
        Routing(backend);
        TensorBatches(backend);
        AdjointChannels(backend);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
