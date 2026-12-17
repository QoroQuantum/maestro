#include "Simulators/Core/Factory.h"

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
        Filters(backend);
        Measurements(backend);
        TensorOptions(backend);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
