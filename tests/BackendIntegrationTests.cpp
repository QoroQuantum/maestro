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
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
