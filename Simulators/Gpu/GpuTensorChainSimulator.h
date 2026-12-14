#pragma once
#if defined(INCLUDED_BY_FACTORY) && defined(__linux__)
#include "../TensorNetworks/TensorChainRouting.h"
#include "ImmediateGpuSimulator.h"

namespace Simulators::Private
{
class GpuTensorChainSimulator : public TensorChainRouting<ImmediateGpuSimulator>
{
  protected:
    explicit GpuTensorChainSimulator(bool isOperatorChain) : TensorChainRouting(isOperatorChain)
    {
    }

    // Let the plugin apply the full matrix so it keeps the MPS phase and the MPO trace.
    // A common scalar times identity or SWAP can leave every bond untouched.
    void RecordGpuTwoQubitMatrix(Types::qubit_t q0, Types::qubit_t q1, const Eigen::Matrix4cd &gate)
    {
        const auto scale = gate(0, 0);
        if (scale != 0. && gate(1, 1) == scale && gate == scale * Eigen::Matrix4cd::Identity())
            RecordExecutedTwoQubitGate(q0, q1, false, 1., MapCheck::ScaledIdentity);
        else if (swapGatesRelabelQubits && IsExactSwapMatrix(gate, scale))
            RecordExecutedTwoQubitGate(q0, q1, true, 4., scale == 1. ? MapCheck::None : MapCheck::ScaledSwap);
        else
            RecordExecutedTwoQubitGate(q0, q1, false, EffectiveSchmidtRank(gate));
    }

    using MeetingPositionCallback = int64_t (*)(void *, const int64_t *);

    virtual MeetingPositionCallback GetMeetingPositionCallback() const
    {
        return &FindBestMeetingPosition;
    }

    static int64_t FindBestMeetingPosition(void *thisPtr, const int64_t *bonds) noexcept
    {
        auto *self = static_cast<GpuTensorChainSimulator *>(thisPtr);
        try
        {
            return self->PlanMeetingPosition(bonds, self->nrQubits ? self->nrQubits - 1 : 0);
        }
        catch (...)
        {
            self->InvalidateDummyHistory();
            return -1;
        }
    }

    static void BondDimCallback(void *thisPtr, const int64_t *bondDims)
    {
        GpuTensorChainSimulator *self = static_cast<GpuTensorChainSimulator *>(thisPtr);
        return self->BondDimCallbackFunc(bondDims);
    }

    static void BondSummaryCallback(void *thisPtr, int64_t maximum)
    {
        auto *self = static_cast<GpuTensorChainSimulator *>(thisPtr);
        if (maximum > 0)
            self->curMaxBondDim = std::max(self->curMaxBondDim, static_cast<size_t>(maximum));
    }

    void BondDimCallbackFunc(const int64_t *bondDims)
    {
        if (bondDims)
        {
            const size_t nQ = GetNumberOfQubits();
            for (int i = 0; i < static_cast<int>(nQ) - 1; ++i)
                if (static_cast<size_t>(bondDims[i]) > curMaxBondDim)
                    curMaxBondDim = static_cast<size_t>(bondDims[i]);
        }
    }
};
} // namespace Simulators::Private
#endif
