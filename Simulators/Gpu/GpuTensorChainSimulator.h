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
        RecordTwoQubitMatrix(q0, q1, gate, PairMatrixAction(gate));
    }

    bool TracksDisentangling() const override
    {
        return true;
    }

    void SubmitUnitaries(GpuExtensionView api, const std::vector<Operation> &batch)
    {
        const bool pairs = !operatorChain && api.Has(&GpuApi::MPSApplyTwoQubitMatrices) &&
                           std::all_of(batch.begin(), batch.end(), [](const auto &op) { return op.targets.size() == 2; });
        std::vector<int> widths, sites;
        std::vector<double> data;
        for (const auto &op : batch)
        {
            widths.push_back(static_cast<int>(op.targets.size()));
            sites.insert(sites.end(), op.targets.begin(), op.targets.end());
            if (pairs)
            {
                // The parallel pair API takes row-major matrices, unlike
                // the general ordered sequence API.
                const Eigen::Matrix4cd rowMajor = op.matrix.transpose();
                const auto *first = reinterpret_cast<const double *>(rowMajor.data());
                data.insert(data.end(), first, first + 32);
            }
            else
            {
                const auto *first = reinterpret_cast<const double *>(op.matrix.data());
                data.insert(data.end(), first, first + 2 * op.matrix.size());
            }
        }
        if (pairs)
        {
            const std::vector<unsigned int> targets(sites.begin(), sites.end());
            RequireGateSuccess(api.Call(&GpuApi::MPSApplyTwoQubitMatrices, batch.size(), targets.data(), data.data()), "parallel MPS pairs");
        }
        else
            RequireGateSuccess(api.Call(operatorChain ? &GpuApi::MPOApplyUnitaries : &GpuApi::MPSApplyUnitaries,
                                        batch.size(), widths.data(), sites.data(), data.data()), "tensor unitary batch");
    }

    static void CutCallback(void *context, int32_t, int64_t, int64_t, int64_t rank, int64_t retained, double discarded, double, double) noexcept
    {
        static_cast<TensorStatistics *>(context)->RecordCut(rank, retained, discarded);
    }

    // Recompute automatic split policy from the whole configuration so a
    // replay in arbitrary order agrees with live solver changes.
    void ConfigureSplits(GpuExtensionView api, bool mps)
    {
        const auto limitEntry = mps ? &GpuApi::MPSSetJacobiSvdLimit : &GpuApi::MPOSetJacobiSvdLimit;
        const auto &settings = configuration.GetConfigMap();
        const auto limit = settings.find("jacobi_svd_limit");
        const auto gram = settings.find("mps_use_gram_split");
        const bool forceGesvd = configuration.GetConfiguration(mps ? "matrix_product_state_use_gesvd" : "matrix_product_operator_use_gesvd") == "true";
        if (api.Has(limitEntry) || limit != settings.end())
            RequireGateSuccess(api.Call(limitEntry, forceGesvd ? 0 : limit == settings.end() ? -1 : std::stoi(limit->second)), "Jacobi SVD limit");
        if (mps && (api.Has(&GpuApi::MPSSetUseGramSplit) || gram != settings.end()))
            RequireGateSuccess(api.Call(&GpuApi::MPSSetUseGramSplit, !forceGesvd && gram != settings.end() && RoutingConfig::ParseFlag(gram->second)),
                               "Gram split policy");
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
