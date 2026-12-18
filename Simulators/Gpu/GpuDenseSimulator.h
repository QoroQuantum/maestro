#pragma once
#if defined(INCLUDED_BY_FACTORY) && defined(__linux__)
#include "../Fusion/MatrixOperationBatch.h"
#include "ImmediateGpuSimulator.h"

namespace Simulators::Private
{
class GpuDenseSimulator : public ImmediateGpuSimulator, public MatrixOperationBatch
{
  protected:
    virtual GpuExtensionView DenseApi() const = 0;

    bool CanBatch() const final
    {
        if (HasObserversOtherThan(gateCounterObserver.get()) || configuration.GetConfiguration("reproducible_trajectory") == "true")
            return false;
        return GetSimulationType() == SimulationType::kDensityMatrix ? DenseApi().Has(&GpuApi::DMApplyOperations)
                                                                     : DenseApi().Has(&GpuApi::StateVectorApplyMatrices);
    }

    bool QueueGate(const FusionGate *original, const Types::qubits_vector &targets, const Eigen::MatrixXcd &matrix) final
    {
        if (!collecting)
            return false;
        Operation op{original ? original->Targets() : targets, original ? original->Matrix() : matrix};
        if (!(NormDeviation(op.matrix) <= kNormDeviationTolerance))
        {
            FlushBatch();
            return false;
        }
        operations.push_back(std::move(op));
        NotifyObservers(operations.back().targets);
        return true;
    }

    void ApplyBatch(const std::vector<Operation> &batch) final
    {
        const bool density = GetSimulationType() == SimulationType::kDensityMatrix;
        std::vector<int> kinds, widths, sites;
        std::vector<double> data;
        for (const auto &op : batch)
        {
            kinds.push_back(op.superoperator);
            widths.push_back(static_cast<int>(op.targets.size()));
            sites.insert(sites.end(), op.targets.begin(), op.targets.end());
            // The statevector sequence uses row major. Density operations
            // use the same column-major layout as single calls.
            if (density)
            {
                const auto *first = reinterpret_cast<const double *>(op.matrix.data());
                data.insert(data.end(), first, first + 2 * op.matrix.size());
            }
            else
                for (Eigen::Index row = 0; row < op.matrix.rows(); ++row)
                    for (Eigen::Index col = 0; col < op.matrix.cols(); ++col)
                    {
                        data.push_back(op.matrix(row, col).real());
                        data.push_back(op.matrix(row, col).imag());
                    }
        }
        const auto api = DenseApi();
        const int count = static_cast<int>(batch.size());
        RequireGateSuccess(density ? api.Call(&GpuApi::DMApplyOperations, count, kinds.data(), widths.data(), sites.data(), data.data())
                                   : api.Call(&GpuApi::StateVectorApplyMatrices, count, widths.data(), sites.data(), data.data()),
                           "operation batch");
    }
};
} // namespace Simulators::Private
#endif
