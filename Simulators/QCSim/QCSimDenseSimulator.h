#pragma once
#if defined(INCLUDED_BY_FACTORY)
#include "../Fusion/BackendOperationBatch.h"
#include "DenseGateBatch.h"
#include "QCSimGateSimulator.h"

namespace Simulators::Private
{
template <class Operation> class QCSimDenseSimulator : public QCSimGateSimulator, public BackendOperationBatch
{
  public:
    void FlushBatch() final
    {
        if (operations.empty())
            return;
        // QCSim may have applied a prefix if the batch throws. Never replay it.
        try
        {
            ApplyBatch(operations);
        }
        catch (...)
        {
            operations.clear();
            throw;
        }
        operations.clear();
    }

    void DiscardBatch() final
    {
        operations.clear();
    }

  protected:
    bool CanBatchElements(size_t count) const
    {
        // A reproducible trajectory keeps the scalar kernels' rounding at every draw.
        // Observers on the immediate backend may read the state in their callback.
        // Its own circuit-position observer only counts submitted gates.
        return QC::detail::DenseGateBatch<Eigen::MatrixXcd>::Enabled(count, 4, enableMultithreading) && !HasObserversOtherThan(gateCounterObserver.get()) &&
               configuration.GetConfiguration("reproducible_trajectory") != "true";
    }

    void AppendOperation(Operation operation)
    {
        operations.push_back(std::move(operation));
    }

  private:
    std::size_t BeginSubmission() final
    {
        // Flush only completed submissions, before recording the rollback point.
        if (!collecting && operations.size() >= 128)
            FlushBatch();
        return operations.size();
    }

    void RollbackSubmission(std::size_t start) noexcept final
    {
        while (operations.size() > start)
            operations.pop_back();
    }

    virtual void ApplyBatch(const std::vector<Operation> &batch) = 0;
    std::vector<Operation> operations;
};
} // namespace Simulators::Private
#endif
