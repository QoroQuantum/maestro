#pragma once
#include "BackendOperationBatch.h"
#include "FusionGate.h"

namespace Simulators::Private
{
// Ordered, bounded submissions. A native failure can occur after a prefix
// executed, so remove a submitted batch from the queue before invoking it.
class MatrixOperationBatch : public BackendOperationBatch
{
  protected:
    struct Operation
    {
        Types::qubits_vector targets;
        Eigen::MatrixXcd matrix;
        bool superoperator = false;
    };

    std::vector<Operation> operations;

    virtual void ApplyBatch(const std::vector<Operation> &batch) = 0;

    size_t BeginSubmission() final
    {
        if (!collecting && operations.size() >= 128)
            FlushBatch();
        return operations.size();
    }

    void RollbackSubmission(size_t start) noexcept final
    {
        if (start < operations.size())
            operations.resize(start);
    }

  public:
    void FlushBatch() final
    {
        if (operations.empty())
            return;
        std::vector<Operation> pending;
        pending.swap(operations);
        ApplyBatch(pending);
    }

    void DiscardBatch() final
    {
        operations.clear();
    }
};
} // namespace Simulators::Private
