#pragma once
#include "../../Types.h"
#include <Eigen/Core>
#include <cstddef>

namespace Simulators
{
struct FusionGate;
}

namespace Simulators::Private
{
// An immediate backend may collect operations emitted by the fusion cache.
// Calls from other clients of the same backend still execute immediately.
class BackendOperationBatch
{
  public:
    virtual ~BackendOperationBatch() = default;
    virtual void FlushBatch() = 0;
    virtual void DiscardBatch() = 0;

    // Matrix-oriented backends can accept named gates before dispatch into
    // individual entry points. Other backends collect inside those calls.
    virtual bool QueueGate(const FusionGate *, const Types::qubits_vector &, const Eigen::MatrixXcd &)
    {
        return false;
    }

    template <class Emit> static void Submit(BackendOperationBatch *batch, Emit emit)
    {
        if (!batch)
            return emit();
        if (!batch->collecting && !batch->CanBatch())
        {
            // OpenMP team availability can change between calls.
            batch->FlushBatch();
            return emit();
        }

        const auto start = batch->BeginSubmission();

        struct Submission
        {
            bool &collecting;
            bool previous;

            ~Submission()
            {
                collecting = previous;
            }
        } submission{batch->collecting, batch->collecting};

        batch->collecting = true;
        try
        {
            emit();
        }
        catch (...)
        {
            // Fusion retains a failed block for retry. Keep only the earlier successful submissions.
            batch->RollbackSubmission(start);
            throw;
        }
    }

  protected:
    virtual bool CanBatch() const = 0;
    virtual std::size_t BeginSubmission() = 0;
    virtual void RollbackSubmission(std::size_t start) noexcept = 0;
    bool collecting = false;
};
} // namespace Simulators::Private
