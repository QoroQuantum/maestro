#pragma once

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

    template <class Emit> static void Submit(BackendOperationBatch *batch, Emit emit)
    {
        if (!batch)
            return emit();
        if (!batch->CanBatch())
        {
            // OpenMP team availability can change between calls.
            batch->FlushBatch();
            return emit();
        }

        struct Submission
        {
            bool &collecting;

            ~Submission()
            {
                collecting = false;
            }
        } submission{batch->collecting};

        batch->collecting = true;
        emit();
    }

  protected:
    virtual bool CanBatch() const = 0;
    bool collecting = false;
};
} // namespace Simulators::Private
