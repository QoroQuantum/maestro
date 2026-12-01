#include "TransformPipeline.h"

#include "CausalConeTransform.h"
#include "Execution/SimulatorConfig.h"
#include "ParityReductionTransform.h"

#include <algorithm>
#include <stdexcept>

namespace MaestroExecution
{
namespace
{
size_t RegisterWidth(const TransformContext &ctx)
{
    size_t width = ctx.circuit->GetMaxQubitIndex() + 1;
    for (const auto &observable : ctx.observables)
        width = std::max(width, observable.size());
    return std::max(size_t{1}, width);
}
} // namespace

void TransformPipeline::ApplyParity(TransformContext &ctx)
{
    ParityReductionTransform parity;
    if (!parity.IsApplicable(ctx))
        return;
    parity.Apply(ctx);
    if (ctx.auto_reduced)
        ctx.applied_transforms.emplace_back(parity.Name());
    ctx.qubits_after = RegisterWidth(ctx);
}

void TransformPipeline::Tighten(TransformContext &ctx, size_t original_width, bool retry_parity)
{
    TightenEstimationGroup(ctx, original_width, retry_parity, nullptr);
}

void TightenEstimationGroup(TransformContext &ctx, size_t original_width, bool retry_parity, const ConeSource *source)
{
    CausalConeTransform cone;
    const auto previous = ctx.circuit;
    std::vector<std::string> original_observables;
    const auto apply_cone = [&](const ConeSource *prepared) {
        if (!cone.IsApplicable(ctx))
            return;
        const auto before = ctx.circuit;
        auto observables = ctx.observables;
        bool normalized = false;
        if (prepared)
        {
            ApplyPreparedCone(ctx, *prepared);
            normalized = prepared->normalized_zz;
        }
        else
            normalized = ApplyCausalCone(ctx, CanNormalizeZZ(ctx.config));
        if (before != ctx.circuit || observables != ctx.observables)
            ctx.applied_transforms.emplace_back(cone.Name());
        if (normalized && retry_parity && ctx.config.auto_reduce)
            original_observables = std::move(observables);
    };
    apply_cone(source);
    if (retry_parity && (previous != ctx.circuit || RegisterWidth(ctx) < original_width))
    {
        TransformPipeline::ApplyParity(ctx);
        // The diagonal form can hide a single ZZ parity generator behind
        // three phase rotations. Retry on the original gate decomposition
        // after removing spectators, keeping the smaller viable register.
        if (!ctx.auto_reduced && !original_observables.empty())
        {
            auto physical_circuit = previous;
            TransformContext physical{physical_circuit, original_observables, ctx.simulator_type, ctx.config};
            ApplyPreparedCone(physical, PrepareConeSource(previous, 0, false));
            TransformPipeline::ApplyParity(physical);
            if (physical.auto_reduced && RegisterWidth(physical) <= RegisterWidth(ctx))
            {
                ctx.circuit = std::move(physical_circuit);
                ctx.observables = std::move(original_observables);
                ctx.expectation_factors = std::move(physical.expectation_factors);
                ctx.auto_reduced = true;
                ctx.applied_transforms.push_back(physical.applied_transforms.back());
            }
        }
        if (ctx.auto_reduced)
            apply_cone(nullptr);
    }
    ctx.qubits_after = RegisterWidth(ctx);
}

void TransformPipeline::Run(TransformContext &ctx)
{
    if (!ctx.circuit)
        throw std::invalid_argument("TransformPipeline requires a non-null circuit.");
    ctx.qubits_before = RegisterWidth(ctx);
    ctx.applied_transforms.clear();
    ctx.auto_reduced = false;
    ctx.expectation_factors.assign(ctx.observables.size(), 1.0);
    ApplyParity(ctx);
    Tighten(ctx, ctx.qubits_before, !ctx.auto_reduced);
}
} // namespace MaestroExecution
