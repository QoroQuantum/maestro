#pragma once

#include "../../Circuit/Operations/QuantumGates.h"
#include "../Interfaces/Simulator.h"
#include <algorithm>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Simulators
{
inline bool UsesTwoSiteChainFusion(const ISimulator &sim)
{
    const auto method = sim.GetSimulationType();
    return (method == SimulationType::kMatrixProductState || method == SimulationType::kMatrixProductOperator) && sim.IsGateFusionEnabled() &&
           sim.GetGateFusionMaxQubits() == 2;
}

// A disjoint routed gate can move the operands of a pending MPS or MPO pair far apart.
// Find pairs that have finished fusing before a later routed interaction.
// Each result identifies the final source operation and one qubit of its pair.
inline std::vector<std::pair<size_t, Types::qubit_t>> CompletedPairReleases(const std::vector<std::shared_ptr<Circuits::IOperation<>>> &operations,
                                                                            bool swapRelabels)
{
    struct LastUse
    {
        size_t index;
        std::optional<Types::qubit_t> partner;
    };

    std::unordered_map<Types::qubit_t, LastUse> last;
    std::vector<std::pair<size_t, Types::qubit_t>> releases;
    size_t lastEvictedPair = 0;
    for (size_t i = operations.size(); i-- > 0;)
    {
        const auto *gate = dynamic_cast<const Circuits::IQuantumGate<> *>(operations[i].get());
        if (!gate || gate->GetType() != Circuits::OperationType::kGate || gate->GetGateType() == Circuits::QuantumGateType::kNone)
            return {};
        const auto arity = gate->GetNumQubits();
        if (arity == 0 || arity > 2)
            return {};
        const auto first = gate->GetQubit(0);
        auto &a = last.try_emplace(first, LastUse{i, {}}).first->second;
        if (arity == 1)
            continue;
        const auto second = gate->GetQubit(1);
        auto &b = last.try_emplace(second, LastUse{i, {}}).first->second;
        if (gate->GetGateType() != Circuits::QuantumGateType::kSwapGateType || !swapRelabels)
        {
            // Both operands must have this pair as their final two-site interaction.
            // Any remaining one-site gates can join it through the later final use.
            const auto end = std::max(a.index, b.index);
            if (!a.partner && !b.partner && end < lastEvictedPair)
                releases.emplace_back(end, first);
            // A later pair only overtakes this one if a partner change forces it
            // out of the cache. Other terminal pairs can all wait for the flush.
            if ((a.partner && *a.partner != second) || (b.partner && *b.partner != first))
                lastEvictedPair = std::max(lastEvictedPair, i);
        }
        a.partner = second;
        b.partner = first;
    }
    std::sort(releases.begin(), releases.end());
    return releases;
}
} // namespace Simulators
