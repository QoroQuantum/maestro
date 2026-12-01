#pragma once

#include "../../Circuit/Operations/QuantumGates.h"
#include "../Interfaces/Simulator.h"
#include <algorithm>
#include <memory>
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
        size_t nextPair;
        Types::qubit_t partner;
    };

    std::unordered_map<Types::qubit_t, LastUse> last;
    std::vector<std::pair<size_t, Types::qubit_t>> releases;
    const size_t endOfWindow = operations.size();
    size_t latestEviction = 0;
    for (size_t i = operations.size(); i-- > 0;)
    {
        const auto *gate = dynamic_cast<const Circuits::IQuantumGate<> *>(operations[i].get());
        if (!gate || gate->GetType() != Circuits::OperationType::kGate || gate->GetGateType() == Circuits::QuantumGateType::kNone)
            return {};
        const auto arity = gate->GetNumQubits();
        if (arity == 0 || arity > 2)
            return {};
        const auto first = gate->GetQubit(0);
        auto &a = last.try_emplace(first, LastUse{i, endOfWindow, first}).first->second;
        if (arity == 1)
            continue;
        const auto second = gate->GetQubit(1);
        auto &b = last.try_emplace(second, LastUse{i, endOfWindow, second}).first->second;
        if (gate->GetGateType() != Circuits::QuantumGateType::kSwapGateType || !swapRelabels)
        {
            // Both operands must have this pair as their final two-site interaction.
            // Any remaining one-site gates can join it through the later final use.
            const auto end = std::max(a.index, b.index);
            if (a.nextPair == endOfWindow && b.nextPair == endOfWindow && end < latestEviction)
                releases.emplace_back(end, first);
            // Either operand's first change of partner evicts this block. A
            // disjoint pair can finish its local gates up to that eviction.
            const auto eviction = std::min(a.partner != second ? a.nextPair : endOfWindow, b.partner != first ? b.nextPair : endOfWindow);
            if (eviction != endOfWindow)
                latestEviction = std::max(latestEviction, eviction);
        }
        a.partner = second;
        b.partner = first;
        a.nextPair = b.nextPair = i;
    }
    std::sort(releases.begin(), releases.end());
    return releases;
}
} // namespace Simulators
