#pragma once

#include "../../Circuit/Operations/QuantumGates.h"
#include "../Interfaces/Simulator.h"
#include "../TensorNetworks/RoutingConfig.h"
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
           sim.GetGateFusionMaxQubits() == 2 && dynamic_cast<const ICompletedFusionWindow *>(&sim) &&
           sim.GetConfiguration(RoutingConfig::kFusionBranchRelease) == "true";
}

// Follow two-site blocks to their next change of partner, including across repeated layers.
// At the end of a branch sweep, a disjoint eviction can move a leaf far from the neighbor
// the router just visited. Finish its repeated interaction before that eviction, keeping
// all one-site gates that precede it. Later one-site gates can join the next block.
template <typename Time = Types::time_type>
inline std::vector<std::pair<size_t, Types::qubit_t>> CompletedPairReleases(const std::vector<std::shared_ptr<Circuits::IOperation<Time>>> &operations,
                                                                            bool swapRelabels)
{
    using Qubit = Types::qubit_t;
    using Type = Circuits::OperationType;
    using Kind = Circuits::QuantumGateType;
    constexpr size_t none = static_cast<size_t>(-1);

    struct Wire
    {
        size_t block = static_cast<size_t>(-1);
        size_t degree = 0;
        Qubit neighbors[2]{};
        bool afterOpaque = false;

        void RecordNeighbor(Qubit q)
        {
            if (degree > 2 || std::find(neighbors, neighbors + degree, q) != neighbors + degree)
                return;
            if (degree < 2)
                neighbors[degree] = q;
            ++degree;
        }
    };

    struct Block
    {
        Qubit a, b;
        size_t lastPair, lastLocal;
        bool candidate, repeated;
    };

    std::unordered_map<Qubit, Wire> wires;
    std::vector<Block> blocks;
    std::vector<std::pair<size_t, Qubit>> releases;
    size_t lastEviction = 0, previous = none;

    const auto retire = [&](size_t id) {
        if (id == none)
            return;
        auto &block = blocks[id];
        auto &a = wires.at(block.a), &b = wires.at(block.b);
        a.block = b.block = none;
        block.candidate = block.candidate && block.repeated && lastEviction > block.lastPair;
    };
    const auto finishSpan = [&] {
        for (auto &[q, wire] : wires)
            retire(wire.block);
        for (const auto &block : blocks)
            if (block.candidate)
            {
                const auto &a = wires.at(block.a), &b = wires.at(block.b);
                if ((a.degree == 1 && b.degree == 2) || (a.degree == 2 && b.degree == 1))
                    releases.emplace_back(block.lastLocal, block.a);
            }
        wires.clear();
        blocks.clear();
        lastEviction = 0;
        previous = none;
    };

    for (size_t i = 0; i < operations.size(); ++i)
    {
        const auto &op = operations[i];
        if (!op)
            return {};
        const auto type = op->GetType();
        if (type != Type::kGate && type != Type::kQuantumChannel && type != Type::kDelay)
        {
            finishSpan(); // Measurement, reset, classical operations and explicit barriers flush the cache.
            continue;
        }
        const auto *gate = type == Type::kGate ? dynamic_cast<const Circuits::IQuantumGate<Time> *>(op.get()) : nullptr;
        if (!gate || gate->GetGateType() == Kind::kNone || gate->GetNumQubits() == 0 || gate->GetNumQubits() > 2)
        {
            // Channels, idle operations and opaque or decomposed gates need not flush the cache.
            // Protect the pending and next block on their operands, which can fuse across the operation.
            for (const auto q : op->AffectedQubits())
            {
                auto &wire = wires[q];
                if (wire.block != none)
                    blocks[wire.block].candidate = false;
                retire(wire.block);
                wire.afterOpaque = true;
            }
            previous = none;
            continue;
        }
        const auto a = gate->GetQubit(0);
        auto &left = wires[a];
        if (gate->GetNumQubits() == 1)
        {
            if (left.block != none && blocks[left.block].lastPair >= lastEviction)
                blocks[left.block].lastLocal = i;
            continue;
        }
        const auto b = gate->GetQubit(1);
        auto &right = wires[b];
        left.RecordNeighbor(b);
        right.RecordNeighbor(a);
        const bool relabel = swapRelabels && gate->GetGateType() == Kind::kSwapGateType;
        if (!relabel && left.block != none && left.block == right.block)
        {
            auto &block = blocks[left.block];
            block.lastPair = block.lastLocal = i;
            block.repeated = true;
            previous = left.block;
            continue;
        }
        const bool entered = previous != none && (previous == left.block || previous == right.block) && !left.afterOpaque && !right.afterOpaque;
        left.afterOpaque = right.afterOpaque = false;
        const bool evicts = left.block != none || right.block != none;
        retire(left.block);
        retire(right.block);
        if (evicts)
            lastEviction = i;
        if (relabel)
            previous = none;
        else
        {
            previous = left.block = right.block = blocks.size();
            blocks.push_back({a, b, i, i, entered, false});
        }
    }
    finishSpan();
    std::sort(releases.begin(), releases.end());
    return releases;
}
} // namespace Simulators
