/**
 * @file Circuit.h
 * @ingroup circuits
 * @version 1.0
 *
 * @section DESCRIPTION
 *
 * The circuit class.
 *
 * Contains a list of operations that can be executed on a simulator.
 * Allows setting, getting, adding, replacing and cloning.
 * Also has a function to convert the circuit for distributed computing,
 * replacing the three qubit gates with several gates on less qubits and the
 * swap gates with three cnots.
 */

#pragma once

#ifndef _CIRCUIT_H_
#define _CIRCUIT_H_

#define _USE_MATH_DEFINES
#include <algorithm>
#include <complex>
#include <math.h>
#include <numeric>
#include <set>

#include "../Simulators/Fusion/CompletedPairs.h"
#include "Operations/Conditional.h"
#include "Operations/Delay.h"
#include "Operations/Operations.h"
#include "Operations/QuantumChannelOperation.h"
#include "Operations/QuantumGates.h"
#include "Operations/Reset.h"
#include <vector>

namespace Circuits
{

/**
 * @class Circuit
 * @brief Circuit class for holding the sequence of operations.
 *
 * Contains a sequence of operations that can be executed, supplying a function
 * that allows executing them in a simulator. Allows adding operations and
 * converting them to prepare the circuit for distributed computing.
 * @tparam Time The time type used for operation timing.
 * @sa IOperation
 * @sa ISimulator
 */
template <typename Time = Types::time_type> class Circuit : public IOperation<Time>
{
  public:
    using ExecuteResults = std::unordered_map<std::vector<bool>, size_t, Types::BitsHash>; /**< The results of the execution of
                                                                                              the circuit. */
    using BitMapping = std::unordered_map<Types::qubit_t, Types::qubit_t>;                 /**< The (qu)bit mapping for
                                                                                              remapping. */

    using Operation = IOperation<Time>;                 /**< The operation type. */
    using OperationPtr = std::shared_ptr<Operation>;    /**< The shared pointer to
                                                           the operation type. */
    using OperationsVector = std::vector<OperationPtr>; /**< The vector of operations. */

    using value_type = typename OperationsVector::value_type;
    using allocator_type = typename OperationsVector::allocator_type;
    using pointer = typename OperationsVector::pointer;
    using const_pointer = typename OperationsVector::const_pointer;
    using reference = typename OperationsVector::reference;
    using const_reference = typename OperationsVector::const_reference;
    using size_type = typename OperationsVector::size_type;
    using difference_type = typename OperationsVector::difference_type;

    using iterator = typename OperationsVector::iterator;
    using const_iterator = typename OperationsVector::const_iterator;
    using reverse_iterator = typename OperationsVector::reverse_iterator;
    using const_reverse_iterator = typename OperationsVector::const_reverse_iterator;

    /**
     * @brief Construct a new Circuit object.
     *
     * Constructs a new Circuit object with the given operations.
     * @param ops The operations to add to the circuit.
     * @sa IOperation
     */
    Circuit(const OperationsVector &ops = {}, double globalPhase = 0.) : Operation(), operations(ops), globalPhase_(globalPhase)
    {
    }

    // A scalar exp(i*angle) multiplies every amplitude and has no wire, duration
    // or noise channel. Coherent readout applies this factor once; counts and
    // observable estimates can execute just the physical operations.
    double GetGlobalPhase() const
    {
        return globalPhase_;
    }

    void SetGlobalPhase(double radians)
    {
        globalPhase_ = radians;
    }

    std::complex<double> GlobalPhaseFactor() const
    {
        return std::polar(1., TotalGlobalPhase());
    }

    // Complete a retained state after executing only the physical operations.
    void ApplyGlobalPhase(Simulators::ISimulator &sim) const
    {
        ApplyPhase(sim, PhaseForSimulator(sim.GetType(), sim.GetSimulationType(), sim.GetNumberOfQubits()));
    }

    // Selection knows the method and mapped width before a network starts a shot.
    double PhaseForSimulator(Simulators::SimulatorType type, Simulators::SimulationType method, size_t qubits) const
    {
        const double phase = TotalGlobalPhase();
        if (phase == 0.)
            return 0.;
        using Method = Simulators::SimulationType;
        switch (method)
        {
        case Method::kDensityMatrix:
        case Method::kMatrixProductOperator:
        case Method::kPauliPropagator:
        case Method::kStabilizer:
            return 0.; // These methods do not expose complex state amplitudes.
        case Method::kExtendedStabilizer:
            // QCSim exposes probabilities only. Aer exposes the amplitudes of its decomposition.
            if (type == Simulators::SimulatorType::kQCSim)
                return 0.;
            break;
        case Method::kOther:
            throw std::invalid_argument("This simulator cannot apply a circuit global phase directly. Use ExecutePhysicalOperations and multiply its "
                                        "complex amplitudes by GlobalPhaseFactor().");
        default:
            break;
        }
        if (qubits == 0)
            throw std::invalid_argument("For an empty register the only amplitude is the circuit's GlobalPhaseFactor().");
        return phase;
    }

    /**
     * @brief Execute the circuit on the given simulator.
     *
     * Executes the circuit on the given simulator.
     * @param sim The simulator to execute the circuit on.
     * @param state The classical state containing the classical bits.
     * @sa ISimulator
     * @sa OperationState
     */
    void Execute(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state) const override
    {
        ExecuteBD(sim, state);
    }

    /**
     * @brief Execute the circuit on the given simulator.
     *
     * Executes the circuit on the given simulator.
     * @param sim The simulator to execute the circuit on.
     * @param state The classical state containing the classical bits.
     * @param curMaxBondDim Pointer to the current maximum bond dimension, if
     * applicable.
     * @sa ISimulator
     * @sa OperationState
     */
    void ExecuteBD(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim = nullptr) const
    {
        ExecuteWithPhase(sim, state, curMaxBondDim, true);
    }

    // Apply a fragment of an already running shot, preserving its classical register.
    void ExecuteContinuation(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim = nullptr) const
    {
        ExecuteWithPhase(sim, state, curMaxBondDim, false);
    }

    // Preserve the existing classical register and evolve up to a global phase.
    // Readouts insensitive to the phase, or applying it separately, use this path.
    void ExecutePhysicalOperations(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim = nullptr) const
    {
        if (!sim)
            return;
        for (const auto &op : operations)
            ExecuteOperation(op, sim, state, curMaxBondDim);
        FinishPhysicalOperations(sim, curMaxBondDim);
    }

    bool HasFusionBranchReleases(const Simulators::ISimulator &sim) const
    {
        return Simulators::UsesTwoSiteChainFusion(sim) && !Simulators::CompletedPairReleases(operations, sim.SwapGatesRelabelQubits()).empty();
    }

    // Release positions are sorted by source index. Between them the ordinary
    // execution loop runs without consulting a schedule on each gate.
    void ExecuteWithFusionReleases(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim,
                                   const std::vector<std::pair<size_t, Types::qubit_t>> &completedPairs) const
    {
        if (!sim)
            return;

        auto op = operations.begin();
        for (const auto &[lastUse, qubit] : completedPairs)
        {
            for (; op != operations.end() && static_cast<size_t>(op - operations.begin()) <= lastUse; ++op)
                ExecuteOperation(*op, sim, state, curMaxBondDim);
            sim->FlushCompletedFusionPair(qubit);
        }
        for (; op != operations.end(); ++op)
            ExecuteOperation(*op, sim, state, curMaxBondDim);
        FinishPhysicalOperations(sim, curMaxBondDim);
    }

    /**
     * @brief Get the type of the circuit.
     *
     * Returns the type of the circuit.
     * @return The type of the circuit.
     * @sa OperationType
     */
    OperationType GetType() const override
    {
        return OperationType::kComposite;
    }

    /**
     * @brief Adds an operation to the circuit.
     *
     * Adds an operation to the circuit.
     * @param op The operation to add.
     * @sa IOperation
     */
    void AddOperation(const OperationPtr &op)
    {
        operations.push_back(op);
    }

    /**
     * @brief Adds a delay (idle) operation on the specified qubit.
     * @param qubit The target qubit.
     * @param duration The physical duration in seconds.
     */
    void Delay(Types::qubit_t qubit, Time duration)
    {
        operations.push_back(std::make_shared<Circuits::Delay<Time>>(qubit, duration));
    }

    /**
     * @brief Replaces an operation in the circuit.
     *
     * Replaces an operation in the circuit.
     * @param index The index of the operation to replace.
     * @param op The operation to replace with.
     * @sa IOperation
     */
    void ReplaceOperation(size_t index, const OperationPtr &op)
    {
        if (index >= operations.size())
            return;
        operations[index] = op;
    }

    /**
     * @brief Set the operations in the circuit.
     *
     * Sets the operations in the circuit.
     * @param ops The operations to set.
     * @sa IOperation
     */
    void SetOperations(const OperationsVector &ops)
    {
        operations = ops;
    }

    /**
     * @brief Adds operations to the circuit.
     *
     * Adds operations to the circuit.
     * @param ops The operations to add.
     * @sa IOperation
     */
    void AddOperations(const OperationsVector &ops)
    {
        operations.insert(operations.end(), ops.begin(), ops.end());
    }

    /**
     * @brief Adds operations from another circuit to the circuit.
     *
     * Adds operations from another circuit to the circuit.
     * @param circuit The circuit to add operations from.
     */
    void AddCircuit(const std::shared_ptr<Circuit<Time>> &circuit)
    {
        AddOperations(circuit->GetOperations());
        globalPhase_ += circuit->globalPhase_;
    }

    /**
     * @brief Get the operations in the circuit.
     *
     * Returns the operations in the circuit.
     * @return The operations in the circuit.
     * @sa IOperation
     */
    const OperationsVector &GetOperations() const
    {
        return operations;
    }

    /**
     * @brief Clears the operations from the circuit.
     *
     * Removes all operations from the circuit.
     */
    void Clear()
    {
        operations.clear();
        globalPhase_ = 0.;
    }

    /**
     * @brief Get a shared pointer to a clone of this object.
     *
     * Returns a shared pointer to a copy of this object.
     * @return A shared pointer to this object.
     */
    OperationPtr Clone() const override
    {
        OperationsVector newops;

        for (auto &op : operations)
            newops.emplace_back(op->Clone());

        return std::make_shared<Circuit<Time>>(newops, globalPhase_);
    }

    /**
     * @brief Whether an execution needs entropy for classical random operations.
     */
    bool HasUnseededRandomOperations() const
    {
        for (const auto &op : operations)
        {
            if (op->GetType() == OperationType::kRandomGen && !std::static_pointer_cast<Random<Time>>(op)->HasExplicitSeed())
                return true;
            if (op->GetType() == OperationType::kConditionalRandomGen &&
                !std::static_pointer_cast<Random<Time>>(std::static_pointer_cast<ConditionalRandomGen<Time>>(op)->GetOperation())->HasExplicitSeed())
                return true;
            if (op->GetType() == OperationType::kComposite && std::static_pointer_cast<Circuit<Time>>(op)->HasUnseededRandomOperations())
                return true;
        }
        return false;
    }

    /**
     * @brief Copy a circuit for one execution job, isolating classical RNGs.
     *
     * Gates and measurements can be shared, but Random operations own mutable
     * generators. Conditional generators and nested circuits need isolation too.
     * Deriving streams by position makes the result independent of scheduling.
     */
    std::shared_ptr<Circuit<Time>> CloneForExecution(uint64_t stream, uint64_t defaultSeed = 0) const
    {
        OperationsVector newops;
        newops.reserve(operations.size());
        for (size_t i = 0; i < operations.size(); ++i)
        {
            const auto &op = operations[i];
            switch (op->GetType())
            {
            case OperationType::kRandomGen:
                newops.push_back(std::static_pointer_cast<Random<Time>>(op)->CloneForExecution(Simulators::IState::DeriveSeed(stream, i), defaultSeed));
                break;
            case OperationType::kConditionalRandomGen: {
                auto copy = std::static_pointer_cast<ConditionalRandomGen<Time>>(op->Clone());
                copy->SetOperation(
                    std::static_pointer_cast<Random<Time>>(copy->GetOperation())->CloneForExecution(Simulators::IState::DeriveSeed(stream, i), defaultSeed));
                newops.push_back(std::move(copy));
                break;
            }
            case OperationType::kComposite:
                newops.push_back(std::static_pointer_cast<Circuit<Time>>(op)->CloneForExecution(Simulators::IState::DeriveSeed(stream, i), defaultSeed));
                break;
            default:
                newops.push_back(op);
                break;
            }
        }
        return std::make_shared<Circuit<Time>>(newops, globalPhase_);
    }

    /**
     * @brief Get a shared pointer to a clone of this object, but without cloning
     * the operations.
     *
     * Returns a shared pointer to a copy of this object, flyweight stype.
     * @return A shared pointer to this object.
     */
    OperationPtr CloneFlyweight() const
    {
        OperationsVector newops;

        for (auto &op : operations)
            newops.push_back(op);

        return std::make_shared<Circuit<Time>>(newops, globalPhase_);
    }

    /**
     * @brief Creates a new circuit with terminal measurements removed.
     *
     * Creates a new circuit holding shared pointers to the original operations
     * (without cloning unmodified operations), removing measurements at the end
     * of the circuit on qubits that have no subsequent quantum gates, resets, or
     * quantum channels applied after them and whose classical target bits are not
     * read by any subsequent conditional operation before being overwritten.
     * Multiple consecutive measurements on the same qubit at the end are all
     * removed, while mid-circuit measurements and resets are retained.
     *
     * @return A shared pointer to the new circuit without terminal measurements.
     */
    std::shared_ptr<Circuit<Time>> RemoveEndMeasurements() const
    {
        std::unordered_set<size_t> neededBits;
        return RemoveEndMeasurementsBefore(neededBits);
    }

    using MeasurementMasks = std::vector<std::vector<bool>>;

    static OperationPtr SelectMeasurementPairs(const OperationPtr &op, const std::vector<bool> &keep)
    {
        if (std::none_of(keep.begin(), keep.end(), [](bool k) { return k; }))
            return nullptr;
        if (std::all_of(keep.begin(), keep.end(), [](bool k) { return k; }))
            return op;
        const auto conditional = op->IsConditional() ? std::static_pointer_cast<ConditionalMeasurement<Time>>(op) : nullptr;
        const auto measurement = std::static_pointer_cast<MeasurementOperation<Time>>(conditional ? conditional->GetOperation() : op);
        std::vector<std::pair<Types::qubit_t, size_t>> pairs;
        std::vector<ReadoutRates> rates;
        const auto &sourceRates = measurement->GetReadout();
        for (size_t i = 0; i < keep.size(); ++i)
            if (keep[i])
            {
                pairs.emplace_back(measurement->GetQubits()[i], measurement->GetBitsIndices()[i]);
                if (!sourceRates.empty())
                    rates.push_back(i < sourceRates.size() ? sourceRates[i] : ReadoutRates{});
            }
        auto subset = std::make_shared<MeasurementOperation<Time>>(pairs, measurement->GetDelay());
        subset->SetReadout(std::move(rates));
        subset->SetNoiseless(measurement->IsNoiseless());
        if (conditional)
        {
            auto guarded = std::make_shared<ConditionalMeasurement<Time>>(subset, conditional->GetCondition(), conditional->GetDelay());
            guarded->SetNoiseless(conditional->IsNoiseless());
            return guarded;
        }
        return subset;
    }

    // Start with the classical bits required after this fragment and return the
    // bits it can read before overwriting them. Quantum liveness is fragment-local.
    // The optional per-pair mask lets incremental evolution identify the readout
    // used only by a following fragment, including only part of a register measurement.
    std::shared_ptr<Circuit<Time>> RemoveEndMeasurementsBefore(std::unordered_set<size_t> &neededBits, MeasurementMasks *masks = nullptr) const
    {
        if (masks)
            masks->assign(operations.size(), {});
        std::unordered_set<Types::qubit_t> activeQubits;
        OperationsVector retained;
        retained.reserve(operations.size());

        for (auto it = operations.rbegin(); it != operations.rend(); ++it)
        {
            const auto &op = *it;
            if (!op)
                continue;

            const auto type = op->GetType();
            if (type == OperationType::kMeasurement || type == OperationType::kConditionalMeasurement)
            {
                std::shared_ptr<MeasurementOperation<Time>> meas;
                std::shared_ptr<ConditionalMeasurement<Time>> condMeas;

                if (type == OperationType::kMeasurement)
                {
                    meas = std::static_pointer_cast<MeasurementOperation<Time>>(op);
                }
                else
                {
                    condMeas = std::static_pointer_cast<ConditionalMeasurement<Time>>(op);
                    meas = std::static_pointer_cast<MeasurementOperation<Time>>(condMeas->GetOperation());
                }

                if (!meas)
                    continue;

                const auto &qubits = meas->GetQubits();
                const auto &bits = meas->GetBitsIndices();
                const size_t count = std::min(qubits.size(), bits.size());
                if (count == 0)
                    continue;

                std::vector<bool> keepFlags(count, false);
                size_t keptCount = 0;
                std::unordered_set<size_t> conditionalWrites;

                for (size_t idx = count; idx-- > 0;)
                {
                    const auto q = qubits[idx];
                    const auto b = bits[idx];
                    // All pairs in a guarded register measurement share one
                    // predicate. When it fires, only the last write to b survives.
                    const bool lastWrite = !condMeas || count == 1 || conditionalWrites.insert(b).second;
                    if (activeQubits.count(q) > 0 || (lastWrite && neededBits.count(b) > 0))
                    {
                        keepFlags[idx] = true;
                        ++keptCount;
                        if (type == OperationType::kMeasurement)
                            neededBits.erase(b);
                    }
                }

                if (masks)
                    (*masks)[static_cast<size_t>(operations.rend() - it - 1)] = keepFlags;
                if (keptCount == 0)
                    continue;

                if (type == OperationType::kConditionalMeasurement)
                {
                    const auto condBits = condMeas->AffectedBits();
                    neededBits.insert(condBits.begin(), condBits.end());
                }

                retained.push_back(keptCount == count ? op : SelectMeasurementPairs(op, keepFlags));
            }
            else
            {
                retained.push_back(op);

                switch (type)
                {
                case OperationType::kGate:
                case OperationType::kReset:
                case OperationType::kQuantumChannel: {
                    const auto qs = op->AffectedQubits();
                    activeQubits.insert(qs.begin(), qs.end());
                    break;
                }
                case OperationType::kConditionalGate: {
                    const auto qs = op->AffectedQubits();
                    activeQubits.insert(qs.begin(), qs.end());
                    const auto bs = op->AffectedBits();
                    neededBits.insert(bs.begin(), bs.end());
                    break;
                }
                case OperationType::kRandomGen: {
                    const auto bs = op->AffectedBits();
                    for (const auto b : bs)
                        neededBits.erase(b);
                    break;
                }
                case OperationType::kConditionalRandomGen: {
                    const auto bs = op->AffectedBits();
                    neededBits.insert(bs.begin(), bs.end());
                    break;
                }
                case OperationType::kComposite: {
                    const auto qs = op->AffectedQubits();
                    activeQubits.insert(qs.begin(), qs.end());
                    const auto bs = GetReferencedBits(op);
                    neededBits.insert(bs.begin(), bs.end());
                    break;
                }
                case OperationType::kDelay:
                case OperationType::kNoOp:
                default:
                    break;
                }
            }
        }

        std::reverse(retained.begin(), retained.end());
        return std::make_shared<Circuit<Time>>(retained, globalPhase_);
    }

    /**
     * @brief Get a shared pointer to a circuit remapped.
     *
     * Returns a shared pointer to a copy of the circuit with qubits and classical
     * bits changed according to the provided maps.
     *
     * @param qubitsMap The map of qubits to remap.
     * @param bitsMap The map of classical bits to remap.
     * @return A shared pointer to the remapped circuit.
     */
    OperationPtr Remap(const BitMapping &qubitsMap, const BitMapping &bitsMap = {}) const override
    {
        OperationsVector newops;

        for (const auto &op : operations)
            newops.emplace_back(op->Remap(qubitsMap, bitsMap));

        return std::make_shared<Circuit<Time>>(newops, globalPhase_);
    }

    /**
     * @brief Get a shared pointer to a circuit remapped to a continuous interval
     * starting from zero.
     *
     * Returns a shared pointer to a copy of the circuit with qubits and classical
     * bits changed according to the provided maps.
     *
     * @param bitsMap The map of classical bits, to allow remapping the results
     * back to the original circuit results.
     * @return A shared pointer to the remapped circuit.
     */
    std::shared_ptr<Circuit<Time>> RemapToContinuous(BitMapping &newQubitsMap, BitMapping &reverseBitsMap, size_t &nrQubits, size_t &nrCbits) const
    {
        OperationsVector newops;

        BitMapping newBitsMap;

        nrQubits = 0;
        nrCbits = 0;

        // Number qubits in ascending order, not in order of first use: chain
        // simulators (MPS/MPO) take the numbering as their site order, and a
        // reordered gate sequence would otherwise scramble it.
        std::vector<Types::qubit_t> usedQubits;
        for (const auto &op : operations)
            for (const auto qubit : op->AffectedQubits())
                usedQubits.push_back(qubit);
        std::sort(usedQubits.begin(), usedQubits.end());
        usedQubits.erase(std::unique(usedQubits.begin(), usedQubits.end()), usedQubits.end());
        for (const auto qubit : usedQubits)
            if (newQubitsMap.find(qubit) == newQubitsMap.end())
            {
                newQubitsMap[qubit] = nrQubits;
                ++nrQubits;
            }

        for (const auto &op : operations)
        {
            const auto affectedBits = GetReferencedBits(op);

            for (const auto bit : affectedBits)
            {
                const auto it = newBitsMap.find(bit);
                if (it == newBitsMap.end())
                {
                    newBitsMap[bit] = nrCbits;
                    reverseBitsMap[nrCbits] = bit;
                    ++nrCbits;
                }
            }

            newops.emplace_back(op->Remap(newQubitsMap, newBitsMap));
        }

        return std::make_shared<Circuit<Time>>(newops, globalPhase_);
    }

    /**
     * @brief Map back the results for a remapped circuit.
     *
     * Maps back the results for a remapped circuit, using the provided map.
     * The results are the results of the execution of the circuit without
     * remapping.
     * @param results The results to map back.
     * @param bitsMap The map of classical bits to remap.
     * @param ignoreNotMapped If true, the results that are not in the map will be
     * ignored.
     * @param sz The size of the results vector.
     * @return The mapped back results.
     * @sa Circuit::Remap
     */
    static ExecuteResults RemapResultsBack(const ExecuteResults &results, const BitMapping &bitsMap = {}, bool ignoreNotMapped = false, size_t sz = 0)
    {
        ExecuteResults newResults;

        if (!ignoreNotMapped && sz == 0)
        {
            for (const auto &[from, to] : bitsMap)
                if (to > sz)
                    sz = to;

            ++sz;
        }

        for (const auto &res : results)
        {
            Circuits::OperationState mappedState(res.first);

            mappedState.Remap(bitsMap, ignoreNotMapped, ignoreNotMapped ? bitsMap.size() : sz);
            newResults[mappedState.GetAllBits()] += res.second;
        }

        return newResults;
    }

    /**
     * @brief Accumulate the results of a circuit execution to already existing
     * results.
     *
     * Accumulates the results of a circuit execution to already existing results.
     * @param results The existing results to accumulate to.
     * @param newResults The new results to add to the existing results.
     */
    static void AccumulateResults(ExecuteResults &results, const ExecuteResults &newResults)
    {
        for (const auto &res : newResults)
            results[res.first] += res.second;
    }

    /**
     * @brief Accumulate the results of a circuit execution to already existing
     * results with remapping.
     *
     * Accumulates the results of a circuit execution to already existing results
     * with remapping back.
     *
     * @param results The existing results to accumulate to.
     * @param newResults The new results to add to the existing results.
     * @param bitsMap The map of classical bits to remap.
     * @param ignoreNotMapped If true, the results that are not in the map will be
     * ignored.
     * @param sz The size of the results vector.
     */
    static void AccumulateResultsWithRemapBack(ExecuteResults &results, const ExecuteResults &newResults, const BitMapping &bitsMap = {},
                                               bool ignoreNotMapped = true, size_t sz = 0)
    {
        if (!ignoreNotMapped && sz == 0)
        {
            for (const auto &[from, to] : bitsMap)
                if (to > sz)
                    sz = to;

            ++sz;
        }

        for (const auto &res : newResults)
        {
            Circuits::OperationState mappedState(res.first);

            mappedState.Remap(bitsMap, ignoreNotMapped, ignoreNotMapped ? bitsMap.size() : sz);
            results[mappedState.GetAllBits()] += res.second;
            /*
            const auto it = bitsMap.find(res.first);
            if (it != bitsMap.end())
                    results[it->second] += res.second;
            */
        }
    }

    // TODO: This converts all swap, cswap and ccnot gates
    // it's not really needed to convert them all,
    // only those that are not applied locally, that is, on a single host
    // the local ones can remain as they are
    // so use network topology to decide which ones to convert
    // that's for later, when we have the network part implemented
    // and also the code that splits the circuit

    /**
     * @brief Converts the circuit for distributed computing.
     *
     * Converts the circuit for distributed computing using quantum entanglement
     * between hosts. Converts the swap gates and three qubit gates to prepare the
     * circuit for distributed computing.
     */
    void ConvertForDistribution()
    {
        // this will make the circuit better for distributed computing
        // TODO: if composite operations will be implemented, those need to be
        // optimized as well

        ReplaceThreeQubitAndSwapGates();
    }

    /**
     * @brief Converts the circuit for distributed computing.
     *
     * Converts the circuit for distributed computing using circuit cutting.
     * Converts the three qubit gates to prepare the circuit for distributed
     * computing.
     */
    void ConvertForCutting()
    {
        ReplaceThreeQubitAndSwapGates(true);
    }

    /*
     * @brief Splits the measurements to measurements on individual qubits and
     * tries to order them as needed by the following clasically conditional
     * gates.
     *
     * Splits the measurements to measurements on individual qubits and tries to
     * order them as needed by the following clasically conditional gates. This is
     * needed for netqasm, which requires the measurements to be in the right
     * order, if the following clasically conditional gates need sending to
     * another host. This wouldn't be needed if they are local, but we don't know
     * that at this point.
     *
     * So in short, all measurements on more than one qubit are converted to one
     * qubit measurements, and then all measurements that are grouped together
     * (not separated by some other operation) are ordered in the same order as
     * the conditions on the following clasically conditional gates.
     */
    void EnsureProperOrderForMeasurements()
    {
        // TODO: Maybe this should be moved at the netqasm level circuit conversion,
        // since it's not needed for all kinds of distributed computing currently
        // there is a virtual function in controller that does nothing in the base
        // class, but for netqasm it calls this method
        OperationsVector newops;

        for (size_t i = 0; i < operations.size(); ++i)
        {
            const auto op = operations[i];
            if (op->GetType() != OperationType::kMeasurement)
            {
                newops.emplace_back(op);
                continue;
            }

            // Keep every write to a bit in its original order. A later write to
            // the same bit does not undo the collapse of the earlier qubit.
            std::unordered_map<size_t, OperationsVector> byBit;
            std::vector<size_t> bitOrder;
            size_t next = i;
            for (; next < operations.size() && operations[next]->GetType() == OperationType::kMeasurement; ++next)
            {
                const auto measurement = std::static_pointer_cast<MeasurementOperation<Time>>(operations[next]);
                const auto &qubits = measurement->GetQubits();
                const auto &bits = measurement->GetBitsIndices();
                const auto &rates = measurement->GetReadout();
                for (size_t j = 0; j < bits.size(); ++j)
                {
                    const auto bit = bits[j];
                    auto [group, first] = byBit.try_emplace(bit);
                    if (first)
                        bitOrder.push_back(bit);
                    auto single = std::make_shared<MeasurementOperation<Time>>(std::vector{std::make_pair(qubits[j], bit)}, measurement->GetDelay());
                    if (j < rates.size())
                        single->SetReadout({rates[j]});
                    group->second.push_back(std::move(single));
                }
            }
            i = next - 1;

            const auto emit = [&](size_t bit) {
                const auto group = byBit.find(bit);
                if (group != byBit.end())
                {
                    newops.insert(newops.end(), group->second.begin(), group->second.end());
                    byBit.erase(group);
                }
            };
            for (; next < operations.size() && !byBit.empty(); ++next)
                if (operations[next]->IsConditional())
                    for (auto bit : operations[next]->AffectedBits())
                        emit(bit);
            for (auto bit : bitOrder)
                emit(bit);
        }

        operations.swap(newops);
    }

    /**
     * @brief Returns the max qubit id for all operations
     *
     * Returns the max qubit id for all operations.
     *
     * @return The max qubit id for all operations
     */
    size_t GetMaxQubitIndex() const
    {
        size_t mx = 0;
        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            for (auto q : qbits)
                if (q > mx)
                    mx = q;
        }

        return mx;
    }

    /**
     * @brief Returns the min qubit id for all operations
     *
     * Returns the min qubit id for all operations.
     *
     * @return The min qubit id for all operations
     */
    size_t GetMinQubitIndex() const
    {
        size_t mn = std::numeric_limits<size_t>::max();
        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            for (auto q : qbits)
                if (q < mn)
                    mn = q;
        }

        return mn;
    }

    /**
     * @brief Returns the max classical bit id for all operations
     *
     * Returns the max classical bit id for all operations.
     *
     * @return The max classical bit id for all operations
     */
    size_t GetMaxCbitIndex() const
    {
        size_t mx = 0;
        for (const auto &op : operations)
        {
            const auto cbits = GetReferencedBits(op);
            for (auto q : cbits)
                if (q > mx)
                    mx = q;
        }

        return mx;
    }

    /**
     * @brief Returns the min classical bit id for all operations
     *
     * Returns the min classical bit id for all operations.
     *
     * @return The min classical bit id for all operations
     */
    size_t GetMinCbitIndex() const
    {
        size_t mn = std::numeric_limits<size_t>::max();
        for (const auto &op : operations)
        {
            const auto cbits = GetReferencedBits(op);
            for (auto q : cbits)
                if (q < mn)
                    mn = q;
        }

        return mn;
    }

    /**
     * @brief Returns the qubits affected by the operations
     *
     * Returns the qubits affected by the operations.
     * They might not cover all qubits, there might be gaps.
     * In such cases a remapping might be needed, for example in a scheduler.
     *
     * @return The qubits affected by the operations
     */
    std::set<size_t> GetQubits() const
    {
        std::set<size_t> qubits;
        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            qubits.insert(qbits.begin(), qbits.end());
        }

        return qubits;
    }

    /**
     * @brief Returns the classical bits affected by the operations
     *
     * Returns the classical bits affected by the operations.
     *
     * @return The bits affected by the operations
     */
    std::set<size_t> GetBits() const
    {
        std::set<size_t> cbits;
        for (const auto &op : operations)
        {
            const auto bits = GetReferencedBits(op);
            cbits.insert(bits.begin(), bits.end());
        }

        return cbits;
    }

    /**
     * @brief Returns the affected qubits.
     *
     * Returns the affected qubits by the operation.
     * @return A vector with the affected qubits.
     */
    Types::qubits_vector AffectedQubits() const override
    {
        auto qubits = GetQubits();

        Types::qubits_vector qubitsVec;
        qubitsVec.reserve(qubits.size());

        for (auto q : qubits)
            qubitsVec.emplace_back(q);

        return qubitsVec;
    }

    /**
     * @brief Returns the affected bits.
     *
     * Returns the affected classical bits.
     * @return The affected bits.
     */
    std::vector<size_t> AffectedBits() const override
    {
        auto bits = GetBits();

        std::vector<size_t> bitsVec;
        bitsVec.reserve(bits.size());

        for (auto b : bits)
            bitsVec.emplace_back(b);

        return bitsVec;
    }

    /**
     * @brief Find if the circuit needs entanglement for distribution.
     *
     * Returns true if the circuit needs entanglement for distribution, false
     * otherwise.
     *
     * @return True if the circuit needs entanglement for distribution, false
     * otherwise.
     */
    bool NeedsEntanglementForDistribution() const override
    {
        for (const auto &op : operations)
            if (op->NeedsEntanglementForDistribution())
                return true;

        return false;
    }

    /**
     * @brief Find if the circuit can affect the quantum state.
     *
     * Returns true if the circuit can affect the quantum state, false otherwise.
     *
     * @return True if the circuit can affect the quantum state, false otherwise.
     */
    bool CanAffectQuantumState() const override
    {
        for (const auto &op : operations)
            if (op->CanAffectQuantumState())
                return true;

        return false;
    }

    /**
     * @brief Returns the last operations on circuit's qubits.
     *
     * Returns the last operations on circuit's qubits.
     *
     * @return The last operations on circuit's qubits
     */
    std::unordered_map<size_t, OperationPtr> GetLastOperationsOnQubits() const
    {
        std::unordered_map<size_t, OperationPtr> lastOps;

        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            for (auto q : qbits)
                lastOps[q] = op;
        }

        return lastOps;
    }

    /**
     * @brief Returns the first operations on circuit's qubits.
     *
     * Returns the first operations on circuit's qubits.
     *
     * @return The first operations on circuit's qubits
     */
    std::unordered_map<size_t, OperationPtr> GetFirstOperationsOnQubits() const
    {
        std::unordered_map<size_t, OperationPtr> firstOps;

        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            for (auto q : qbits)
            {
                if (firstOps.find(q) == firstOps.end())
                    firstOps[q] = op;
            }
        }

        return firstOps;
    }

    /**
     * @brief Add resets at the end of the circuit
     *
     * Adds resets at the end of the circuit, on the qubits that don't have a
     * reset operation already.
     *
     * @param delay The delay for the reset operation
     */
    void AddResetsIfNeeded(Time delay = 0)
    {
        const auto GetLastOps = GetLastOperationsOnQubits();

        for (const auto &[q, op] : GetLastOps)
            if (op->GetType() != OperationType::kReset) // don't add it if there is already a reset
                                                        // operation on the qubit
                operations.emplace_back(std::make_shared<Reset<Time>>(Types::qubits_vector{q}, delay));
    }

    /**
     * @brief Add resets at the beginning of the circuit
     *
     * Adds resets at the beginning of the circuit, on the qubits that don't have
     * a reset operation already.
     *
     * @param delay The delay for the reset operation
     */
    void AddResetsAtBeginningIfNeeded(Time delay = 0)
    {
        const auto GetFirstOps = GetFirstOperationsOnQubits();

        for (const auto &[q, op] : GetFirstOps)
            if (op->GetType() != OperationType::kReset) // don't add it if there is already a reset
                                                        // operation on the qubit
                operations.insert(operations.begin(), std::make_shared<Reset<Time>>(Types::qubits_vector{q}, delay));
    }

    /**
     * @brief Circuit optimization
     *
     * Optimizes the circuit.
     * See qisikit aer for 'transpilling' when the circuit is flushed for some
     * ideas.
     */
    void Optimize(bool optimizeRotationGates = true)
    {
        // Some ideas, from simple to more complex:
        //
        // IMPORTANT: Focus on the gates that are added for distributed computing,
        // either for the one with entanglement or the one with cutting the reason
        // is that maybe the provided circuit is not that bad, but due of the
        // supplementary gates added, duplicates (for example) will occur the most
        // important one qubit ones added are hadamard then X, S, Sdag and Z
        //
        // 1. First, one qubit gates can be combined into a single gate or even no
        // gate a) Straightforward for those that are their own inverse (that is,
        // hermitian/involutory): Hadamard and Pauli gates for example, if one finds
        // two of them in sequence, they can be removed other ones are the one that
        // are followed by their 'dag' (inverse, since the gates are unitary) in the
        // circuit, those can be removed, too

        // several resets can be also changed into a single one, also repeated
        // measurements of the same qubit, with result in the same cbit can be
        // replaced by a single measurement

        // b) other ones can be combined into a single gate, for example phase shift
        // gates or rotation gates two phase gates (not the general phase shift we
        // have, but the one with 1, i on the diagonal) can be combined into a Z
        // gate, for example, or two sqrtNot gates can be combined into a single X
        // gate combinations of phase gates and hadamard can be replaced by pauli
        // gates in some cases, and so on even the U gate could be used to join
        // together several one qubit gates

        // c) even more complex... three or more one qubit gates could be combined
        // into a single gate... an example is HXH = Z other examples SXS^t = Y,
        // SZS^t = Z

        // 2. Two qubit gates can be optimized, too
        // for example two CNOT gates in sequence can be removed if the control
        // qubit is the same, the same goes for two CZ or CY or SWAP gates (this
        // goes for the three qubit gates, CCX, CCY, CCZ, CSWAP, too)

        // 3. Some gates commute, the reorder can give some opportunities for more
        // optimization

        // 4. Groups of gates
        // the possibilities are endless, but might be easier to focus first on
        // Clifford gates for example a X sandwiched between CNOTs can be replaced
        // with two X on each qubit if the original X is on the control qubit or
        // with an X on the target qubit if the original X is on the target qubit a
        // similar thing happens if Z is sandwiched between CNOTs, but this time Z x
        // Z appears if the original Z is on the target qubit and if original Z is
        // on the control qubit, then the CNOTs dissapear and the Z remains on the
        // control qubit

        // three CNOT gates with the one in the middle turned upside down compare
        // with the other two can be replaced by a single swap gate

        // first stage, take out duplicates of H, X, Y, Z

        // All combinable rotations are periodic in 4*pi, including controlled
        // rotations. A large angle can absorb a second rotation in floating point.
        // Keep small sums and exact additions; otherwise combine equivalent,
        // bounded angles. Reducing each half-angle via libm also works when a
        // double-precision remainder against 4*pi would lose the phase.
        const auto sumAngles = [](double a, double b) {
            const double sum = a + b;
            if (std::abs(sum) <= 4 * M_PI)
                return sum;
            const bool largerA = std::abs(a) >= std::abs(b);
            if (largerA ? sum - a == b : sum - b == a)
                return sum;
            const auto reduced = [](double angle) { return std::abs(angle) <= 2 * M_PI ? angle : 2 * std::atan2(std::sin(angle / 2), std::cos(angle / 2)); };
            return reduced(a) + reduced(b);
        };

        bool changed;

        do
        {
            changed = false;

            std::vector<std::shared_ptr<IOperation<Time>>> newops;
            newops.reserve(operations.size());

            // An angle sum can lie outside the Clifford tolerance even when both
            // inputs are inside it. Keep the original gates in that case so the
            // circuit stays executable on a stabilizer and retains its angles on
            // a statevector. Named Clifford replacements (X, Z, S) already satisfy this.
            const auto appendMerged = [&](const OperationPtr &first, const OperationPtr &second, OperationPtr merged) {
                if (first->IsClifford() && second->IsClifford() && !merged->IsClifford())
                    return false;
                newops.push_back(std::move(merged));
                return true;
            };

            for (int i = 0; i < static_cast<int>(operations.size()); ++i)
            {
                const std::shared_ptr<IOperation<Time>> &op = operations[i];

                const auto type = op->GetType();
                if (type == OperationType::kNoOp)
                    continue;
                else if (type == OperationType::kGate)
                {
                    std::shared_ptr<IQuantumGate<Time>> gate = std::static_pointer_cast<IQuantumGate<Time>>(op);
                    const auto qubits = gate->AffectedQubits();

                    if (qubits.size() == 1)
                    {
                        // TODO: HXH = Z, SXS^t = Y, SZS^t = Z ????

                        auto gateType = gate->GetGateType();
                        bool replace = false;

                        // if it's one of the interesting gates, look ahead to see if it's
                        // followed by the same gate on the same qubit if yes, replace the
                        // next one with a nop and skip the current one (or replace the pair
                        // with a single gate, depending on the type) set changed to true if
                        // something was changed
                        switch (gateType)
                        {
                        case QuantumGateType::kRxGateType:
                            [[fallthrough]];
                        case QuantumGateType::kRyGateType:
                            [[fallthrough]];
                        case QuantumGateType::kRzGateType:
                            if (!optimizeRotationGates)
                            {
                                newops.push_back(op);
                                break;
                            }
                            [[fallthrough]];
                        case QuantumGateType::kPhaseGateType:
                            replace = true;
                            [[fallthrough]];
                        // those above will be replaced the pair with a single gate, all
                        // the following are the ones that get removed
                        case QuantumGateType::kHadamardGateType:
                            [[fallthrough]];
                        case QuantumGateType::kXGateType:
                            [[fallthrough]];
                        case QuantumGateType::kYGateType:
                            [[fallthrough]];
                        case QuantumGateType::kZGateType:
                            [[fallthrough]];
                        case QuantumGateType::kKGateType:
                            [[fallthrough]];
                        case QuantumGateType::kSGateType:
                            [[fallthrough]];
                        case QuantumGateType::kSdgGateType:
                            [[fallthrough]];
                        case QuantumGateType::kTGateType:
                            [[fallthrough]];
                        case QuantumGateType::kTdgGateType:
                            [[fallthrough]];
                        case QuantumGateType::kSxGateType:
                            [[fallthrough]];
                        case QuantumGateType::kSxDagGateType: {
                            bool found = false;

                            if (gateType == QuantumGateType::kSGateType)
                                gateType = QuantumGateType::kSdgGateType;
                            else if (gateType == QuantumGateType::kSdgGateType)
                                gateType = QuantumGateType::kSGateType;
                            else if (gateType == QuantumGateType::kTGateType)
                                gateType = QuantumGateType::kTdgGateType;
                            else if (gateType == QuantumGateType::kTdgGateType)
                                gateType = QuantumGateType::kTGateType;
                            else if (gateType == QuantumGateType::kSxGateType)
                                gateType = QuantumGateType::kSxDagGateType;
                            else if (gateType == QuantumGateType::kSxDagGateType)
                                gateType = QuantumGateType::kSxGateType;

                            for (size_t j = i + 1; j < operations.size(); ++j)
                            {
                                auto &nextOp = operations[j];
                                if (!nextOp->CanAffectQuantumState())
                                    continue;

                                const auto nextQubits = nextOp->AffectedQubits();
                                bool hasQubit = false;

                                for (auto q : nextQubits)
                                    if (q == qubits[0])
                                    {
                                        hasQubit = true;
                                        break;
                                    }

                                if (!hasQubit)
                                    continue; // an op that does not touch the current qubit
                                              // can be skipped
                                else if (nextQubits.size() != 1)
                                    break; // if it touches the current qubit and it's
                                           // something else than a single qubit gate, stop

                                const auto nextType = nextOp->GetType();
                                if (nextType != OperationType::kGate)
                                    break; // could be a classically conditioned gate, stop

                                const auto &nextGate = std::static_pointer_cast<SingleQubitGate<Time>>(nextOp);
                                if (nextGate->GetGateType() == gateType)
                                {
                                    if (replace)
                                    {
                                        const auto params1 = gate->GetParams();
                                        const auto params2 = nextGate->GetParams();

                                        const double param = sumAngles(params1[0], params2[0]);
                                        const auto delay = gate->GetDelay() + nextGate->GetDelay();

                                        OperationPtr merged;
                                        if (gateType == QuantumGateType::kPhaseGateType)
                                            merged = std::make_shared<PhaseGate<Time>>(qubits[0], param, delay);
                                        else if (gateType == QuantumGateType::kRxGateType)
                                            merged = std::make_shared<RxGate<Time>>(qubits[0], param, delay);
                                        else if (gateType == QuantumGateType::kRyGateType)
                                            merged = std::make_shared<RyGate<Time>>(qubits[0], param, delay);
                                        else
                                            merged = std::make_shared<RzGate<Time>>(qubits[0], param, delay);
                                        if (!appendMerged(op, nextOp, std::move(merged)))
                                            break;
                                    }
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if ((gateType == QuantumGateType::kSGateType && nextGate->GetGateType() == QuantumGateType::kSdgGateType) ||
                                         (gateType == QuantumGateType::kSdgGateType && nextGate->GetGateType() == QuantumGateType::kSGateType))
                                {
                                    // if expecting an S gate (or a Sdg gate) and found the
                                    // original one instead, replace the pair with a Z gate (S *
                                    // S = Z, Sdag * Sdag = Z)
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    newops.push_back(std::make_shared<ZGate<Time>>(qubits[0], delay));
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if ((gateType == QuantumGateType::kSxGateType && nextGate->GetGateType() == QuantumGateType::kSxDagGateType) ||
                                         (gateType == QuantumGateType::kSxDagGateType && nextGate->GetGateType() == QuantumGateType::kSxGateType))
                                {
                                    // if expecting an S gate (or a Sdg gate) and found the
                                    // original one instead, replace the pair with a X gate (Sx
                                    // * Sx = X, SXdag * SXdag = X)
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    newops.push_back(std::make_shared<XGate<Time>>(qubits[0], delay));
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if (gateType == QuantumGateType::kTGateType && nextGate->GetGateType() == QuantumGateType::kTdgGateType)
                                {
                                    // if expecting a T gate and found the Tdgate instead,
                                    // replace the pair with a Sdag gate (Tdg * Tdg = Sdag)
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    newops.push_back(std::make_shared<SdgGate<Time>>(qubits[0], delay));
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if (gateType == QuantumGateType::kTdgGateType && nextGate->GetGateType() == QuantumGateType::kTGateType)
                                {
                                    // if expecting a Tdg gate and found the T gate instead,
                                    // replace the pair with a S gate (T * T = S)
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    newops.push_back(std::make_shared<SGate<Time>>(qubits[0], delay));
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if (gateType == QuantumGateType::kPhaseGateType &&
                                         (nextGate->GetGateType() == QuantumGateType::kSGateType || nextGate->GetGateType() == QuantumGateType::kSdgGateType ||
                                          nextGate->GetGateType() == QuantumGateType::kTGateType || nextGate->GetGateType() == QuantumGateType::kTdgGateType))
                                {
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    double param2;
                                    if (nextGate->GetGateType() == QuantumGateType::kSGateType)
                                        param2 = 0.5 * M_PI;
                                    else if (nextGate->GetGateType() == QuantumGateType::kSdgGateType)
                                        param2 = -0.5 * M_PI;
                                    else if (nextGate->GetGateType() == QuantumGateType::kTGateType)
                                        param2 = 0.25 * M_PI;
                                    else
                                        param2 = -0.25 * M_PI;

                                    const auto param = sumAngles(gate->GetParams()[0], param2);
                                    if (!appendMerged(op, nextOp, std::make_shared<PhaseGate<Time>>(qubits[0], param, delay)))
                                        break;
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else if (nextGate->GetGateType() == QuantumGateType::kPhaseGateType &&
                                         (gateType == QuantumGateType::kSGateType || gateType == QuantumGateType::kSdgGateType ||
                                          gateType == QuantumGateType::kTGateType || gateType == QuantumGateType::kTdgGateType))
                                {
                                    const auto delay = gate->GetDelay() + nextGate->GetDelay();
                                    double param1;
                                    if (gateType == QuantumGateType::kSGateType)
                                        param1 = -0.5 * M_PI;
                                    else if (gateType == QuantumGateType::kSdgGateType)
                                        param1 = 0.5 * M_PI;
                                    else if (gateType == QuantumGateType::kTGateType)
                                        param1 = -0.25 * M_PI;
                                    else
                                        param1 = 0.25 * M_PI;

                                    const auto param = sumAngles(nextGate->GetParams()[0], param1);
                                    if (!appendMerged(op, nextOp, std::make_shared<PhaseGate<Time>>(qubits[0], param, delay)))
                                        break;
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else
                                    break; // not the expected gate, acting on same qubit, bail
                                           // out
                            }

                            if (!found)
                                newops.push_back(op);
                        }
                        break;
                        default:
                            // if no, just add it
                            newops.push_back(op);
                            break;
                        }
                    }
                    else if (qubits.size() == 2)
                    {
                        auto gateType = gate->GetGateType();
                        bool replace = false;

                        // if it's one of the interesting gates, look ahead to see if it's
                        // followed by the same gate on the same qubit if yes, replace the
                        // next one with a nop and skip the current one (or replace the pair
                        // with a single gate, depending on the type) set changed to true if
                        // something was changed
                        switch (gateType)
                        {
                        case QuantumGateType::kCRxGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCRyGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCRzGateType:
                            if (!optimizeRotationGates)
                            {
                                newops.push_back(op);
                                break;
                            }
                            [[fallthrough]];
                        case QuantumGateType::kCPGateType:
                            replace = true;
                            [[fallthrough]];
                            // those above will be replaced the pair with a single gate, all
                            // the following are the ones that get removed
                        case QuantumGateType::kCXGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCYGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCZGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCHGateType:
                            [[fallthrough]];
                        case QuantumGateType::kSwapGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCSxGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCSxDagGateType: {
                            bool found = false;

                            if (gateType == QuantumGateType::kCSxGateType)
                                gateType = QuantumGateType::kCSxDagGateType;
                            else if (gateType == QuantumGateType::kCSxDagGateType)
                                gateType = QuantumGateType::kCSxGateType;

                            // looking forward for the next operation that acts on the same
                            // qubits
                            for (size_t j = i + 1; j < operations.size(); ++j)
                            {
                                auto &nextOp = operations[j];
                                if (!nextOp->CanAffectQuantumState())
                                    continue;

                                const auto nextQubits = nextOp->AffectedQubits();

                                bool hasQubit = false;

                                for (auto q : nextQubits)
                                    if (q == qubits[0] || q == qubits[1])
                                    {
                                        hasQubit = true;
                                        break;
                                    }

                                if (!hasQubit)
                                    continue; // an op that does not touch the current qubit
                                              // can be skipped
                                else if (nextQubits.size() != 2)
                                    break; // if it touches a current qubit and it's something
                                           // else than a two qubits gate, stop
                                // if it's not the same qubits, bail out
                                else if (gateType == QuantumGateType::kSwapGateType && !((qubits[0] == nextQubits[0] && qubits[1] == nextQubits[1]) ||
                                                                                         (qubits[0] == nextQubits[1] && qubits[1] == nextQubits[0])))
                                    break;
                                else if (!(qubits[0] == nextQubits[0] && qubits[1] == nextQubits[1]))
                                    break;

                                const auto nextType = nextOp->GetType();
                                if (nextType != OperationType::kGate)
                                    break; // could be a classically conditioned gate, stop

                                const auto &nextGate = std::static_pointer_cast<TwoQubitsGate<Time>>(nextOp);
                                if (nextGate->GetGateType() == gateType)
                                {
                                    if (replace)
                                    {
                                        const auto params1 = gate->GetParams();
                                        const auto params2 = nextGate->GetParams();
                                        const double param = sumAngles(params1[0], params2[0]);
                                        const auto delay = gate->GetDelay() + nextGate->GetDelay();

                                        OperationPtr merged;
                                        if (gateType == QuantumGateType::kCPGateType)
                                            merged = std::make_shared<CPGate<Time>>(qubits[0], qubits[1], param, delay);
                                        else if (gateType == QuantumGateType::kCRxGateType)
                                            merged = std::make_shared<CRxGate<Time>>(qubits[0], qubits[1], param, delay);
                                        else if (gateType == QuantumGateType::kCRyGateType)
                                            merged = std::make_shared<CRyGate<Time>>(qubits[0], qubits[1], param, delay);
                                        else
                                            merged = std::make_shared<CRzGate<Time>>(qubits[0], qubits[1], param, delay);
                                        if (!appendMerged(op, nextOp, std::move(merged)))
                                            break;
                                    }
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true; // continue merging gates, we found one
                                                    // that was merged/removed
                                    found = true;   // don't put op in the new operations, we
                                                    // handled it
                                    break;
                                }
                                else
                                    break; // not the expected gate, acting on same qubits,
                                           // bail out
                            }              // end for of looking forward

                            if (!found)
                                newops.push_back(op);
                        }
                        break;
                        default:
                            // if no, just add it
                            newops.push_back(op);
                            break;
                        }
                    }
                    else if (qubits.size() == 3)
                    {
                        auto gateType = gate->GetGateType();

                        // if it's one of the interesting gates, look ahead to see if it's
                        // followed by the same gate on the same qubit if yes, replace the
                        // next one with a nop and skip the current one (or replace the pair
                        // with a single gate, depending on the type) set changed to true if
                        // something was changed
                        switch (gateType)
                        {
                        case QuantumGateType::kCSwapGateType:
                            [[fallthrough]];
                        case QuantumGateType::kCCXGateType: {
                            bool found = false;

                            for (size_t j = i + 1; j < operations.size(); ++j)
                            {
                                auto &nextOp = operations[j];
                                if (!nextOp->CanAffectQuantumState())
                                    continue;

                                const auto nextQubits = nextOp->AffectedQubits();

                                bool hasQubit = false;

                                for (auto q : nextQubits)
                                    if (q == qubits[0] || q == qubits[1] || q == qubits[2])
                                    {
                                        hasQubit = true;
                                        break;
                                    }

                                if (!hasQubit)
                                    continue; // an op that does not touch the current qubit
                                              // can be skipped
                                else if (nextQubits.size() != 3)
                                    break; // if it touches a current qubit and it's something
                                           // else than a three qubits gate, stop
                                // if it's not the same qubits, bail out
                                else if (gateType == QuantumGateType::kCSwapGateType &&
                                         (qubits[0] != nextQubits[0] || !((qubits[1] == nextQubits[1] && qubits[2] == nextQubits[2]) ||
                                                                          (qubits[1] == nextQubits[2] && qubits[2] == nextQubits[1]))))
                                    break;
                                else if (gateType == QuantumGateType::kCCXGateType &&
                                         (qubits[2] != nextQubits[2] || !(qubits[1] == nextQubits[1] && qubits[2] == nextQubits[2]) ||
                                          !(qubits[1] == nextQubits[2] && qubits[2] == nextQubits[1])))
                                    break;

                                const auto nextType = nextOp->GetType();
                                if (nextType != OperationType::kGate)
                                    break; // could be a classically conditioned gate, stop

                                const auto &nextGate = std::static_pointer_cast<ThreeQubitsGate<Time>>(nextOp);
                                if (nextGate->GetGateType() == gateType)
                                {
                                    nextOp = std::make_shared<NoOperation<Time>>();
                                    changed = true;
                                    found = true;
                                    break;
                                }
                                else
                                    break; // not the expected gate, acting on same qubits,
                                           // bail out
                            }

                            if (!found)
                                newops.push_back(op);
                        }
                        break;
                        default:
                            // if no, just add it
                            newops.push_back(op);
                            break;
                        }
                    }
                    else
                        newops.push_back(op);
                }
                else
                    newops.push_back(op);
            } // end for on circuit operations

            operations.swap(newops);
        } while (changed);
    }

    // Keep the ordinary gate simplifications inside each consecutive gate
    // sequence. A measurement, channel, classical operation or nested circuit
    // can change the state on which subsequent gates act.
    void OptimizeForSampling(bool writtenMeasurementOrder, bool optimizeRotationGates = true)
    {
        if (!writtenMeasurementOrder)
        {
            Optimize(optimizeRotationGates);
            return;
        }
        OperationsVector result;
        result.reserve(operations.size());
        Circuit gateRun;
        const auto flush = [&] {
            if (gateRun.operations.size() > 1)
                gateRun.Optimize(optimizeRotationGates);
            result.insert(result.end(), gateRun.operations.begin(), gateRun.operations.end());
            gateRun.operations.clear();
        };
        for (const auto &op : operations)
        {
            if (op->GetType() == OperationType::kGate)
                gateRun.operations.push_back(op);
            else
            {
                flush();
                result.push_back(op);
            }
        }
        flush();
        operations.swap(result);
    }

    /**
     * @brief Move the measurements and resets closer to the beginning of the
     * circuit
     *
     * Moves the measurements and resets closer to the beginning of the circuit.
     */
    void MoveMeasurementsAndResets()
    {
        // The dependency planner does not inspect nested controls or measurements.
        // In particular, a classical-only composite has no qubit queue to drain.
        if (HasCompositeOperations())
            return;
        OperationsVector newops;
        newops.reserve(operations.size());

        size_t qubitsNo = std::max(GetMaxQubitIndex(), GetMaxCbitIndex()) + 1;

        std::unordered_map<Types::qubit_t, std::vector<OperationPtr>> qubitOps;

        std::vector<OperationPtr> lastOps(qubitsNo);

        std::unordered_map<OperationPtr, std::unordered_set<OperationPtr>> dependenciesMap;

        for (const auto &op : operations)
        {
            // This planner keys queues by operation identity. A reused operation
            // object represents distinct occurrences and must keep its input order.
            auto [entry, inserted] = dependenciesMap.try_emplace(op);
            if (!inserted)
                return;
            auto &dependencies = entry->second;

            const auto cbits = GetReferencedBits(op);
            for (auto c : cbits)
            {
                const auto lastOp = lastOps[c];
                if (lastOp)
                    dependencies.insert(lastOp);
            }

            const auto qubits = op->AffectedQubits();
            for (auto q : qubits)
            {
                const auto lastOp = lastOps[q];
                if (lastOp == op)
                    continue; // multiple classical writes can measure the same wire
                qubitOps[q].push_back(op);
                if (lastOp)
                    dependencies.insert(lastOp);

                lastOps[q] = op;
            }

            for (auto c : cbits)
                lastOps[c] = op;
        }
        lastOps.clear();

        std::vector<Types::qubit_t> indices(qubitsNo, 0);

        while (!dependenciesMap.empty())
        {
            OperationPtr nextOp;

            // try to locate a 'next' gate for a qubit that is either a measurement or
            // a reset
            for (size_t q = 0; q < qubitsNo; ++q)
            {
                if (qubitOps.find(q) == qubitOps.end()) // no operation left on this qubit
                    continue;

                // grab the current operation for this qubit
                const auto &ops = qubitOps[q];
                const auto &op = ops[indices[q]];

                // consider only measurements and resets
                if (op->GetType() == OperationType::kMeasurement || op->GetType() == OperationType::kReset)
                {
                    bool hasDependencies = false;

                    for (const auto &opd : dependenciesMap[op])
                        if (dependenciesMap.find(opd) != dependenciesMap.end())
                        {
                            hasDependencies = true;
                            break;
                        }

                    if (!hasDependencies)
                    {
                        nextOp = op;
                        break;
                    }
                }
            }

            // if there is no measurement or reset, add the next gate
            for (Types::qubit_t q = 0; !nextOp && q < qubitsNo; ++q)
            {
                if (qubitOps.find(q) == qubitOps.end()) // no operation left on this qubit
                    continue;

                // grab the current operation for this qubit
                const auto &ops = qubitOps[q];
                const auto &op = ops[indices[q]];

                bool hasDependencies = false;

                for (const auto &opd : dependenciesMap[op])
                    if (dependenciesMap.find(opd) != dependenciesMap.end())
                    {
                        hasDependencies = true;
                        break;
                    }

                if (!hasDependencies)
                {
                    nextOp = op;
                    break;
                }
            }

            if (!nextOp)
                return; // No schedulable wire; the original operation order is valid.
            dependenciesMap.erase(nextOp);
            for (auto q : nextOp->AffectedQubits())
            {
                const auto queue = qubitOps.find(q);
                // Advance each wire once even if the operation lists it repeatedly.
                if (queue == qubitOps.end() || queue->second[indices[q]] != nextOp)
                    continue;
                if (++indices[q] == queue->second.size())
                    qubitOps.erase(queue);
            }
            newops.emplace_back(std::move(nextOp));
        }

        assert(newops.size() == operations.size());

        operations.swap(newops);
    }

    /**
     * @brief Get circuit depth
     *
     * Returns the depth of the circuit as a pair of the depth and an estimate of
     * time cost for each qubit. Should be considered only as an estimate.
     *
     * @return The depth of the circuit as a pair of the depth and an estimate of
     * time cost for each qubit.
     */
    std::pair<std::vector<size_t>, std::vector<Time>> GetDepth() const
    {
        size_t maxDepth;
        Time maxTime;

        size_t qubitsNo = GetMaxQubitIndex() + 1;
        std::vector<Time> qubitTimes(qubitsNo, 0);
        std::vector<size_t> qubitDepths(qubitsNo, 0);

        std::unordered_map<size_t, size_t> fromQubits;

        for (const auto &op : operations)
        {
            const auto qbits = op->AffectedQubits();
            const auto delay = op->GetDelay();

            maxTime = 0;
            maxDepth = 0;
            for (auto q : qbits)
            {
                qubitTimes[q] += delay;
                ++qubitDepths[q];
                if (qubitTimes[q] > maxTime)
                    maxTime = qubitTimes[q];
                if (qubitDepths[q] > maxDepth)
                    maxDepth = qubitDepths[q];
            }

            const auto t = op->GetType();
            std::vector<size_t> condbits;

            // TODO: deal with 'random gen' operations, those do not affect qubits
            // directly, but they do affect the classical bits and can be used in
            // conditional operations

            if (t == OperationType::kConditionalGate || t == OperationType::kConditionalMeasurement)
            {
                condbits = op->AffectedBits();

                for (auto bit : condbits)
                {
                    if (fromQubits.find(bit) != fromQubits.end())
                        bit = fromQubits[bit];

                    bool found = false;
                    for (auto q : qbits)
                    {
                        if (q == bit)
                        {
                            found = true;
                            break;
                        }
                    }
                    if (found || bit >= qubitsNo)
                        continue;

                    qubitTimes[bit] += delay;
                    ++qubitDepths[bit];
                    if (qubitTimes[bit] > maxTime)
                        maxTime = qubitTimes[bit];
                    if (qubitDepths[bit] > maxDepth)
                        maxDepth = qubitDepths[bit];
                }

                if (t == OperationType::kConditionalMeasurement)
                {
                    const auto condMeas = std::static_pointer_cast<ConditionalMeasurement<Time>>(op);
                    const auto meas = condMeas->GetOperation();
                    const auto measQubits = meas->AffectedQubits();
                    const auto measBits = meas->AffectedBits();

                    for (size_t i = 0; i < measQubits.size(); ++i)
                    {
                        if (i < measBits.size())
                            fromQubits[measBits[i]] = measQubits[i];
                        else
                            fromQubits[measQubits[i]] = measQubits[i];
                    }
                }
            }
            else if (t == OperationType::kMeasurement)
            {
                condbits = op->AffectedBits();

                for (size_t i = 0; i < qbits.size(); ++i)
                {
                    if (i < condbits.size())
                        fromQubits[condbits[i]] = qbits[i];
                    else
                        fromQubits[qbits[i]] = qbits[i];
                }
            }

            for (auto q : qbits)
            {
                qubitTimes[q] = maxTime;
                qubitDepths[q] = maxDepth;
            }

            for (auto bit : condbits)
            {
                qubitTimes[bit] = maxTime;
                qubitDepths[bit] = maxDepth;
            }
        }

        return std::make_pair(qubitDepths, qubitTimes);
    }

    /**
     * @brief Get max circuit depth
     *
     * Returns the max depth of the circuit as a pair of the max depth and an
     * estimate of max time cost. Should be considered only as an estimate.
     *
     * @return The max depth of the circuit as a pair of the max depth and an
     * estimate of time cost.
     */
    std::pair<size_t, Time> GetMaxDepth() const
    {
        auto [qubitDepths, qubitTimes] = GetDepth();

        Time maxTime = 0;
        size_t maxDepth = 0;
        for (size_t qubit = 0; qubit < qubitDepths.size(); ++qubit)
        {
            if (qubitTimes[qubit] > maxTime)
                maxTime = qubitTimes[qubit];
            if (qubitDepths[qubit] > maxDepth)
                maxDepth = qubitDepths[qubit];
        }

        return std::make_pair(maxDepth, maxTime);
    }

    /**
     * @brief Get the number of operations in the circuit.
     *
     * Returns the number of operations in the circuit.
     * @return The number of operations in the circuit.
     */
    size_t GetNumberOfOperations() const
    {
        return operations.size();
    }

    /**
     * @brief Get an operation at a given position.
     *
     * Returns the operation at the given position.
     *
     * @param pos The position of the operation to get.
     * @return The operation at the given position.
     */
    OperationPtr GetOperation(size_t pos) const
    {
        if (pos >= operations.size())
            return nullptr;

        return operations[pos];
    }

    /**
     * @brief Get the circuit cut.
     *
     * Cuts out a circuit from the current circuit, starting from the startQubit
     * and ending at the endQubit. Throws an exception if there is an operation
     * that affects both qubits inside and outside of the specified interval. The
     * returned circuit contains only operations that act on the qubits in the
     * specified interval.
     *
     * @param startQubit The start qubit of the interval.
     * @param endQubit The end qubit of the interval.
     * @return The circuit cut.
     */
    std::shared_ptr<Circuit<Time>> GetCircuitCut(Types::qubit_t startQubit, Types::qubit_t endQubit) const
    {
        OperationsVector newops;
        newops.reserve(operations.size());
        size_t firstWire = std::numeric_limits<size_t>::max();
        double wirelessPhase = globalPhase_;

        for (const auto &op : operations)
        {
            const auto qubits = op->AffectedQubits();
            if (qubits.empty() && op->GetType() == OperationType::kComposite)
                wirelessPhase += std::static_pointer_cast<Circuit<Time>>(op)->TotalGlobalPhase();
            bool containsOutsideQubits = false;
            bool containsInsideQubits = false;
            for (const auto q : qubits)
            {
                firstWire = std::min(firstWire, static_cast<size_t>(q));
                if (q < startQubit || q > endQubit)
                {
                    containsOutsideQubits = true;
                    if (containsInsideQubits)
                        break;
                }
                else
                {
                    containsInsideQubits = true;
                    if (containsOutsideQubits)
                        break;
                }
            }

            if (containsInsideQubits)
            {
                if (containsOutsideQubits)
                    throw std::runtime_error("Cannot cut the circuit with the specified interval");
                newops.emplace_back(op->Clone());
            }
        }

        // Place a wireless phase on one cut so disjoint cuts compose to the
        // original state. An empty circuit assigns its phase to wire zero.
        if (firstWire == std::numeric_limits<size_t>::max())
            firstWire = 0;
        return std::make_shared<Circuit<Time>>(newops, startQubit <= firstWire && firstWire <= endQubit ? wirelessPhase : 0.);
    }

    bool HasCompositeOperations() const
    {
        return std::any_of(operations.begin(), operations.end(), [](const auto &op) {
            if (!op)
                throw std::invalid_argument("Circuit contains a null operation.");
            return op->GetType() == OperationType::kComposite;
        });
    }

    // A copy in which every nested circuit is replaced by its operations,
    // recursively (the operations themselves are shared). Nested circuits read
    // and write the enclosing classical state (ExecuteOperation), so this
    // changes no result; it lets terminal extraction and prefix sharing see
    // the measurements and gates a nested circuit holds.
    std::shared_ptr<Circuit<Time>> InlinedComposites() const
    {
        OperationsVector flat;
        flat.reserve(operations.size());
        AppendInlined(flat);
        return std::make_shared<Circuit<Time>>(flat, TotalGlobalPhase());
    }

    // A channel whose branch a pure-state backend can only draw from its
    // state, when the operation runs: any channel that is not a Pauli channel.
    // Sampled noise injection keeps these as channels for a backend that
    // samples them, and replaces a Pauli channel by the gates drawn from it.
    static bool IsStateSampledChannel(const OperationPtr &op)
    {
        return op->GetType() == OperationType::kQuantumChannel &&
               static_cast<const QuantumChannelOperation<Time> &>(*op).GetChannel().GetPauliProbabilities().empty();
    }

    // A channel that sampled noise injection may draw into a reset, on a
    // backend that samples no channels and so has every channel drawn into
    // gates and resets when a realization is built (noise::append_sampled_channel_).
    // A Pauli part and a one-qubit mixture of unitaries become gates, and the
    // realization stays deterministic. A relaxation becomes nothing, a phase
    // flip or a reset, and a reset reads the state when it runs. A part with no
    // such form is refused there, and counts as drawn.
    static bool IsDrawnIntoReset(const OperationPtr &op)
    {
        using Channel = Simulators::QuantumChannel;
        const Channel &channel = static_cast<const QuantumChannelOperation<Time> &>(*op).GetChannel();
        if (!channel.GetPauliProbabilities().empty())
            return false;
        for (const auto &factor : channel.GetFactors())
        {
            if (factor.kind == Channel::FactorKind::kPauli || (factor.kind == Channel::FactorKind::kUnitaryMixture && factor.qubits.size() == 1))
                continue;
            Channel::ThermalMixture mixture;
            if (factor.kind == Channel::FactorKind::kThermal && Channel::MixtureOf(factor.thermal, mixture) && mixture.reset <= 0.0)
                continue; // pure dephasing: nothing or a phase flip
            return true;
        }
        return false;
    }

    // How channel instructions count, on a backend that does not hold them
    // exactly, when asking whether every shot sees the same evolution.
    enum class ChannelDraws
    {
        kNone,      // not at all: the question is about the circuit without its noise
        kFromState, // as sampled noise injection leaves them on a backend that samples channels: only the ones it keeps (IsStateSampledChannel)
        kLowered,   // as it leaves them on a backend that samples none: all drawn into gates and resets, of which a reset counts (IsDrawnIntoReset)
        kAll        // as executed: a backend that samples channels draws a branch of each one, per shot
    };

    // A channel with one branch only, a unitary (QuantumChannel::IsDeterministic), is a gate: every execution applies
    // the same matrix. No branch of it is drawn, and a state that has passed through it serves any number of shots.
    static bool IsDeterministicChannel(const OperationPtr &op)
    {
        return op->GetType() == OperationType::kQuantumChannel && static_cast<const QuantumChannelOperation<Time> &>(*op).IsDeterministic();
    }

    static bool IsDrawnChannel(const OperationPtr &op, ChannelDraws draws)
    {
        return draws != ChannelDraws::kNone && op->GetType() == OperationType::kQuantumChannel && !IsDeterministicChannel(op) &&
               (draws == ChannelDraws::kAll || (draws == ChannelDraws::kFromState ? IsStateSampledChannel(op) : IsDrawnIntoReset(op)));
    }

    // Whether any operation, including those inside nested circuits, is a channel that a backend which samples
    // channels draws a branch of: any explicit channel but one that is a gate (IsDeterministicChannel).
    bool HasDrawnChannels() const
    {
        return std::any_of(operations.begin(), operations.end(), [](const auto &op) {
            return IsDrawnChannel(op, ChannelDraws::kAll) ||
                   (op->GetType() == OperationType::kComposite && std::static_pointer_cast<Circuit<Time>>(op)->HasDrawnChannels());
        });
    }

    // Whether any operation, including those inside nested circuits, is an
    // explicit quantum channel.
    bool HasQuantumChannels() const
    {
        return std::any_of(operations.begin(), operations.end(), [](const auto &op) {
            return op->GetType() == OperationType::kQuantumChannel ||
                   (op->GetType() == OperationType::kComposite && std::static_pointer_cast<Circuit<Time>>(op)->HasQuantumChannels());
        });
    }

    void AppendInlined(OperationsVector &flat) const
    {
        for (const auto &op : operations)
        {
            if (!op)
                throw std::invalid_argument("Circuit contains a null operation.");
            if (op->GetType() == OperationType::kComposite)
                std::static_pointer_cast<Circuit<Time>>(op)->AppendInlined(flat);
            else
                flat.push_back(op);
        }
    }

    // Whether evolving this circuit observes no random classical result. Unlike
    // HasOnlyDeterministicOperations, which classifies operations shared by a
    // prefix, this follows the evolution from a fresh |0...0> register when
    // freshRegister is set: a pure-state reset before any operation on its wire
    // then leaves |0> unchanged. Mixed-state resets are always deterministic
    // channels. touched carries the wires used so far across nested circuits.
    bool HasDeterministicEvolution(bool exactChannels, bool freshRegister, std::unordered_set<Types::qubit_t> &touched) const
    {
        return HasDeterministicEvolutionWith(ChannelDraws::kAll, exactChannels, freshRegister, touched);
    }

    // The same, saying how channels count. A separate name keeps the method
    // above unambiguous for callers that bind it.
    bool HasDeterministicEvolutionWith(ChannelDraws draws, bool exactChannels, bool freshRegister, std::unordered_set<Types::qubit_t> &touched) const
    {
        for (const auto &op : operations)
        {
            switch (op->GetType())
            {
            case OperationType::kQuantumChannel:
                if (!exactChannels && IsDrawnChannel(op, draws))
                    return false;
                break;
            case OperationType::kGate:
            case OperationType::kDelay:
                break;
            case OperationType::kNoOp:
                continue; // a barrier neither changes nor uses a wire
            case OperationType::kReset:
                if (!exactChannels)
                {
                    if (!freshRegister)
                        return false;
                    for (const auto qubit : op->AffectedQubits())
                        if (touched.find(qubit) != touched.end())
                            return false;
                }
                break;
            case OperationType::kComposite:
                if (!std::static_pointer_cast<Circuit<Time>>(op)->HasDeterministicEvolutionWith(draws, exactChannels, freshRegister, touched))
                    return false;
                continue; // the nested operations recorded their own wires
            default:
                return false;
            }
            for (const auto qubit : op->AffectedQubits())
                touched.insert(qubit);
        }
        return true;
    }

    // These operations can be prepared once without observing a classical result.
    // A mixed-state reset is a deterministic channel; a pure-state reset may
    // sample a branch and must remain in the per-shot suffix.
    bool HasOnlyDeterministicOperations(bool exactChannels = false) const
    {
        return HasOnlyDeterministicOperationsWith(ChannelDraws::kAll, exactChannels);
    }

    bool HasOnlyDeterministicOperationsWith(ChannelDraws draws, bool exactChannels) const
    {
        for (const auto &op : operations)
        {
            switch (op->GetType())
            {
            case OperationType::kQuantumChannel:
                if (!exactChannels && IsDrawnChannel(op, draws))
                    return false;
                break;
            case OperationType::kGate:
            case OperationType::kDelay:
            case OperationType::kNoOp:
                break;
            case OperationType::kReset:
                if (!exactChannels)
                    return false;
                break;
            case OperationType::kComposite:
                if (!std::static_pointer_cast<Circuit<Time>>(op)->HasOnlyDeterministicOperationsWith(draws, exactChannels))
                    return false;
                break;
            default:
                return false;
            }
        }
        return true;
    }

    // Check dependencies on the measured wires. A caller choosing a terminal
    // sampler for a particular backend should use HasOpsAfterMeasurementsOn
    // with its policy, since pruning can also constrain independent wires.
    bool HasOpsAfterMeasurements(bool exactChannels = false) const
    {
        return HasOpsAfterMeasurementsOn({exactChannels, false});
    }

    bool HasOpsAfterMeasurementsOn(Simulators::ShotPrefixPolicy policy) const
    {
        size_t measuredWidth;
        return HasOpsAfterMeasurementsDrawing(ChannelDraws::kAll, policy.exactChannels, measuredWidth, policy.contiguous);
    }

    // Written order requires a literal terminal readout: no gate or deferred
    // branch may cross a measurement. The final measurements can be sampled
    // together from the shared state in their original wire and write order.
    bool CanBatchMeasurements(Simulators::ShotPrefixPolicy policy, size_t *measuredWidth = nullptr) const
    {
        size_t width;
        const bool dynamic = HasOpsAfterMeasurementsDrawing(ChannelDraws::kAll, policy.exactChannels, width, policy.contiguous);
        if (measuredWidth)
            *measuredWidth = width;
        return !dynamic;
    }

    // As HasOpsAfterMeasurements, and report the number of distinct measured
    // qubits when all measurements can be sampled together. Early exits for
    // dynamic circuits leave the width zero. A separate name keeps
    // &Circuit::HasOpsAfterMeasurements unambiguous for callers that bind it.
    bool HasOpsAfterMeasurementsWithWidth(bool exactChannels, size_t &measuredWidth, bool contiguousPrefix = false) const
    {
        return HasOpsAfterMeasurementsDrawing(ChannelDraws::kAll, exactChannels, measuredWidth, contiguousPrefix);
    }

    // As HasOpsAfterMeasurements, saying how channels count.
    bool HasOpsAfterMeasurementsWith(ChannelDraws draws, bool exactChannels, bool contiguousPrefix = false) const
    {
        size_t measuredWidth;
        return HasOpsAfterMeasurementsDrawing(draws, exactChannels, measuredWidth, contiguousPrefix);
    }

    bool HasOpsAfterMeasurementsDrawing(ChannelDraws draws, bool exactChannels, size_t &measuredWidth, bool contiguousPrefix = false) const
    {
        measuredWidth = 0;
        std::unordered_set<Types::qubit_t> measuredQubits;
        std::unordered_set<Types::qubit_t> affectedQubits;
        std::unordered_set<Types::qubit_t> resetQubits;
        bool sawMeasurement = false;

        for (const auto &op : operations)
        {
            // A terminal batch can skip collapse only when no later operation
            // must run on the collapsed (and renormalized) state.
            if (contiguousPrefix && sawMeasurement && op->GetType() != OperationType::kMeasurement && op->GetType() != OperationType::kNoOp)
                return true;
            // Deterministic nested circuits execute as one prefix operation. Keep
            // composites with classical results opaque to terminal extraction.
            if (op->GetType() == OperationType::kComposite &&
                !std::static_pointer_cast<Circuit<Time>>(op)->HasOnlyDeterministicOperationsWith(draws, exactChannels))
                return true;
            // A branch drawn per shot: no prepared state can serve several
            // shots, whether or not its wires are measured afterwards, since
            // the branch taken conditions every qubit entangled with them.
            if (!exactChannels && IsDrawnChannel(op, draws))
                return true;
            const auto qubits = op->AffectedQubits();

            if (op->GetType() == OperationType::kMeasurement)
            {
                sawMeasurement = true;
                for (const auto qbit : qubits)
                    if (resetQubits.find(qbit) != resetQubits.end()) // there is a reset on this qubit already and
                                                                     // it's not at the beginning of the circuit
                        return true;

                /*
                const auto bits = op->AffectedBits();
                if (bits.size() != qubits.size())
                        return true;

                for (size_t b = 0; b < bits.size(); ++b)
                        if (bits[b] != qubits[b])
                                return true;
                */
                measuredQubits.insert(qubits.begin(), qubits.end());
            }
            else if (op->GetType() == OperationType::kConditionalGate || op->GetType() == OperationType::kConditionalMeasurement ||
                     op->GetType() == OperationType::kRandomGen || op->GetType() == OperationType::kConditionalRandomGen)
                return true;
            else if (op->GetType() == OperationType::kReset)
            {
                if (exactChannels)
                {
                    for (const auto qbit : qubits)
                        if (measuredQubits.find(qbit) != measuredQubits.end())
                            return true;
                    affectedQubits.insert(qubits.begin(), qubits.end());
                    continue;
                }
                // resets in the middle of the circuit are treated as measurements
                for (const auto qbit : qubits)
                {
                    // if there is already a gate applied on the qubit but no measurement
                    // yet, it's considered in the middle
                    // if there is no gate applied,
                    // then it's the first operation on the qubit
                    if (affectedQubits.find(qbit) != affectedQubits.end() || measuredQubits.find(qbit) != measuredQubits.end())
                        resetQubits.insert(qbit);

                    affectedQubits.insert(qbit);
                }
            }
            else
            {
                for (const auto qbit : qubits)
                {
                    if (measuredQubits.find(qbit) != measuredQubits.end()) // there is a measurement on this qubit already
                        return true;

                    if (resetQubits.find(qbit) != resetQubits.end()) // there is a reset on this qubit already and
                                                                     // it's not at the beginning of the circuit
                        return true;

                    affectedQubits.insert(qbit);
                }
            }
        }

        // A trailing mid-circuit reset still has to run. ExecuteNonMeasurements
        // defers it like a measurement, and the terminal-measurement path would
        // drop it (e.g. sampled T1 noise before an expectation value).
        if (resetQubits.empty())
            measuredWidth = measuredQubits.size();
        return !resetQubits.empty();
    }

    // Plan the same prefix as an execution on the backend with this policy.
    std::vector<bool> PlanNonMeasurements(OperationState &state, Simulators::ShotPrefixPolicy policy) const
    {
        return ExecuteNonMeasurements(nullptr, state, nullptr, policy.exactChannels, RequiresContiguousPrefix(policy));
    }

    /**
     * @brief Execute the non-measurements operations from the circuit on the
     * given simulator.
     *
     * Execute the non-measurements operations from the circuit on the given
     * simulator.
     * @param sim The simulator to execute the circuit on.
     * @param state The classical state containing the classical bits.
     * @param curMaxBondDim Pointer to the current maximum bond dimension, if
     * applicable.
     * @param contiguousPrefix Stop at the first deferred operation during a dry run.
     * @return A bool vector with the executed operations marked.
     * @sa ISimulator
     * @sa OperationState
     */
    std::vector<bool> ExecuteNonMeasurements(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim = nullptr,
                                             bool exactChannels = false, bool contiguousPrefix = false) const
    {
        if (sim)
        {
            const auto policy = sim->GetShotPrefixPolicy();
            exactChannels = policy.exactChannels;
            contiguousPrefix = RequiresContiguousPrefix(policy);
        }
        // With gate fusion, the look-ahead routing of an MPS/MPO follows the
        // simulator's upcoming operations in order, and stepping over an operation
        // that is deferred to the shots breaks that plan for the rest of this
        // prefix. Plan the order that actually runs instead: the operations
        // executed here first, then the deferred ones.
        bool planExecutionOrder = sim && sim->IsGateFusionEnabled() && sim->IsRoutingLookaheadEnabled() && sim->GetGatesCounter() == 0;
        const bool releasePrefix = sim && Simulators::UsesTwoSiteChainFusion(*sim);
        std::vector<bool> mask;
        if (planExecutionOrder || releasePrefix)
        {
            OperationState dryState(state);
            mask = ExecuteNonMeasurements(nullptr, dryState, nullptr, exactChannels, contiguousPrefix);
            planExecutionOrder =
                planExecutionOrder && std::find(mask.begin(), mask.end(), true) != mask.end() && std::find(mask.begin(), mask.end(), false) != mask.end();
        }
        if (releasePrefix && mask.empty())
        {
            if (!Simulators::CompletedPairReleases(operations, sim->SwapGatesRelabelQubits()).empty())
                sim->SetUpcomingGatesThroughFlush(operations);
        }
        else if (planExecutionOrder || releasePrefix)
        {
            const size_t dif = operations.size() - mask.size();
            OperationsVector ordered(operations.begin(), operations.begin() + dif);
            ordered.reserve(operations.size());
            for (size_t i = dif; i < operations.size(); ++i)
                if (mask[i - dif])
                    ordered.emplace_back(operations[i]);
            // This call flushes the shared prefix before deferred shots run.
            // Only gates actually submitted before that flush may justify a release.
            if (releasePrefix && !Simulators::CompletedPairReleases(ordered, sim->SwapGatesRelabelQubits()).empty())
            {
                sim->SetUpcomingGatesThroughFlush(ordered);
                planExecutionOrder = true;
            }
            else if (planExecutionOrder || (releasePrefix && !Simulators::CompletedPairReleases(operations, sim->SwapGatesRelabelQubits()).empty()))
            {
                for (size_t i = dif; i < operations.size(); ++i)
                    if (!mask[i - dif])
                        ordered.emplace_back(operations[i]);
                sim->SetUpcomingGates(ordered);
                planExecutionOrder = true;
            }
        }

        std::vector<bool> executedOps;
        executedOps.reserve(operations.size());

        // Quantum wires of every operation deferred to the shots, and classical
        // bits those operations write or read. The two index spaces are kept
        // apart: classical bit c_k says nothing about wire q_k, so remapping
        // classical registers must not move operations into or out of the
        // shared prefix.
        std::unordered_set<Types::qubit_t> measuredQubits;
        std::unordered_set<size_t> deferredBits;
        std::unordered_set<Types::qubit_t> affectedQubits;

        bool executionStopped = false;

        for (size_t i = 0; i < operations.size(); ++i)
        {
            auto &op = operations[i];
            const auto qubits = op->AffectedQubits();

            bool executed = false;

            if (op->GetType() == OperationType::kMeasurement || op->GetType() == OperationType::kConditionalMeasurement ||
                op->GetType() == OperationType::kRandomGen || op->GetType() == OperationType::kConditionalRandomGen)
            {
                measuredQubits.insert(qubits.begin(), qubits.end());
                const auto bits = op->AffectedBits();
                deferredBits.insert(bits.begin(), bits.end());
            }
            else if (op->GetType() == OperationType::kReset)
            {
                // Mixed-state resets are channels unless they follow a deferred
                // measurement/operation on the same wire. Pure-state resets may
                // only be shared before that wire has been used.
                executed = true;
                for (auto qubit : qubits)
                    if (exactChannels ? measuredQubits.find(qubit) != measuredQubits.end() : affectedQubits.find(qubit) != affectedQubits.end())
                    {
                        executed = false;
                        break;
                    }

                if (executed)
                {
                    if (sim)
                    {
                        ExecuteOperation(op, sim, state, curMaxBondDim);
                    }
                }
                else
                    measuredQubits.insert(qubits.begin(), qubits.end());
            }
            else // regular gate or conditional gate
            {
                const auto bits = op->AffectedBits();

                // a measurement on a qubit prevents execution of any following gate
                // than affects the same qubit also a gate that's not executed and it
                // would affect certain qubits will prevent the execution of any
                // following gate that affects those qubits

                bool canExecute =
                    op->GetType() == OperationType::kGate ||
                    // a channel is applied once where it is exact or has one branch only; otherwise a branch is drawn per shot
                    (op->GetType() == OperationType::kQuantumChannel && (exactChannels || IsDeterministicChannel(op))) ||
                    op->GetType() == OperationType::kDelay || op->GetType() == OperationType::kNoOp ||
                    (op->GetType() == OperationType::kComposite && std::static_pointer_cast<Circuit<Time>>(op)->HasOnlyDeterministicOperations(exactChannels));

                if (canExecute) // a conditional gate cannot be executed, it needs
                                // something executed at each shot, either a
                                // measurement or a random number generated
                {
                    for (auto bit : bits)
                        if (deferredBits.find(bit) != deferredBits.end())
                        {
                            canExecute = false;
                            break;
                        }

                    for (auto qubit : qubits)
                        if (measuredQubits.find(qubit) != measuredQubits.end())
                        {
                            canExecute = false;
                            break;
                        }
                }

                if (canExecute)
                {
                    if (sim)
                    {
                        ExecuteOperation(op, sim, state, curMaxBondDim);
                    }
                    executed = true;
                }
                else
                {
                    // this is a 'trick', if it cannot execute, then neither can any
                    // following gate that affects any of the already involved qubits
                    deferredBits.insert(bits.begin(), bits.end());
                    measuredQubits.insert(qubits.begin(), qubits.end());
                }
            }

            affectedQubits.insert(qubits.begin(), qubits.end());

            if (!executed)
            {
                if (contiguousPrefix)
                {
                    // Earlier operations all ran. Replay this entire suffix
                    // in its original order on each trajectory.
                    executedOps.resize(operations.size() - i, false);
                    break;
                }
                // Every deferred operation already recorded its wires in measuredQubits.
                executionStopped = true;
                if (sim && sim->IsGateFusionEnabled())
                {
                    // with the execution order planned, deferred operations are at the
                    // end of the upcoming operations and are not stepped over here
                    if (!planExecutionOrder)
                        sim->IncrementGatesCounter();
                }
                else if (sim &&
                         (sim->GetSimulationType() == Simulators::SimulationType::kMatrixProductState ||
                          sim->GetSimulationType() == Simulators::SimulationType::kMatrixProductOperator) &&
                         sim->SupportsMPSSwapOptimization() && op->GetType() != OperationType::kRandomGen &&
                         op->GetType() != OperationType::kConditionalRandomGen && op->GetType() != OperationType::kNoOp)
                    sim->SetGatesCounter(sim->GetGatesCounter() + 1);
            }
            if (executionStopped)
                executedOps.emplace_back(executed);
        }

        if (sim)
        {
            if (sim->IsGateFusionEnabled())
                sim->FlushPendingGates();
            if (curMaxBondDim)
                *curMaxBondDim = std::max(*curMaxBondDim, sim->GetExecutedMaxBondDimension());
        }

        return executedOps;
    }

    /**
     * @brief Execute the measurement operations from the circuit on the given
     * simulator.
     *
     * Execute the measurements operations from the circuit on the given
     * simulator.
     * @param sim The simulator to execute the circuit on.
     * @param state The classical state containing the classical bits.
     * @param curMaxBondDim Pointer to the current maximum bond dimension, if
     * applicable.
     * @sa ISimulator
     * @sa OperationState
     */
    void ExecuteMeasurements(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, const std::vector<bool> &executedOps,
                             size_t *curMaxBondDim = nullptr) const
    {
        state.Reset();
        if (!sim)
            return;

        // if (executedOps.empty() && !operations.empty()) throw
        // std::runtime_error("The executed operations vector is empty");

        const size_t dif = operations.size() - executedOps.size();

        for (size_t i = dif; i < operations.size(); ++i)
            if (!executedOps[i - dif])
                ExecuteOperation(operations[i], sim, state, curMaxBondDim);

        if (sim->IsGateFusionEnabled())
            sim->FlushPendingGates();
        if (curMaxBondDim)
            *curMaxBondDim = std::max(*curMaxBondDim, sim->GetExecutedMaxBondDimension());
    }

    /**
     * @brief Returns a new circuit with the operations that were not yet
     * executed.
     *
     * The parameter is modified to reflect the newly created circuit, which
     * contains only the operations that were not yet executed.
     *
     * @param executedOps A vector of bools indicating which operations were
     * executed.
     * @return A new circuit with the operations that were not yet executed.
     */
    std::shared_ptr<Circuits::Circuit<Time>> RemoveExecutedOperations(std::vector<bool> &executedOps) const
    {
        if (executedOps.empty())
        {
            executedOps.resize(size(), false);
            return std::make_shared<Circuit<Time>>(operations, globalPhase_);
        }

        OperationsVector newops;
        newops.reserve(operations.size());

        const size_t dif = operations.size() - executedOps.size();
        // The shared prefix runs only physical operations. Leave its scalar
        // phase in the residual circuit, including phases of executed composites.
        double residualPhase = globalPhase_;
        for (size_t i = 0; i < operations.size(); ++i)
            if (i >= dif && !executedOps[i - dif])
                newops.emplace_back(operations[i]);
            else if (operations[i] && operations[i]->GetType() == OperationType::kComposite)
                residualPhase += std::static_pointer_cast<Circuit<Time>>(operations[i])->TotalGlobalPhase();

        std::vector<bool> newExecutedOps(newops.size(), false);
        executedOps.swap(newExecutedOps);

        return std::make_shared<Circuit<Time>>(newops, residualPhase);
    }

    // used internally to optimize measurements in the case of having measurements
    // only at the end of the circuit
    std::shared_ptr<MeasurementOperation<Time>> GetLastMeasurements(const std::vector<bool> &executedOps, bool sort = true) const
    {
        return GetTerminalReadout(executedOps, sort, false);
    }

    std::shared_ptr<MeasurementOperation<Time>> GetTerminalReadout(const std::vector<bool> &executedOps, bool sort, bool written) const
    {
        const size_t dif = operations.size() - executedOps.size();
        std::vector<std::pair<Types::qubit_t, size_t>> measurements;
        std::vector<ReadoutRates> readout;
        std::unordered_map<size_t, size_t> lastWrite;
        bool anyReadout = false;
        measurements.reserve(dif);
        readout.reserve(dif);

        for (size_t i = dif; i < operations.size(); ++i)
            if (!executedOps[i - dif] && operations[i]->GetType() == OperationType::kMeasurement)
            {
                auto measOp = std::static_pointer_cast<MeasurementOperation<Time>>(operations[i]);
                const auto &qubits = measOp->GetQubits();
                const auto &bits = measOp->GetBitsIndices();
                const auto &rates = measOp->GetReadout();

                for (size_t j = 0; j < qubits.size(); ++j)
                {
                    if (!written)
                        lastWrite[bits[j]] = measurements.size();
                    measurements.emplace_back(qubits[j], bits[j]);
                    readout.push_back(j < rates.size() ? rates[j] : ReadoutRates{});
                }

                anyReadout = anyReadout || measOp->HasReadout();
            }

        // Written readout keeps every record and its readout rates. The
        // physical sampler deduplicates repeated qubits, then each occurrence
        // writes its own result in source order.
        // Only the final write to each classical bit is observable in a terminal
        // measurement batch. Drop overwritten writes before sorting for a backend,
        // otherwise sorting can change which qubit (and readout rate) wins.
        if (!written)
        {
            std::vector<size_t> order;
            order.reserve(lastWrite.size());
            for (size_t i = 0; i < measurements.size(); ++i)
                if (lastWrite.at(measurements[i].second) == i)
                    order.push_back(i);

            // Keep each surviving readout rate attached to its measurement pair.
            if (sort)
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return measurements[a].first < measurements[b].first; });

            if (sort || order.size() != measurements.size())
            {
                std::vector<std::pair<Types::qubit_t, size_t>> sortedMeas;
                std::vector<ReadoutRates> sortedReadout;
                sortedMeas.reserve(order.size());
                sortedReadout.reserve(order.size());
                for (const auto idx : order)
                {
                    sortedMeas.push_back(measurements[idx]);
                    sortedReadout.push_back(readout[idx]);
                }
                measurements.swap(sortedMeas);
                readout.swap(sortedReadout);
            }
        }

        auto merged = std::make_shared<MeasurementOperation<Time>>(measurements);
        if (anyReadout)
            merged->SetReadout(std::move(readout));

        return merged;
    }

    /**
     * @brief Checks if the circuit has clasically conditional operations.
     *
     * Checks if the circuit has clasically conditional operations.
     *
     * @return True if the circuit has clasically conditional operations, false
     * otherwise.
     */
    bool HasConditionalOperations() const
    {
        for (const auto &op : operations)
            if (op->GetType() == OperationType::kConditionalGate || op->GetType() == OperationType::kConditionalMeasurement ||
                op->GetType() == OperationType::kConditionalRandomGen)
                return true;

        return false;
    }

    /**
     * @brief Checks if the circuit has only operations that act on adjacent
     * qubits.
     *
     * Checks if the circuit has only operations that act on adjacent qubits.
     * Can be useful in picking up a tensor network contractor, for example.
     * Also such a circuit is easier to simulate in a MPS simulator, since swap
     * gates are not needed to be added to bring up the qubits next to each other
     * before applying a two qubits gate.
     *
     * @return True if the circuit has operations that are not gates, false
     * otherwise.
     */
    bool ActsOnlyOnAdjacentQubits() const
    {
        for (const auto &op : operations)
        {
            const auto qubits = op->AffectedQubits();
            if (qubits.size() <= 1)
                continue;

            if (qubits.size() == 2)
            {
                if (std::abs(qubits[0] - qubits[1]) != 1)
                    return false;
            }
            else
            {
                Types::qubit_t minQubit = qubits[0];
                Types::qubit_t maxQubit = qubits[0];

                for (size_t i = 1; i < qubits.size(); ++i)
                {
                    if (qubits[i] < minQubit)
                        minQubit = qubits[i];
                    else if (qubits[i] > maxQubit)
                        maxQubit = qubits[i];
                }

                if (maxQubit - minQubit >= qubits.size())
                    return false;
            }
        }

        return true;
    }

    /**
     * @brief Checks if the circuit is a forest circuit.
     *
     * Checks if the circuit is a forest circuit.
     *
     * @return True if the circuit is a forest circuit, false otherwise.
     */
    bool IsForest() const
    {
        std::unordered_map<Types::qubit_t, size_t> qubits;
        std::unordered_map<Types::qubit_t, Types::qubits_vector> lastQubits;

        for (const auto &op : operations)
        {
            const auto q = op->AffectedQubits();
            // one qubit gates or other operations that do not affect qubits do not
            // change anything
            if (q.size() <= 1)
                continue;

            bool allInTheLastQubits = true;

            for (const auto qubit : q)
            {
                if (lastQubits.find(qubit) == lastQubits.end())
                {
                    allInTheLastQubits = false;
                    break;
                }
                else
                {
                    const auto &lastQ = lastQubits[qubit];

                    for (const auto q1 : q)
                        if (std::find(lastQ.cbegin(), lastQ.cend(), q1) == lastQ.cend())
                        {
                            allInTheLastQubits = false;
                            break;
                        }

                    if (!allInTheLastQubits)
                        break;
                }
            }

            if (allInTheLastQubits)
                continue;

            for (const auto qubit : q)
            {
                if (qubits[qubit] > 1) // if the qubit is affected again...
                    return false;

                ++qubits[qubit];

                lastQubits[qubit] = q;
            }
        }

        return true;
    }

    /**
     * @brief Checks if the circuit is a Clifford circuit.
     *
     * Checks if the circuit is a Clifford circuit.
     * Considers gates as Clifford if they are supported by the Clifford
     * simulator.
     *
     * @return True if the circuit is a Clifford circuit, false otherwise.
     */
    bool IsClifford() const override
    {
        for (const auto &op : operations)
            if (!op->IsClifford())
                return false;

        return true;
    }

    /**
     * @brief Get the percentage of Clifford operations in the circuit.
     *
     * Returns the percentage of Clifford operations in the circuit.
     * Considers gates as Clifford if they are supported by the Clifford
     * simulator.
     *
     * @return The percentage of Clifford operations in the circuit.
     */
    double CliffordPercentage() const
    {
        size_t cliffordOps = 0;
        for (const auto &op : operations)
            if (op->IsClifford())
                ++cliffordOps;

        return static_cast<double>(cliffordOps) / operations.size();
    }

    /**
     * @brief Get the qubits that are acted on by Clifford operations.
     *
     * Returns the qubits that are acted on only by Clifford operations.
     * Considers gates as Clifford if they are supported by the Clifford
     * simulator.
     *
     * @return The qubits that are acted on only by Clifford operations.
     */
    std::unordered_set<Types::qubit_t> GetCliffordQubits() const
    {
        std::unordered_set<Types::qubit_t> cliffordQubits;
        std::unordered_set<Types::qubit_t> nonCliffordQubits;

        for (const auto &op : operations)
        {
            const auto qubits = op->AffectedQubits();
            if (op->IsClifford())
            {
                for (const auto q : qubits)
                    cliffordQubits.insert(q);
            }
            else
            {
                for (const auto q : qubits)
                    nonCliffordQubits.insert(q);
            }
        }

        for (const auto q : nonCliffordQubits)
            cliffordQubits.erase(q);

        return cliffordQubits;
    }

    /**
     * @brief Splits a circuit that has disjoint subcircuits in it into separate
     * circuits
     *
     * Splits a circuit that has disjoint subcircuits in it into separate
     * circuits.
     *
     * @return A vector of shared pointers to the separate circuits.
     */
    std::vector<std::shared_ptr<Circuit<Time>>> SplitCircuit() const
    {
        std::vector<std::shared_ptr<Circuit<Time>>> circuits;

        // find how many disjoint circuits we have in this circuit

        std::unordered_map<Types::qubit_t, std::unordered_set<Types::qubit_t>> circuitsMap;
        auto allQubits = GetQubits();
        std::unordered_map<Types::qubit_t, Types::qubit_t> qubitCircuitMap;

        // start with a bunch of disjoint sets of qubits, containing each a single
        // qubit

        for (auto qubit : allQubits)
        {
            circuitsMap[qubit] = std::unordered_set<Types::qubit_t>{qubit};
            qubitCircuitMap[qubit] = qubit;
        }

        // then the gates will join them together into circuits

        for (const auto &op : operations)
        {
            const auto qubits = op->AffectedQubits();

            if (qubits.empty())
                continue;

            auto qubitIt = qubits.cbegin();
            auto firstQubit = *qubitIt;
            // where is the first qubit in the disjoint sets?
            auto firstQubitCircuit = qubitCircuitMap[firstQubit];

            ++qubitIt;

            for (; qubitIt != qubits.cend(); ++qubitIt)
            {
                auto qubit = *qubitIt;

                // where is the qubit in the disjoint sets?
                auto qubitCircuit = qubitCircuitMap[qubit];

                // join the circuits / qubits sets

                if (firstQubitCircuit != qubitCircuit)
                {
                    // join the circuits
                    circuitsMap[firstQubitCircuit].insert(circuitsMap[qubitCircuit].begin(), circuitsMap[qubitCircuit].end());

                    // update the qubit to circuit map
                    for (auto q : circuitsMap[qubitCircuit])
                        qubitCircuitMap[q] = firstQubitCircuit;

                    // remove the joined circuit
                    circuitsMap.erase(qubitCircuit);
                }
            }
        }

        size_t circSize = 1ULL;
        // static cast added to prevent compiler error on MacOS
        circSize = std::max(circSize, static_cast<size_t>(circuitsMap.size()));
        circuits.resize(circSize);

        for (size_t i = 0; i < circuits.size(); ++i)
            circuits[i] = std::make_shared<Circuit<Time>>();
        circuits.front()->SetGlobalPhase(globalPhase_);

        std::unordered_map<Types::qubit_t, size_t> qubitsSetsToCircuit;

        size_t circuitNo = 0;
        for (const auto &[id, qubitSet] : circuitsMap)
        {
            qubitsSetsToCircuit[id] = circuitNo;

            ++circuitNo;
        }

        // now fill them up with the operations

        for (const auto &op : operations)
        {
            const auto qubits = op->AffectedQubits();

            if (qubits.empty())
            {
                circuits[0]->AddOperation(op->Clone());
                continue;
            }

            const auto circ = qubitsSetsToCircuit[qubitCircuitMap[*qubits.cbegin()]];

            circuits[circ]->AddOperation(op->Clone());
        }

        return circuits;
    }

    /**
     * @brief Converts the circuit to layers.
     *
     * The circuit is split in layers, each layer being a separate circuit.
     * Operations are cloned.
     * @return The layers.
     */
    std::vector<std::shared_ptr<Circuits::Circuit<Time>>> ToLayers() const
    {
        return BuildLayers(false, true);
    }

    /**
     * @brief Converts the circuit to layers.
     *
     * The circuit is split in layers, each layer being a separate circuit.
     * Operations are not cloned, the shared pointers point to the same operations
     * as the ones from the circuit.
     * @return The layers.
     */
    std::vector<std::shared_ptr<Circuits::Circuit<Time>>> ToLayersNoClone() const
    {
        return BuildLayers(false, false);
    }

    /**
     * @brief Converts the circuit to layers oriented on multiple qubit gates.
     *
     * The circuit is split in layers, each layer being a separate circuit.
     * Operations are cloned.
     * It's not as ToLayers above, the order of the operations in a layer matters.
     * If the one qubit gates would be contracted into the ones on more than one
     * qubit, then it would be the situation of normal layers.
     * @return The layers.
     */
    std::vector<std::shared_ptr<Circuits::Circuit<Time>>> ToMultipleQubitsLayers() const
    {
        return BuildLayers(true, true);
    }

    /**
     * @brief Converts the circuit to layers oriented on multiple qubit gates.
     *
     * The circuit is split in layers, each layer being a separate circuit.
     * Operations are not cloned.
     * It's not as ToLayers above, the order of the operations in a layer matters.
     * If the one qubit gates would be contracted into the ones on more than one
     * qubit, then it would be the situation of normal layers.
     * @return The layers.
     */
    std::vector<std::shared_ptr<Circuits::Circuit<Time>>> ToMultipleQubitsLayersNoClone() const
    {
        return BuildLayers(true, false);
    }

    /**
     * @brief Converts the layers back to a circuit.
     *
     * The layers are converted back to a circuit by joining the individual
     * circuits into a single one.
     * @param layers The layers to convert.
     * @return The circuit.
     * @sa Circuits::Circuit
     */
    static std::shared_ptr<Circuits::Circuit<Time>> LayersToCircuit(const std::vector<std::shared_ptr<Circuits::Circuit<Time>>> &layers)
    {
        auto circuit{std::make_shared<Circuits::Circuit<Time>>()};

        for (const auto &layer : layers)
            circuit->AddCircuit(layer);

        return circuit;
    }

    /**
     * @brief Checks if any operation is a branching one.
     *
     * Checks if any operation is a branching one, meaning that it can lead to
     * splitting paths (relevant for the path integral simulator).
     *
     * @return True if it branches a path, false otherwise.
     */
    bool IsBranching() const override
    {
        for (const auto &op : GetOperations())
            if (op->IsBranching())
                return true;

        return false;
    }

    /**
     * @brief Get the begin iterator for the operations.
     *
     * Returns the begin iterator for the operations.
     * @return The begin iterator for the operations.
     */
    iterator begin() noexcept
    {
        return operations.begin();
    }

    /**
     * @brief Get the end iterator for the operations.
     *
     * Returns the end iterator for the operations.
     * @return The end iterator for the operations.
     */
    iterator end() noexcept
    {
        return operations.end();
    }

    /**
     * @brief Get the begin iterator for the operations.
     *
     * Returns the begin iterator for the operations.
     * @return The begin iterator for the operations.
     */
    const_iterator begin() const noexcept
    {
        return operations.begin();
    }

    /**
     * @brief Get the end iterator for the operations.
     *
     * Returns the end iterator for the operations.
     * @return The end iterator for the operations.
     */
    const_iterator end() const noexcept
    {
        return operations.end();
    }

    /**
     * @brief Get the const begin iterator for the operations.
     *
     * Returns the const begin iterator for the operations.
     * @return The const begin iterator for the operations.
     */
    const_iterator cbegin() const noexcept
    {
        return operations.cbegin();
    }

    /**
     * @brief Get the const end iterator for the operations.
     *
     * Returns the const end iterator for the operations.
     * @return The const end iterator for the operations.
     */
    const_iterator cend() const noexcept
    {
        return operations.cend();
    }

    /**
     * @brief Get the reverse begin iterator for the operations.
     *
     * Returns the reverse begin iterator for the operations.
     * @return The reverse begin iterator for the operations.
     */
    reverse_iterator rbegin() noexcept
    {
        return operations.rbegin();
    }

    /**
     * @brief Get the reverse end iterator for the operations.
     *
     * Returns the reverse end iterator for the operations.
     * @return The reverse end iterator for the operations.
     */
    reverse_iterator rend() noexcept
    {
        return operations.rend();
    }

    /**
     * @brief Get the const reverse begin iterator for the operations.
     *
     * Returns the const reverse begin iterator for the operations.
     * @return The const reverse begin iterator for the operations.
     */
    const_reverse_iterator crbegin() const noexcept
    {
        return operations.crbegin();
    }

    /**
     * @brief Get the const reverse end iterator for the operations.
     *
     * Returns the const reverse end iterator for the operations.
     * @return The const reverse end iterator for the operations.
     */
    const_reverse_iterator crend() const noexcept
    {
        return operations.crend();
    }

    /**
     * @brief Get the number of operations in the circuit.
     *
     * Returns the number of operations in the circuit.
     * @return The number of operations in the circuit.
     */
    auto size() const
    {
        return operations.size();
    }

    /**
     * @brief Check if the circuit is empty.
     *
     * Returns true if the circuit is empty, false otherwise.
     * @return True if the circuit is empty, false otherwise.
     */
    auto empty() const
    {
        return operations.empty();
    }

    /**
     * @brief Get the operation at a given position.
     *
     * Returns the operation at the given position.
     * @param pos The position of the operation to get.
     * @return The operation at the given position.
     */
    auto &operator[](size_t pos)
    {
        return operations[pos];
    }

    /**
     * @brief Get the operation at a given position.
     *
     * Returns the operation at the given position.
     * @param pos The position of the operation to get.
     * @return The operation at the given position.
     */
    const auto &operator[](size_t pos) const
    {
        return operations[pos];
    }

    /**
     * @brief Resizes the circuit.
     *
     * Resizes the circuit, but it cannot make it larger, only smaller, by
     * removing the last operations.
     * @param size The new size of the circuit.
     */
    void resize(size_t size)
    {
        if (size < operations.size())
            operations.resize(size);
    }

  private:
    bool RequiresContiguousPrefix(Simulators::ShotPrefixPolicy policy) const
    {
        return policy.contiguous || (policy.contiguousWithDrawnChannels && HasDrawnChannels());
    }

    std::vector<std::shared_ptr<Circuit<Time>>> BuildLayers(bool multiQubitLayers, bool clone) const
    {
        std::vector<std::shared_ptr<Circuit<Time>>> layers{std::make_shared<Circuit<Time>>()};
        layers.front()->SetGlobalPhase(globalPhase_);
        std::unordered_map<Types::qubit_t, size_t> qubitLevel;
        std::unordered_map<size_t, size_t> lastRead;
        std::unordered_map<size_t, size_t> lastWrite;

        for (const auto &op : operations)
        {
            if (!op)
                throw std::invalid_argument("Circuit contains a null operation.");
            const auto qubits = op->AffectedQubits();
            const bool quantum = op->CanAffectQuantumState();
            // An idle period follows activity on its own wire. Unrelated
            // wires may already have advanced several layers beyond it.
            size_t level = quantum || op->GetType() == OperationType::kDelay ? 0 : layers.size();
            const bool advance = quantum && (!multiQubitLayers || qubits.size() > 1);
            for (const auto q : qubits)
                level = std::max(level, qubitLevel[q] + advance);

            std::vector<size_t> reads;
            auto writes = op->AffectedBits();
            if (op->IsConditional())
            {
                reads.swap(writes);
                const auto &nested = std::static_pointer_cast<IConditionalOperation<Time>>(op)->GetOperation();
                if (nested)
                    writes = nested->AffectedBits();
            }
            // Operations in one layer retain input order. Both conditional and
            // unconditional writes must follow all earlier users of the old bit.
            for (const auto bit : reads)
                level = std::max(level, lastWrite[bit]);
            for (const auto bit : writes)
                level = std::max({level, lastRead[bit], lastWrite[bit]});

            for (const auto q : qubits)
                qubitLevel[q] = level;
            const size_t usedLevel = std::max<size_t>(1, level);
            for (const auto bit : reads)
                lastRead[bit] = std::max(lastRead[bit], usedLevel);
            for (const auto bit : writes)
                lastWrite[bit] = usedLevel;
            while (layers.size() < usedLevel)
                layers.emplace_back(std::make_shared<Circuit<Time>>());
            layers[usedLevel - 1]->AddOperation(clone ? op->Clone() : op);
        }
        return layers;
    }

    // A conditional's AffectedBits() is deliberately predicate-only. Register
    // sizing, mapping and dependencies also need the wrapped operation's outputs.
    // Nested circuits collect their referenced bits through GetBits().
    static std::vector<size_t> GetReferencedBits(const OperationPtr &op)
    {
        auto bits = op->AffectedBits();
        if (op->IsConditional())
        {
            const auto conditional = std::static_pointer_cast<IConditionalOperation<Time>>(op);
            if (const auto operation = conditional->GetOperation())
            {
                const auto outputs = GetReferencedBits(operation);
                bits.insert(bits.end(), outputs.begin(), outputs.end());
            }
        }
        return bits;
    }

    static void ApplyPhase(Simulators::ISimulator &sim, double phase)
    {
        if (phase == 0.)
            return;
        const auto sourcePosition = sim.GetGatesCounter();
        sim.ApplyU(0, 0., 0., 0., phase); // Scalar times identity on the full register.
        if (sim.IsGateFusionEnabled())
            sim.FlushPendingGates();
        sim.SetGatesCounter(sourcePosition); // The phase has no position in the routing window.
    }

    void ExecuteWithPhase(const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim, bool resetBits) const
    {
        const double phase = sim ? PhaseForSimulator(sim->GetType(), sim->GetSimulationType(), sim->GetNumberOfQubits()) : 0.;
        if (resetBits)
            state.Reset();
        ExecutePhysicalOperations(sim, state, curMaxBondDim);
        if (sim)
            ApplyPhase(*sim, phase);
    }

    static void FinishPhysicalOperations(const std::shared_ptr<Simulators::ISimulator> &sim, size_t *curMaxBondDim)
    {
        if (sim->IsGateFusionEnabled())
            sim->FlushPendingGates();
        if (curMaxBondDim)
            *curMaxBondDim = std::max(*curMaxBondDim, sim->GetExecutedMaxBondDimension());
    }

    static void ExecuteOperation(const OperationPtr &op, const std::shared_ptr<Simulators::ISimulator> &sim, OperationState &state, size_t *curMaxBondDim)
    {
        const auto type = op->GetType();
        const bool mayFlush = type != OperationType::kGate && sim->IsGateFusionEnabled();
        // A delay changes no state, so it need not end the operations held back
        // for fusion; the simulator says whether it can step over one.
        if (mayFlush && type == OperationType::kDelay && sim->SkipIdleOperation())
        {
            op->Execute(sim, state);
            return;
        }
        // A simulator that fuses channels takes them into its pending operations.
        const bool boundary = mayFlush && !(type == OperationType::kQuantumChannel && sim->FusesQuantumChannels());
        const auto sourcePosition = boundary ? sim->GetGatesCounter() : 0;
        if (boundary)
            sim->FlushPendingGates();
        if (type == OperationType::kComposite)
        {
            // Reset classical bits once at the start of the shot, not when entering
            // a nested circuit: its conditions and writes share the enclosing state.
            const auto circuit = std::static_pointer_cast<Circuit<Time>>(op);
            for (const auto &nested : circuit->GetOperations())
                ExecuteOperation(nested, sim, state, curMaxBondDim);
            if (boundary)
            {
                sim->FlushPendingGates();
                sim->SetGatesCounter(sourcePosition + 1);
            }
            return;
        }
        op->Execute(sim, state);
        // A circuit boundary is one source operation, even if it invokes no
        // simulator primitive (delay/classical op) or several (reset/conditional).
        if (boundary)
        {
            sim->FlushPendingGates();
            sim->SetGatesCounter(sourcePosition + 1);
        }
        if (curMaxBondDim)
        {
            const auto bondDim = sim->GetExecutedMaxBondDimension();
            if (bondDim > *curMaxBondDim)
                *curMaxBondDim = bondDim;
        }
    }

    /**
     * @brief Replaces the swap gate and three qubit gates with other operations
     *
     * Replaces the swap gate and three qubit gates with other operations to
     * prepare the circuit for distributed computing. Replaces all three qubit
     * gates (just ccnot and cswap will exist in the first phase) with several
     * gates on less qubits. Also replaces swap gates with three cnots (in the
     * first phase) if onlyThreeQubits is false (default value).
     * @param onlyThreeQubits If true, only three qubit gates will be replaced.
     */
    void ReplaceThreeQubitAndSwapGates(bool onlyThreeQubits = false)
    {
        // just replace all three qubit gates(just ccnot and cswap will exist in the
        // first phase) with several gates on less qubits also replace swap gates
        // with three cnots (in the first phase) the controlled ones must be
        // replaced as well

        // TODO: if composite operations will be implemented, those need to be
        // optimized as well

        std::vector<std::shared_ptr<IOperation<Time>>> newops;
        newops.reserve(operations.size());

        for (std::shared_ptr<IOperation<Time>> op : operations)
        {
            if (op->GetType() == OperationType::kGate)
            {
                std::shared_ptr<IQuantumGate<Time>> gate = std::static_pointer_cast<IQuantumGate<Time>>(op);

                if (NeedsConversion(gate, onlyThreeQubits))
                {
                    std::vector<std::shared_ptr<IGateOperation<Time>>> newgates = ConvertGate(gate, onlyThreeQubits);
                    newops.insert(newops.end(), newgates.begin(), newgates.end());
                }
                else
                    newops.push_back(op);
            }
            else if (op->GetType() == OperationType::kConditionalGate)
            {
                std::shared_ptr<ConditionalGate<Time>> condgate = std::static_pointer_cast<ConditionalGate<Time>>(op);
                std::shared_ptr<IQuantumGate<Time>> gate = std::static_pointer_cast<IQuantumGate<Time>>(condgate->GetOperation());

                if (NeedsConversion(gate, onlyThreeQubits))
                {
                    std::vector<std::shared_ptr<IGateOperation<Time>>> newgates = ConvertGate(gate, onlyThreeQubits);
                    std::shared_ptr<ICondition> cond = condgate->GetCondition();

                    for (auto gate : newgates)
                        newops.push_back(std::make_shared<ConditionalGate<Time>>(gate, cond));
                }
                else
                    newops.push_back(op);
            }
            else
                newops.push_back(op);
        }

        operations.swap(newops);
    }

    /**
     * @brief Checks if a gate needs to be converted before distribution.
     *
     * Checks if a gate needs to be converted before distribution.
     * @param gate The gate to check.
     * @param onlyThreeQubits If true, returns true only for three qubit gates.
     * @return True if the gate needs to be converted, false otherwise.
     * @sa IQuantumGate
     */
    static bool NeedsConversion(const std::shared_ptr<IQuantumGate<Time>> &gate, bool onlyThreeQubits = false)
    {
        const bool hasThreeQubits = gate->GetNumQubits() == 3;
        if (onlyThreeQubits)
            return hasThreeQubits;

        return hasThreeQubits || gate->GetGateType() == QuantumGateType::kSwapGateType;
    }

    /**
     * @brief Converts a gate for distributed computing.
     *
     * Converts a gate for distributed computing.
     * Replaces the gate with several gates on less qubits or in the case of swap
     * gates, with three cnots.
     * @param gate The gate to convert.
     * @param onlyThreeQubits If true, only three qubit gates will be replaced.
     * @return The converted gates.
     * @sa IQuantumGate
     * @sa IGateOperation
     */
    static std::vector<std::shared_ptr<IGateOperation<Time>>> ConvertGate(std::shared_ptr<IQuantumGate<Time>> &gate, bool onlyThreeQubits = false)
    {
        // TODO: if delays are used, how to transfer delays from the converted gate
        // to the resulting gates?
        std::vector<std::shared_ptr<IGateOperation<Time>>> newops;

        if (gate->GetNumQubits() == 3)
        {
            // must be converted no matter what
            if (gate->GetGateType() == QuantumGateType::kCCXGateType)
            {
                const size_t q1 = gate->GetQubit(0); // control 1
                const size_t q2 = gate->GetQubit(1); // control 2
                const size_t q3 = gate->GetQubit(2); // target

                // Sleator-Weinfurter decomposition
                newops.push_back(std::make_shared<CSxGate<Time>>(q2, q3));
                newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
                newops.push_back(std::make_shared<CSxDagGate<Time>>(q2, q3));
                newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
                newops.push_back(std::make_shared<CSxGate<Time>>(q1, q3));
            }
            else if (gate->GetGateType() == QuantumGateType::kCSwapGateType)
            {
                const size_t q1 = gate->GetQubit(0); // control 1
                const size_t q2 = gate->GetQubit(1); // control 2
                const size_t q3 = gate->GetQubit(2); // target

                // TODO: find a better decomposition
                // this one I've got with the qiskit transpiler
                newops.push_back(std::make_shared<CXGate<Time>>(q3, q2));

                newops.push_back(std::make_shared<CSxGate<Time>>(q2, q3));
                newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
                newops.push_back(std::make_shared<PhaseGate<Time>>(q3, M_PI));

                newops.push_back(std::make_shared<PhaseGate<Time>>(q2, -M_PI_2));

                newops.push_back(std::make_shared<CSxGate<Time>>(q2, q3));
                newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
                newops.push_back(std::make_shared<PhaseGate<Time>>(q3, M_PI));

                newops.push_back(std::make_shared<CSxGate<Time>>(q1, q3));

                newops.push_back(std::make_shared<CXGate<Time>>(q3, q2));
            }
            else
                newops.push_back(gate);
        }
        else if (!onlyThreeQubits && gate->GetGateType() == QuantumGateType::kSwapGateType)
        {
            // must be converted no matter what
            const size_t q1 = gate->GetQubit(0);
            const size_t q2 = gate->GetQubit(1);

            // for now replace it with three cnots, but maybe later make it
            // configurable there are other possibilities, for example three cy gates
            newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
            newops.push_back(std::make_shared<CXGate<Time>>(q2, q1));
            newops.push_back(std::make_shared<CXGate<Time>>(q1, q2));
        }
        else
            newops.push_back(gate);

        return newops;
    }

    double TotalGlobalPhase() const
    {
        double phase = globalPhase_;
        for (const auto &op : operations)
            if (op && op->GetType() == OperationType::kComposite)
                phase += std::static_pointer_cast<Circuit<Time>>(op)->TotalGlobalPhase();
        return phase;
    }

    OperationsVector operations; /**< The operations in the circuit. */
    double globalPhase_;
};

/**
 * @class ComparableCircuit
 * @brief Circuit class for holding the sequence of operations that can be
 * compared with another circuit.
 *
 * Contains a sequence of operations that can be executed, supplying a function
 * that allows executing them in a simulator. Allows adding operations and
 * converting them to prepare the circuit for distributed computing.
 * @tparam Time The time type used for operation timing.
 * @sa Circuit
 * @sa IOperation
 * @sa ISimulator
 */
template <typename Time = Types::time_type> class ComparableCircuit : public Circuit<Time>
{
  public:
    using BaseClass = Circuit<Time>;                    /**< The base class type. */
    using Operation = IOperation<Time>;                 /**< The operation type. */
    using OperationPtr = std::shared_ptr<Operation>;    /**< The shared pointer to
                                                           the operation type. */
    using OperationsVector = std::vector<OperationPtr>; /**< The vector of operations. */

    /**
     * @brief Construct a new ComparableCircuit object.
     *
     * Constructs a new ComparableCircuit object with the given operations.
     * @param ops The operations to add to the circuit.
     * @sa IOperation
     */
    ComparableCircuit(const OperationsVector &ops = {}) : BaseClass(ops)
    {
    }

    /**
     * @brief Construct a new ComparableCircuit object.
     *
     * Constructs a new ComparableCircuit object with the given Circuit.
     * @param circuit The circuit from where to add the operations to the
     * comparable circuit.
     * @sa Circuit
     */
    ComparableCircuit(const BaseClass &circ) : BaseClass(circ.GetOperations(), circ.GetGlobalPhase())
    {
    }

    /**
     * @brief Assignment operator
     *
     * Assigns the operations from the given circuit to this circuit.
     * @param circ The circuit from where to add the operations to this circuit.
     * @return A reference to this circuit.
     */
    ComparableCircuit &operator=(const BaseClass &circ)
    {
        BaseClass::SetOperations(circ.GetOperations());
        BaseClass::SetGlobalPhase(circ.GetGlobalPhase());

        return *this;
    }

    /**
     * @brief Comparison operator
     *
     * Compares two circuits for equality.
     * @param rhs The circuit to compare to.
     */
    bool operator==(const BaseClass &rhs) const
    {
        if (BaseClass::GetGlobalPhase() != rhs.GetGlobalPhase() || BaseClass::GetOperations().size() != rhs.GetOperations().size())
            return false;

        for (size_t i = 0; i < BaseClass::GetOperations().size(); ++i)
        {
            if (BaseClass::GetOperations()[i]->GetType() != rhs.GetOperations()[i]->GetType())
                return false;

            switch (BaseClass::GetOperations()[i]->GetType())
            {
            case OperationType::kGate:
                if (std::static_pointer_cast<IQuantumGate<Time>>(BaseClass::GetOperations()[i])->GetGateType() !=
                        std::static_pointer_cast<IQuantumGate<Time>>(rhs.GetOperations()[i])->GetGateType() ||
                    BaseClass::GetOperations()[i]->AffectedBits() != rhs.GetOperations()[i]->AffectedBits())
                    return false;
                if (approximateParamsCheck)
                {
                    const auto params1 = std::static_pointer_cast<IQuantumGate<Time>>(BaseClass::GetOperations()[i])->GetParams();
                    const auto params2 = std::static_pointer_cast<IQuantumGate<Time>>(rhs.GetOperations()[i])->GetParams();
                    if (params1.size() != params2.size())
                        return false;

                    for (size_t j = 0; j < params1.size(); ++j)
                        if (std::abs(params1[j] - params2[j]) > paramsEpsilon)
                            return false;
                }
                else if (std::static_pointer_cast<IQuantumGate<Time>>(BaseClass::GetOperations()[i])->GetParams() !=
                         std::static_pointer_cast<IQuantumGate<Time>>(rhs.GetOperations()[i])->GetParams())
                    return false;
                break;
            case OperationType::kMeasurement:
                if (BaseClass::GetOperations()[i]->AffectedQubits() != rhs.GetOperations()[i]->AffectedQubits() ||
                    BaseClass::GetOperations()[i]->AffectedBits() != rhs.GetOperations()[i]->AffectedBits())
                    return false;
                break;
            case OperationType::kRandomGen:
                if (BaseClass::GetOperations()[i]->AffectedBits() != rhs.GetOperations()[i]->AffectedBits())
                    return false;
                break;
            case OperationType::kConditionalGate:
            case OperationType::kConditionalMeasurement:
            case OperationType::kConditionalRandomGen: {
                // first, check the conditions
                const auto leftCondition = std::static_pointer_cast<IConditionalOperation<Time>>(BaseClass::GetOperations()[i])->GetCondition();
                const auto rightCondition = std::static_pointer_cast<IConditionalOperation<Time>>(rhs.GetOperations()[i])->GetCondition();
                if (leftCondition->GetBitsIndices() != rightCondition->GetBitsIndices())
                    return false;

                const auto leftEqCondition = std::static_pointer_cast<EqualCondition>(leftCondition);
                const auto rightEqCondition = std::static_pointer_cast<EqualCondition>(rightCondition);
                if (!leftEqCondition || !rightEqCondition)
                    return false;

                if (leftEqCondition->GetAllBits() != rightEqCondition->GetAllBits())
                    return false;

                // now check the operations
                const auto leftOp = std::static_pointer_cast<IConditionalOperation<Time>>(BaseClass::GetOperations()[i])->GetOperation();
                const auto rightOp = std::static_pointer_cast<IConditionalOperation<Time>>(rhs.GetOperations()[i])->GetOperation();

                ComparableCircuit<Time> leftCircuit;
                BaseClass rightCircuit;
                leftCircuit.SetApproximateParamsCheck(approximateParamsCheck);
                leftCircuit.AddOperation(leftOp);
                rightCircuit.AddOperation(rightOp);

                if (leftCircuit != rightCircuit)
                    return false;
            }
            break;
            case OperationType::kReset:
                if (BaseClass::GetOperations()[i]->AffectedQubits() != rhs.GetOperations()[i]->AffectedQubits() ||
                    std::static_pointer_cast<Reset<Time>>(BaseClass::GetOperations()[i])->GetResetTargets() !=
                        std::static_pointer_cast<Reset<Time>>(rhs.GetOperations()[i])->GetResetTargets())
                    return false;
                break;
            case OperationType::kQuantumChannel: {
                const auto left = std::static_pointer_cast<QuantumChannelOperation<Time>>(BaseClass::GetOperations()[i]);
                const auto right = std::static_pointer_cast<QuantumChannelOperation<Time>>(rhs.GetOperations()[i]);
                if (left->AffectedQubits() != right->AffectedQubits() ||
                    !left->GetChannel().IsApprox(right->GetChannel(), approximateParamsCheck ? paramsEpsilon : 0.0))
                    return false;
            }
            break;
            case OperationType::kDelay: {
                const auto left = std::static_pointer_cast<Circuits::Delay<Time>>(BaseClass::GetOperations()[i]);
                const auto right = std::static_pointer_cast<Circuits::Delay<Time>>(rhs.GetOperations()[i]);
                if (left->GetQubit() != right->GetQubit())
                    return false;
                if (approximateParamsCheck)
                {
                    if (std::abs(left->GetDuration() - right->GetDuration()) > paramsEpsilon)
                        return false;
                }
                else if (left->GetDuration() != right->GetDuration())
                {
                    return false;
                }
            }
            break;
            case OperationType::kNoOp:
                break;
            default:
                return false;
            }

            if (BaseClass::GetOperations()[i]->GetDelay() != rhs.GetOperations()[i]->GetDelay())
                return false;
        }

        return true;
    }

    /**
     * @brief Comparison operator
     *
     * Compares two circuits for inequality.
     * @param rhs The circuit to compare to.
     */
    bool operator!=(const BaseClass &rhs) const
    {
        return !(*this == rhs);
    }

    /**
     * @brief Sets whether to check approximate equality of gate parameters.
     *
     * Sets whether to check approximate equality of gate parameters.
     * @param check Whether to check approximate equality of gate parameters.
     */
    void SetApproximateParamsCheck(bool check)
    {
        approximateParamsCheck = check;
    }

    /**
     * @brief Gets whether to check approximate equality of gate parameters.
     *
     * Gets whether to check approximate equality of gate parameters.
     * @return Whether to check approximate equality of gate parameters.
     */
    bool GetApproximateParamsCheck() const
    {
        return approximateParamsCheck;
    }

    /**
     * @brief Sets the epsilon used for checking approximate equality of gate
     * parameters.
     *
     * Sets the epsilon used for checking approximate equality of gate parameters.
     * @param eps The epsilon used for checking approximate equality of gate
     * parameters.
     */
    void SetParamsEpsilon(double eps)
    {
        paramsEpsilon = eps;
    }

    /**
     * @brief Gets the epsilon used for checking approximate equality of gate
     * parameters.
     *
     * Gets the epsilon used for checking approximate equality of gate parameters.
     * @return The epsilon used for checking approximate equality of gate
     * parameters.
     */
    double GetParamsEpsilon() const
    {
        return paramsEpsilon;
    }

  private:
    bool approximateParamsCheck = false; /**< Whether to check approximate equality of gate parameters. */
    double paramsEpsilon = 1e-8;         /**< The epsilon used for checking approximate
                                            equality of gate parameters. */
};

} // namespace Circuits

#endif // !_CIRCUIT_H_
