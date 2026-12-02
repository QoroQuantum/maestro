/**
 * @file IncrementalEvolution.h
 * @ingroup execution
 * @brief Incremental step-by-step evolution on a persistent simulator.
 */
#pragma once

#include "../Circuit/Circuit.h"
#include "../Simulators/Fusion/CompletedPairs.h"

namespace MaestroExecution
{
/**
 * @ingroup execution
 * @brief Incremental evolution across repeated fragments; each observation sees
 * the state before terminal readout, and only classical bits read by later steps
 * cross a boundary.
 */
class IncrementalEvolution
{
    using Circuit = Circuits::Circuit<>;
    using CircuitPtr = std::shared_ptr<Circuit>;
    using Op = Circuit::OperationPtr;
    using Type = Circuits::OperationType;
    using Bits = std::unordered_set<size_t>;
    using Wires = std::unordered_set<Types::qubit_t>;
    using State = Circuits::OperationState;
    using Simulator = std::shared_ptr<Simulators::ISimulator>;

    using PairReleases = std::vector<std::pair<size_t, Types::qubit_t>>;

    static void Apply(const CircuitPtr &circuit, const Simulator &sim, State &state, size_t &maxBond, const PairReleases &completedPairs = {})
    {
        if (circuit->GetOperations().empty())
            return;
        if (sim->IsRoutingLookaheadEnabled())
        {
            if (!completedPairs.empty())
                sim->SetUpcomingGatesThroughFlush(circuit->GetOperations());
            else
                sim->SetUpcomingGates(circuit->GetOperations());
        }
        else if (!completedPairs.empty())
        {
            circuit->ExecuteWithFusionReleases(sim, state, &maxBond, completedPairs);
            return;
        }
        circuit->ExecutePhysicalOperations(sim, state, &maxBond);
    }

    struct Event
    {
        // Execute the body through this operation before the observation. At
        // the next boundary, replay only its classical writes and deferred readout.
        CircuitPtr body;
        std::shared_ptr<Circuits::ICondition> condition;
        CircuitPtr readout;
        std::vector<size_t> writes;
        PairReleases completedPairs;
    };

    struct Fragment
    {
        CircuitPtr body;
        std::vector<Event> events;
        CircuitPtr tail;
        PairReleases completedPairs;

        Fragment() = default;

        Fragment(const CircuitPtr &circuit, Bits neededAfter)
        {
            Bits localBits;
            Circuit::MeasurementMasks local, full;
            body = circuit->RemoveEndMeasurementsBefore(localBits, &local);
            if (neededAfter.empty())
                return;
            circuit->RemoveEndMeasurementsBefore(neededAfter, &full);
            if (local == full)
                return;

            // Keep the classical history of this fragment. For example, a
            // deferred conditional measurement must see its original predicate,
            // even when another operation overwrites that bit before observation.
            tail = std::make_shared<Circuit>();
            const auto &ops = circuit->GetOperations();
            for (size_t i = 0; i < ops.size(); ++i)
            {
                const auto &op = ops[i];
                const auto condition = op->IsConditional() ? std::static_pointer_cast<Circuits::IConditionalOperation<>>(op) : nullptr;
                const auto nested = condition ? condition->GetOperation() : op;
                if (!nested || (condition && !condition->GetCondition()))
                    continue;
                const bool measurement = op->GetType() == Type::kMeasurement || op->GetType() == Type::kConditionalMeasurement;
                const auto retained = measurement ? Circuit::SelectMeasurementPairs(op, local[i]) : op;
                if (retained)
                    tail->AddOperation(retained);

                Event event{tail, condition ? condition->GetCondition() : nullptr, nullptr, {}, {}};
                if (measurement)
                {
                    auto deferred = full[i];
                    for (size_t j = 0; j < deferred.size(); ++j)
                        deferred[j] = deferred[j] && !local[i][j];
                    if (const auto read = Circuit::SelectMeasurementPairs(nested, deferred))
                        event.readout = std::make_shared<Circuit>(Circuit::OperationsVector{read});

                    // A grouped measurement may write a destination more than
                    // once. Its last retained pair supplies the final value.
                    const auto &bits = std::static_pointer_cast<Circuits::MeasurementOperation<>>(nested)->GetBitsIndices();
                    Bits seen;
                    for (size_t j = full[i].size(); j-- > 0;)
                        if (full[i][j] && seen.insert(bits[j]).second && local[i][j])
                            event.writes.push_back(bits[j]);
                }
                else
                    event.writes = nested->AffectedBits();
                if (event.readout || !event.writes.empty())
                {
                    events.emplace_back(std::move(event));
                    tail = std::make_shared<Circuit>();
                }
            }
        }

        void PrepareReleases(bool enabled, bool swapRelabels)
        {
            // Each event body and the tail already end in a flush. A deferred
            // measurement keeps its original position between those bodies.
            const auto plan = [&](const CircuitPtr &part) {
                return enabled ? Simulators::CompletedPairReleases(part->GetOperations(), swapRelabels) : PairReleases{};
            };
            completedPairs = plan(events.empty() ? body : tail);
            for (auto &event : events)
                event.completedPairs = plan(event.body);
        }
    };

  public:
    IncrementalEvolution(const CircuitPtr &initial, const CircuitPtr &step, size_t repetitions) : repetitions_(repetitions)
    {
        const auto initialCircuit = initial->HasCompositeOperations() ? initial->InlinedComposites() : initial;
        const auto stepCircuit = step->HasCompositeOperations() ? step->InlinedComposites() : step;
        classicalBits_ = std::max(initialCircuit->GetMaxCbitIndex(), stepCircuit->GetMaxCbitIndex()) + 1;
        // Compute the bits a step can consume before overwriting them. Using
        // the fixed point makes every observation independent of future requests;
        // only classical dependencies flow across fragment boundaries.
        Bits needed;
        for (;;)
        {
            const auto previous = needed;
            stepCircuit->RemoveEndMeasurementsBefore(needed);
            if (needed == previous)
                break;
        }
        initial_ = Fragment(initialCircuit, needed);
        step_ = Fragment(stepCircuit, needed);
    }

    void Start(const Simulator &sim, State &state, size_t &maxBond)
    {
        // Local routing reuses the release positions. Lookahead skips the
        // last-use scan on every repetition of a fragment with no releases.
        const bool chainFusion = Simulators::UsesTwoSiteChainFusion(*sim);
        const bool swapRelabels = chainFusion && sim->SwapGatesRelabelQubits();
        initial_.PrepareReleases(chainFusion, swapRelabels);
        if (repetitions_)
            step_.PrepareReleases(chainFusion, swapRelabels);
        Prepare(initial_, sim, state, maxBond);
    }

    void Step(size_t index, const Simulator &sim, State &state, size_t &maxBond)
    {
        // Delaying readout until entry also preserves the step-zero observation.
        const auto &previous = index == 0 ? initial_ : step_;
        if (!previous.events.empty())
        {
            size_t pos = 0;
            for (const auto &event : previous.events)
            {
                if (!event.condition || event.condition->IsConditionMet(boundary_))
                {
                    if (event.readout)
                        Apply(event.readout, sim, boundary_, maxBond);
                    for (size_t j = 0; j < event.writes.size(); ++j)
                        boundary_.SetBit(event.writes[j], writes_[pos + j]);
                }
                pos += event.writes.size();
            }
            state = boundary_;
        }
        Prepare(step_, sim, state, maxBond);
    }

    void Advance(size_t first, size_t end, const Simulator &sim, State &state, size_t &maxBond)
    {
        if (first == end)
            return;
        // Between observations the backend configuration is fixed. For an
        // ordinary local step, repeat just the circuit's original gate loop.
        if (step_.events.empty() && (first != 0 || initial_.events.empty()) && step_.completedPairs.empty() && !sim->IsRoutingLookaheadEnabled())
        {
            if (!step_.body->GetOperations().empty())
                for (size_t i = first; i < end; ++i)
                    step_.body->ExecutePhysicalOperations(sim, state, &maxBond);
            return;
        }
        for (size_t i = first; i < end; ++i)
            Step(i, sim, state, maxBond);
    }

    bool IsStochastic(bool exactChannels) const
    {
        Wires touched;
        State zeros(classicalBits_);
        // Until a measurement or a random source runs, every predicate reads
        // the initially zero classical register.
        const auto draws = [&](const Fragment &fragment, bool includeReadout) {
            for (const auto &op : fragment.body->GetOperations())
            {
                const auto conditional = op->IsConditional() ? std::static_pointer_cast<Circuits::IConditionalOperation<>>(op) : nullptr;
                if (conditional && (!conditional->GetCondition() || !conditional->GetCondition()->IsConditionMet(zeros)))
                    continue;
                const auto nested = conditional ? conditional->GetOperation() : op;
                if (!nested)
                    continue;
                const auto type = nested->GetType();
                if (type == Type::kDelay || type == Type::kNoOp)
                    continue;
                if (type == Type::kMeasurement || type == Type::kRandomGen || (!exactChannels && Circuit::IsDrawnChannel(nested, Circuit::ChannelDraws::kAll)))
                    return true;
                for (auto q : nested->AffectedQubits())
                {
                    if (type == Type::kReset)
                    {
                        if (touched.erase(q) && !exactChannels)
                            return true;
                    }
                    else
                        touched.insert(q);
                }
            }
            if (includeReadout)
                for (const auto &event : fragment.events)
                    if (event.readout && (!event.condition || event.condition->IsConditionMet(zeros)))
                        return true;
            return false;
        };
        return draws(initial_, repetitions_ != 0) || (repetitions_ && draws(step_, repetitions_ > 1)) || (repetitions_ > 1 && draws(step_, false));
    }

  private:
    void Prepare(const Fragment &fragment, const Simulator &sim, State &state, size_t &maxBond)
    {
        if (fragment.events.empty())
        {
            Apply(fragment.body, sim, state, maxBond, fragment.completedPairs);
            return;
        }
        boundary_ = state;
        writes_.clear();
        for (const auto &event : fragment.events)
        {
            Apply(event.body, sim, state, maxBond, event.completedPairs);
            for (const auto bit : event.writes)
                writes_.push_back(state.GetBit(bit));
        }
        Apply(fragment.tail, sim, state, maxBond, fragment.completedPairs);
    }

    size_t repetitions_;
    size_t classicalBits_;
    Fragment initial_, step_;
    State boundary_;
    std::vector<bool> writes_;
};
} // namespace MaestroExecution
