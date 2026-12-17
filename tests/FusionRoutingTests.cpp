#include "Simulators/Core/Factory.h"
#define INCLUDED_BY_FACTORY
#include "Execution/IncrementalEvolution.h"
#include "Network/SimpleDisconnectedNetwork.h"
#include "Simulators/Fusion/FusionSimulator.h"
#include "Simulators/Gpu/GpuMPOSimulator.h"
#include "Simulators/Gpu/GpuMPSSimulator.h"
#include "Simulators/QCSim/QCSimMPOSimulator.h"
#include "Simulators/QCSim/QCSimMPSSimulator.h"
#include "Simulators/QCSim/QCSimStatevectorSimulator.h"
#include <iostream>
#include <numeric>
#include <tuple>

using namespace Simulators;
using Op = std::shared_ptr<Circuits::IOperation<>>;
using CF = Circuits::CircuitFactory<>;
using Kind = Circuits::QuantumGateType;

static void Check(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

struct RecordingStats
{
    virtual ~RecordingStats() = default;
    virtual void SetNotificationsForTest(bool enabled) = 0;
    size_t installs = 0, copied = 0, callbacks = 0, flushes = 0;
    std::vector<Op> installed;
};

template <class Backend> struct RecordingImmediate : Backend, RecordingStats
{
    void SetNotificationsForTest(bool enabled) override
    {
        if (enabled)
            this->Notify();
        else
            this->DontNotify();
    }

    RecordingImmediate()
    {
        if constexpr (std::is_base_of_v<Private::QCSimTensorChainSimulator, Backend>)
        {
            auto original = this->meetingPositionCallback;
            this->meetingPositionCallback = [this, original](const auto &bonds) {
                ++callbacks;
                return original(bonds);
            };
        }
    }

    void SetUpcomingGates(const std::vector<Op> &operations) override
    {
        ++installs;
        copied += operations.size();
        installed = operations;
        Backend::SetUpcomingGates(operations);
    }

    void Flush() override
    {
        ++flushes;
    }

  protected:
#ifdef __linux__
    using GpuMeetingPositionCallback = int64_t (*)(void *, const int64_t *);

    GpuMeetingPositionCallback GetMeetingPositionCallback() const
    {
        return &RecordGpuMeetingPosition;
    }

    static int64_t RecordGpuMeetingPosition(void *context, const int64_t *bonds) noexcept
    {
        auto *self = static_cast<RecordingImmediate *>(static_cast<Private::GpuTensorChainSimulator *>(context));
        ++self->callbacks;
        return Backend::FindBestMeetingPosition(context, bonds);
    }
#endif
};

static std::shared_ptr<ISimulator> MakeRecording(const char *method, bool gpu = false)
{
#ifdef __linux__
    if (gpu)
    {
        if (std::string(method) == "matrix_product_state")
            return std::make_shared<RecordingImmediate<Private::GpuMPSSimulator>>();
        return std::make_shared<RecordingImmediate<Private::GpuMPOSimulator>>();
    }
#endif
    if (std::string(method) == "statevector")
        return std::make_shared<RecordingImmediate<Private::QCSimStatevectorSimulator>>();
    if (std::string(method) == "matrix_product_state")
        return std::make_shared<RecordingImmediate<Private::QCSimMPSSimulator>>();
    return std::make_shared<RecordingImmediate<Private::QCSimMPOSimulator>>();
}

static RecordingStats &Stats(const std::shared_ptr<ISimulator> &sim)
{
    return dynamic_cast<RecordingStats &>(*sim);
}

struct RecordingState : Private::FusionState
{
    explicit RecordingState(std::shared_ptr<ISimulator> raw) : FusionState(std::move(raw))
    {
    }

    unsigned GetGateFusionMaxQubits() const override
    {
        return 2;
    }
};

struct RecordingSimulator : Private::FusionSimulator<RecordingState>
{
    using FusionSimulator::FusionSimulator;

    std::unique_ptr<ISimulator> Clone() override
    {
        throw std::logic_error("Recording simulator is not cloned");
    }
};

struct Observer : ISimulatorObserver
{
    size_t calls = 0;

    void Update(const Types::qubits_vector &) override
    {
        ++calls;
    }
};

struct PairObserver : ISimulatorObserver
{
    std::vector<Types::qubits_vector> pairs;

    void Update(const Types::qubits_vector &targets) override
    {
        pairs.push_back(targets);
        std::sort(pairs.back().begin(), pairs.back().end());
    }
};

static void RetryChannelFlush()
{
    struct ChannelFailure
    {
    };

    struct FailSecondChannel : Private::QCSimMPOSimulator
    {
        size_t submissions = 0;
        Types::qubit_t firstTarget = 0;

        void ApplySuperoperator(const Types::qubits_vector &targets, const Eigen::MatrixXcd &superoperator) override
        {
            ++submissions;
            if (submissions == 1)
                firstTarget = targets.front();
            if (submissions == 2)
                throw ChannelFailure{};
            QCSimMPOSimulator::ApplySuperoperator(targets, superoperator);
        }
    };

    auto raw = std::make_shared<FailSecondChannel>();
    RecordingSimulator sim(raw);
    sim.Configure("gate_fusion", "true");
    sim.SetMultithreading(false);
    sim.AllocateQubits(3);
    sim.Initialize();
    const auto flip = QuantumChannel::BitFlip(1.);
    for (Types::qubit_t q = 0; q < 3; ++q)
        sim.ApplyQuantumChannel({q}, flip);

    try
    {
        sim.FlushPendingGates();
        throw std::runtime_error("expected the second channel submission to fail");
    }
    catch (const ChannelFailure &)
    {
    }
    Check(std::abs(raw->Probability(1ULL << raw->firstTarget) - 1.) < 1e-10, "the failed channel flush did not apply exactly its first channel");
    sim.FlushPendingGates();
    Check(std::abs(raw->Probability(7) - 1.) < 1e-10, "retrying a channel flush replayed its accepted prefix or lost its pending suffix");
}

static void BoundaryPlanning()
{
    for (bool fusion : {false, true})
        for (const char *method : {"statevector", "matrix_product_state", "matrix_product_operator"})
            for (int n : {50, 100})
            {
                auto raw = MakeRecording(method);
                RecordingSimulator sim(raw);
                sim.Configure("method", method);
                sim.Configure("gate_fusion", fusion ? "true" : "false");
                sim.SetMultithreading(false);
                sim.AllocateQubits(4);
                sim.Initialize();
                sim.SetLookaheadDepth(2);
                std::vector<Op> operations;
                for (int i = 0; i < n; ++i)
                {
                    operations.push_back(CF::CreateGate(Kind::kCXGateType, 0, 3));
                    operations.push_back(CF::CreateMeasurement({{0, 0}}));
                    operations.push_back(CF::CreateDelay(1));
                }
                auto observer = std::make_shared<Observer>();
                raw->RegisterObserver(observer);
                sim.SetUpcomingGates(operations);
                const auto installs = Stats(raw).installs, copies = Stats(raw).copied;
                for (int i = 0; i < n; ++i)
                {
                    sim.ApplyCX(0, 3);
                    sim.Measure({0});
                    const auto flushes = Stats(raw).flushes;
                    sim.IncrementGatesCounter(); // delay/classical boundary
                    Check(Stats(raw).flushes == flushes, "moving the gate counter synchronized the backend");
                }
                Check(Stats(raw).installs == installs && Stats(raw).copied == copies, "ordinary boundaries reinstalled the prepared operation list");
                Check(observer->calls >= size_t(n), "preparation removed backend observer");
                Check(sim.GetGatesCounter() == 3 * n, "source counter lost boundaries");
                if (sim.IsRoutingLookaheadEnabled())
                    Check(Stats(raw).callbacks > 0, "lookahead was enabled but never called");
                if (std::string(method) == "statevector" && fusion)
                    Check(Stats(raw).installs == 0, "statevector unnecessarily prepared routing");
            }
}

static void CompletedPairRouting(bool mpo, bool gpu = false, bool doublePrecision = true)
{
    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1), right = CF::CreateGate(Kind::kCXGateType, 3, 5);
    const auto enter = CF::CreateGate(Kind::kCXGateType, 1, 2), evict = CF::CreateGate(Kind::kCXGateType, 3, 4);
    Check(CompletedPairReleases({left, right, left, right}, true).empty(), "disjoint fixed partners acquired a release schedule");
    Check(CompletedPairReleases({enter, left, right}, true).empty(), "the final disjoint layer acquired a release schedule");
    const std::vector<Op> interleaved{enter, left, left, right, CF::CreateGate(Kind::kSGateType, 1), evict, CF::CreateGate(Kind::kRzGateType, 0, 0, 0, .13)};
    Check(CompletedPairReleases(interleaved, true) == std::vector<std::pair<size_t, Types::qubit_t>>{{4, 0}},
          "a one-site tail after a disjoint eviction delayed the completed branch");
    Check(CompletedPairReleases({enter, left, right, evict}, true).empty(), "a single two-site gate was mistaken for a repeated branch interaction");

    using Circuit = Circuits::Circuit<>;
    const auto step = std::make_shared<Circuit>(
        std::vector<Op>{CF::CreateGate(Kind::kHadamardGateType, 3), CF::CreateGate(Kind::kHadamardGateType, 0), enter, CF::CreateGate(Kind::kCXGateType, 0, 1),
                        CF::CreateGate(Kind::kCXGateType, 3, 5), CF::CreateGate(Kind::kRyGateType, 0, 0, 0, .3), CF::CreateGate(Kind::kCXGateType, 0, 1),
                        CF::CreateGate(Kind::kSGateType, 1), CF::CreateGate(Kind::kCXGateType, 3, 4), CF::CreateGate(Kind::kCXGateType, 4, 5)});
    const std::vector<Types::qubits_vector> pairs{{1, 2}, {0, 1}, {3, 5}, {3, 4}, {4, 5}};
    for (int depth : {0, 2})
    {
        auto raw = MakeRecording(mpo ? "matrix_product_operator" : "matrix_product_state", gpu);
        auto sim = std::make_shared<RecordingSimulator>(raw);
        auto reference = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, mpo ? SimulationType::kDensityMatrix : SimulationType::kStatevector);
        reference->Configure("gate_fusion", "false");
        Check(sim->GetConfiguration(RoutingConfig::kFusionBranchRelease) == "false" && !sim->GetExplicitConfigMap().count(RoutingConfig::kFusionBranchRelease),
              "the default adapter opted into branch release");
        sim->Configure(RoutingConfig::kFusionBranchRelease, "true");
        Check(sim->GetExplicitConfigMap().at(RoutingConfig::kFusionBranchRelease) == "true", "worker configuration lost the explicit branch option");
        sim->Configure("mps_routing_strategy", "legacy");
        if (gpu)
            sim->Configure("use_double_precision", doublePrecision ? "true" : "false");
        if (mpo)
        {
            sim->Configure("matrix_product_operator_truncation_threshold", "0");
            sim->Configure("matrix_product_operator_max_bond_dimension", "64");
        }
        for (const auto &s : std::vector<std::shared_ptr<ISimulator>>{sim, reference})
        {
            s->AllocateQubits(6);
            s->Initialize();
            if (mpo)
            {
                // Prepare a correlated 70/30 mixture before the gate-only layers.
                s->ApplyQuantumChannel({0}, QuantumChannel::BitFlip(.3));
                s->ApplyCX(0, 3);
                s->ApplyCX(0, 5);
                s->Flush();
            }
        }
        const auto tolerance = doublePrecision ? 1e-10 : 1e-5;
        const auto checkState = [&] {
            if (mpo)
                Check((sim->GetDensityMatrix(false) - reference->PartialTrace({0, 1, 2, 3, 4, 5})).norm() < tolerance,
                      "completed-pair routing changed the mixed density matrix");
            else
                for (size_t i = 0; i < 64; ++i)
                    Check(std::abs(sim->Amplitude(i) - reference->Amplitude(i)) < tolerance, "completed-pair routing changed a state amplitude");
        };
        sim->SetLookaheadDepth(depth);
        auto observer = std::make_shared<PairObserver>();
        raw->RegisterObserver(observer);
        Stats(raw).SetNotificationsForTest(true);
        MaestroExecution::IncrementalEvolution evolution(std::make_shared<Circuit>(), step, 2);
        Circuits::OperationState state(6);
        size_t peak = 0;
        evolution.Start(sim, state, peak);
        for (size_t layer = 0; layer < 2; ++layer)
        {
            observer->pairs.clear();
            evolution.Step(layer, sim, state, peak);
            Check(observer->pairs == pairs, "a disjoint interaction split or overtook a completed pair");
            if (depth)
            {
                std::vector<Types::qubits_vector> planned;
                for (const auto &op : Stats(raw).installed)
                    planned.push_back(op->AffectedQubits());
                Check(planned == pairs, "lookahead lost the executed fusion order");
            }
            step->ExecutePhysicalOperations(reference, state);
            checkState();
        }
        if (mpo && sim->SupportsSuperoperators())
        {
            // The late damping channel can still absorb the gates on (0,1).
            // Other pairs route first; releasing (0,1) early would add a sixth update.
            const auto noisy = CF::CreateCircuit(step->GetOperations());
            noisy->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{0}, QuantumChannel::AmplitudeDamping(.35)));
            MaestroExecution::IncrementalEvolution evolutionWithChannel(std::make_shared<Circuit>(), noisy, 1);
            evolutionWithChannel.Start(sim, state, peak);
            observer->pairs.clear();
            const auto before = sim->GetGateFusionStatistics().backendGates;
            evolutionWithChannel.Step(0, sim, state, peak);
            Check(sim->GetGateFusionStatistics().backendGates == before + 5 &&
                      observer->pairs == std::vector<Types::qubits_vector>{{1, 2}, {3, 5}, {3, 4}, {4, 5}, {0, 1}},
                  "MPO released a pair that should fuse with a later channel");
            noisy->ExecutePhysicalOperations(reference, state);
            checkState();
        }
        // A caller can supply a window and then take a different path. Its
        // release positions must not split a repeatedly revisited pair.
        sim->SetUpcomingGatesThroughFlush(step->GetOperations());
        observer->pairs.clear();
        for (size_t i = 0; i <= step->GetOperations().size(); ++i)
            sim->ApplyCX(0, 1);
        sim->Flush();
        Check(observer->pairs == std::vector<Types::qubits_vector>{{0, 1}}, "stale release positions split a pair after a window mismatch");

        // A lookahead hint may end before the next gate on (0,1).
        sim->SetUpcomingGates({enter, left, left, right, evict});
        observer->pairs.clear();
        sim->ApplyCX(1, 2);
        sim->ApplyCX(0, 1);
        sim->ApplyCX(0, 1);
        sim->ApplyCX(3, 5);
        sim->ApplyCX(3, 4);
        sim->ApplyCZ(0, 1);
        sim->Flush();
        Check(observer->pairs.size() == 4 && std::count(observer->pairs.begin(), observer->pairs.end(), Types::qubits_vector{0, 1}) == 1,
              "a partial lookahead hint split a pair that continued beyond the hint");
    }
}

// A single window can contain several sweeps. Late one-site gates, boundaries and
// channel-induced changes to the routing plan must not delay the next branch again.
static void GroupedBranchRouting()
{
    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1), right = CF::CreateGate(Kind::kCXGateType, 3, 4);
    const std::vector<Op> layer{CF::CreateGate(Kind::kCXGateType, 1, 2),
                                left,
                                CF::CreateGate(Kind::kRyGateType, 0, 0, 0, .35),
                                left,
                                right,
                                CF::CreateGate(Kind::kSGateType, 1),
                                CF::CreateGate(Kind::kCXGateType, 3, 5),
                                CF::CreateGate(Kind::kRzGateType, 0, 0, 0, .23)};
    const Op channel = std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{2}, QuantumChannel::AmplitudeDamping(.2));
    const auto measurement = std::static_pointer_cast<Circuits::MeasurementOperation<>>(CF::CreateMeasurement({{6, 0}, {6, 1}}));
    const Op read = CF::CreateConditionalMeasurement(measurement, CF::CreateEqualCondition({0}, {false}));
    for (const Op &boundary : std::vector<Op>{nullptr, CF::CreateNoOp(), CF::CreateReset({2}), CF::CreateGate(Kind::kCCXGateType, 2, 5, 6), channel, read})
    {
        auto ops = layer;
        if (boundary)
            ops.push_back(boundary);
        ops.insert(ops.end(), layer.begin(), layer.end());
        const auto releases = CompletedPairReleases(ops, true);
        Check(releases.size() == 2 && releases[0].first == 5 && releases[1].first >= layer.size(), "a grouped branch lost its completion at a boundary");
        for (int depth : {0, 2})
        {
            auto raw = MakeRecording("matrix_product_operator");
            auto sim = std::make_shared<RecordingSimulator>(raw);
            sim->AllocateQubits(7);
            sim->Initialize();
            sim->SetLookaheadDepth(depth);
            auto observer = std::make_shared<PairObserver>();
            raw->RegisterObserver(observer);
            Stats(raw).SetNotificationsForTest(true);
            const auto run = [&] {
                observer->pairs.clear();
                Circuits::OperationState state(7);
                CF::CreateCircuit(ops)->ExecutePhysicalOperations(sim, state);
                std::vector<Types::qubits_vector> selected;
                for (const auto &pair : observer->pairs)
                    if (pair == Types::qubits_vector{0, 1} || pair == Types::qubits_vector{3, 4})
                        selected.push_back(pair);
                return selected;
            };
            if (!boundary || boundary == read)
            {
                const std::vector<Types::qubits_vector> ordinary{{3, 4}, {0, 1}, {3, 4}, {0, 1}};
                sim->SetUpcomingGatesThroughFlush(ops);
                Check(run() == ordinary, "the default changed grouped routing on an eligible branch");
                if (boundary == read && depth)
                    Check(Stats(raw).installed.empty(), "default lookahead stayed installed after a conditional readout");
                sim->Configure(RoutingConfig::kFusionBranchRelease, "true");
                sim->SetUpcomingGatesThroughFlush(ops);
                sim->Configure(RoutingConfig::kFusionBranchRelease, "false");
                Check(run() == ordinary, "disabling branch release retained an installed schedule");
            }
            sim->Configure(RoutingConfig::kFusionBranchRelease, "true");
            sim->SetUpcomingGatesThroughFlush(ops);
            Check(run() == std::vector<Types::qubits_vector>{{0, 1}, {3, 4}, {0, 1}, {3, 4}}, "disjoint routing overtook an opted-in grouped branch");
            if (boundary == read)
            {
                auto suffix = layer;
                suffix.insert(suffix.begin(), read);
                sim->SetUpcomingGatesThroughFlush(suffix);
                sim->Measure({5}); // The conditional measurement reads qubit 6.
                observer->pairs.clear();
                Circuits::OperationState state(7);
                CF::CreateCircuit(layer)->ExecutePhysicalOperations(sim, state);
                const auto early = std::find(observer->pairs.begin(), observer->pairs.end(), Types::qubits_vector{0, 1});
                const auto other = std::find(observer->pairs.begin(), observer->pairs.end(), Types::qubits_vector{3, 4});
                Check(other < early && early != observer->pairs.end(), "a mismatching conditional measurement retained its release schedule");
            }
        }
    }

    // One random-looking terminal pair, or a leaf coupled to a hub, is insufficient
    // evidence of a chain sweep. Neither should alter the native routing order.
    auto hub = layer;
    hub.insert(hub.begin(), CF::CreateGate(Kind::kCXGateType, 1, 6));
    Check(CompletedPairReleases(hub, true).empty(), "a high-degree hub was mistaken for a branch sweep");
    auto isolated = layer;
    isolated.erase(isolated.begin());
    Check(CompletedPairReleases(isolated, true).empty(), "an isolated pair was mistaken for a branch sweep");
}

// Every interaction is already adjacent in the initial map. Holding (0,1) lets both
// closing rotations join it, while early release needs two additional one-site updates.
static void AdjacentBranchUpdates()
{
    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1);
    const auto layer = CF::CreateCircuit({CF::CreateGate(Kind::kCXGateType, 1, 2), left, CF::CreateGate(Kind::kRyGateType, 1, 0, 0, .43), left,
                                          CF::CreateGate(Kind::kCXGateType, 3, 4), CF::CreateGate(Kind::kCXGateType, 4, 5),
                                          CF::CreateGate(Kind::kRzGateType, 0, 0, 0, .37), CF::CreateGate(Kind::kRyGateType, 1, 0, 0, .27)});
    const std::vector<Types::qubits_vector> ordinary{{1, 2}, {3, 4}, {0, 1}, {4, 5}};
    const std::vector<Types::qubits_vector> early{{1, 2}, {0, 1}, {3, 4}, {4, 5}, {0}, {1}};
    for (const char *setting : std::vector<const char *>{nullptr, "false", "true"})
    {
        auto raw = MakeRecording("matrix_product_state");
        auto sim = std::make_shared<RecordingSimulator>(raw);
        if (setting)
            sim->Configure(RoutingConfig::kFusionBranchRelease, setting);
        sim->AllocateQubits(6);
        sim->Initialize();
        sim->SetLookaheadDepth(0);
        auto observer = std::make_shared<PairObserver>();
        raw->RegisterObserver(observer);
        Stats(raw).SetNotificationsForTest(true);
        MaestroExecution::IncrementalEvolution evolution(CF::CreateCircuit(), layer, 1);
        Circuits::OperationState state(6);
        size_t peak = 0;
        evolution.Start(sim, state, peak);
        evolution.Step(0, sim, state, peak);
        const auto &expected = setting && std::string(setting) == "true" ? early : ordinary;
        Check(sim->GetGateFusionStatistics().backendGates == expected.size() && observer->pairs == expected,
              "an already-adjacent branch changed its expected backend work");
    }
}

static void CompletedPairRoutingSnapshots()
{
    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1);
    const std::vector<Op> ops{CF::CreateGate(Kind::kHadamardGateType, 5), CF::CreateGate(Kind::kCXGateType, 1, 2), left, left,
                              CF::CreateGate(Kind::kCXGateType, 3, 4),    CF::CreateGate(Kind::kCXGateType, 3, 5)};
    for (bool enabledAtSave : {false, true})
        for (const bool matches : {false, true})
        {
            auto sim = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, SimulationType::kMatrixProductState);
            sim->AllocateQubits(6);
            sim->Initialize();
            sim->SetLookaheadDepth(0);
            if (enabledAtSave)
                sim->Configure(RoutingConfig::kFusionBranchRelease, "1");
            sim->SetUpcomingGatesThroughFlush(ops);
            if (matches)
                sim->ApplyH(5);
            else
                sim->ApplyX(5);
            sim->SaveState();
            auto copy = sim->Clone();
            Check(copy->GetConfiguration(RoutingConfig::kFusionBranchRelease) == (enabledAtSave ? "true" : "false"),
                  "cloning changed the branch-release setting");
            if (!enabledAtSave)
            {
                // Enabling after a source was consumed cannot validate the previous stream.
                sim->Configure(RoutingConfig::kFusionBranchRelease, "true");
                copy->Configure(RoutingConfig::kFusionBranchRelease, "true");
            }

            const auto checkSuffix = [&](ISimulator &target) {
                target.ApplyCX(1, 2);
                target.ApplyCX(0, 1);
                const auto before = target.GetGateFusionStatistics().backendGates;
                target.ApplyCX(0, 1);
                Check(target.GetGateFusionStatistics().backendGates == before + (enabledAtSave && matches ? 1 : 0),
                      "a clone or restore lost the validity of the completed-pair schedule");
                target.ApplyCX(3, 4);
                target.ApplyCX(3, 5);
                target.Flush();
            };
            checkSuffix(*sim);
            checkSuffix(*copy);
            // Replace the current window before restoring its saved predecessor.
            if (matches)
                sim->SetUpcomingGates({});
            else
                sim->SetUpcomingGatesThroughFlush(ops);
            sim->RestoreState();
            checkSuffix(*sim);
        }
}

static void LocalFusionPairPlacement(bool gpu = false)
{
    struct Probe : RecordingImmediate<Private::QCSimMPSSimulator>, ILocalFusionPairPolicy
    {
        bool allowRelease = true;
        mutable size_t queries = 0;

        bool ShouldReleaseLocalFusionPair(Types::qubit_t first, Types::qubit_t second) const override
        {
            Check(first == 0 && second == 1, "local policy received the wrong pending pair");
            ++queries;
            return allowRelease;
        }
    };

    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1);
    const auto step = CF::CreateCircuit({CF::CreateGate(Kind::kCXGateType, 1, 2), left, left, CF::CreateGate(Kind::kCXGateType, 3, 4),
                                         CF::CreateGate(Kind::kSGateType, 1), CF::CreateGate(Kind::kCXGateType, 3, 5)});
    const std::vector<Types::qubits_vector> released{{1, 2}, {0, 1}, {3, 4}, {3, 5}}, deferred{{1, 2}, {3, 4}, {0, 1}, {3, 5}};
    for (bool incremental : {false, true})
        for (int depth : {0, 2})
            for (int swaps : {0, 1, 4})
            {
                const bool allowRelease = swaps <= 1;
                auto probe = gpu ? nullptr : std::make_shared<Probe>();
                auto raw = gpu ? MakeRecording("matrix_product_state", true) : std::static_pointer_cast<ISimulator>(probe);
                auto sim = std::make_shared<RecordingSimulator>(raw);
                sim->Configure(RoutingConfig::kFusionBranchRelease, "true");
                sim->AllocateQubits(6);
                sim->Initialize();
                sim->SetLookaheadDepth(depth);
                if (probe)
                    probe->allowRelease = allowRelease;
                else if (swaps == 1)
                    sim->SetInitialQubitsMap({0, 2, 3, 1, 4, 5});
                else if (swaps == 4)
                    sim->SetInitialQubitsMap({0, 5, 4, 3, 2, 1}); // Logical neighbors (0,1) start at opposite ends.
                auto observer = std::make_shared<PairObserver>();
                raw->RegisterObserver(observer);
                Stats(raw).SetNotificationsForTest(true);
                sim->FlushCompletedFusionPair(0); // Nothing to query before the first block exists.
                Circuits::OperationState state(6);
                if (incremental)
                {
                    MaestroExecution::IncrementalEvolution evolution(CF::CreateCircuit(), step, 1);
                    size_t peak = 0;
                    evolution.Start(sim, state, peak);
                    evolution.Step(0, sim, state, peak);
                }
                else
                {
                    sim->SetUpcomingGatesThroughFlush(step->GetOperations());
                    step->ExecutePhysicalOperations(sim, state);
                }
                Check(observer->pairs == (depth || allowRelease ? released : deferred), "completed-pair order did not follow its routing policy");
                if (probe)
                    Check(probe->queries == (depth ? 0u : 1u), "local placement was queried outside the one unplanned completion");
                if (depth)
                {
                    std::vector<Types::qubits_vector> planned;
                    for (const auto &op : Stats(raw).installed)
                        planned.push_back(op->AffectedQubits());
                    Check(planned == observer->pairs, "the local policy changed an installed routing plan");
                }
            }
}

static void FusionWindowCapabilityFallback()
{
    struct StrictBackend : RecordingImmediate<Private::QCSimMPSSimulator>
    {
        unsigned GetGateFusionMaxQubits() const override
        {
            return 2;
        }

        bool IsGateFusionEnabled() const override
        {
            return true;
        }

        std::string GetConfiguration(const char *key) const override
        {
            if (std::string(key) == RoutingConfig::kFusionBranchRelease)
                throw std::invalid_argument("Unknown configuration key");
            return QCSimMPSSimulator::GetConfiguration(key);
        }
    };

    auto raw = std::make_shared<StrictBackend>();
    Check(!UsesTwoSiteChainFusion(*raw), "a backend without the optional window capability entered branch routing");
    const std::vector<Op> ops{CF::CreateGate(Kind::kCXGateType, 0, 1)};
    raw->SetUpcomingGatesThroughFlush(ops);
    raw->FlushCompletedFusionPair(0);
    Check(Stats(raw).installs == 1 && Stats(raw).installed == ops, "a backend without the fusion capability lost its ordinary routing window");
}

// The shared prefix follows wire and classical dependencies at every chain
// setting. Disjoint gates can run once even after a draw on an entangled wire.
static void ChainPrefixDependencies()
{
    for (const auto method : {SimulationType::kMatrixProductState, SimulationType::kMatrixProductOperator})
    {
        auto sim = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, method);
        sim->AllocateQubits(6);
        for (const char *cutoff : {"1e-10", "0.4"})
        {
            const bool mpo = method == SimulationType::kMatrixProductOperator;
            sim->Configure(mpo ? "matrix_product_operator_max_bond_dimension" : "matrix_product_state_max_bond_dimension", "2");
            sim->Configure(mpo ? "matrix_product_operator_truncation_threshold" : "matrix_product_state_truncation_threshold", cutoff);
            const auto policy = sim->GetShotPrefixPolicy();
            const auto h = CF::CreateGate(Kind::kHadamardGateType, 0), bell = CF::CreateGate(Kind::kCXGateType, 0, 1);
            const auto independent = CF::CreateGate(Kind::kCXGateType, 1, 2), reuse = CF::CreateGate(Kind::kXGateType, 0);
            const auto read = CF::CreateMeasurement({{0, 0}});
            const auto feedback = CF::CreateConditionalGate(CF::CreateGate(Kind::kXGateType, 3), CF::CreateEqualCondition({0}, {true}));
            Circuits::OperationState state;
            const auto measurement = CF::CreateCircuit({h, bell, read, independent, reuse, feedback});
            // PlanNonMeasurements omits its leading shared operations. The
            // returned mask begins with the first operation deferred to a shot.
            Check(measurement->PlanNonMeasurements(state, policy) == std::vector<bool>({false, true, false, false}),
                  "A chain prefix missed independent gates or crossed a measured wire or feedback bit");
            const Op damping = std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{0}, QuantumChannel::AmplitudeDamping(.5));
            const auto channel = CF::CreateCircuit({h, bell, damping, independent, reuse});
            Circuits::OperationState channelState;
            const std::vector<bool> deferred = mpo ? std::vector<bool>{} : std::vector<bool>{false, true, false};
            Check(channel->PlanNonMeasurements(channelState, policy) == deferred, "A chain prefix lost independent work or shared a trajectory branch");
        }
    }
}

static void MultishotNetwork()
{
    for (bool fusion : {false, true})
        for (auto method : {SimulationType::kMatrixProductState, SimulationType::kMatrixProductOperator})
            for (int preparation : {0, 1, 2, 3})
            {
                auto raw = MakeRecording(method == SimulationType::kMatrixProductState ? "matrix_product_state" : "matrix_product_operator");
                auto sim = std::make_shared<RecordingSimulator>(raw);
                sim->Configure("method", method == SimulationType::kMatrixProductState ? "matrix_product_state" : "matrix_product_operator");
                sim->Configure("gate_fusion", fusion ? "true" : "false");
                sim->AllocateQubits(preparation == 1 ? 2 : 4);
                sim->Initialize();
                sim->SetLookaheadDepth(2);
                auto circuit = CF::CreateCircuit({CF::CreateGate(Kind::kXGateType, 0), CF::CreateMeasurement({{0, 0}}), CF::CreateGate(Kind::kCXGateType, 0, 3),
                                                  CF::CreateMeasurement({{3, 1}})});
                sim->SetUpcomingGates(circuit->GetOperations());
                auto net = std::make_shared<Network::SimpleDisconnectedNetwork<>>(Types::qubits_vector{4}, std::vector<size_t>{2});
                net->SetMPSOptimizeSwaps(true);
                net->SetInitialQubitsMapOptimization(false);
                net->SetMPSOptimizationQubitsNumberThreshold(0);
                net->SetMPSOptimizationBondDimensionThreshold(0);
                net->SetLookaheadDepth(2);
                Circuits::Circuit<>::ExecuteResults results;
                std::mutex mutex;
                Network::ExecuteJob<> job(circuit, results, 3, 4, 2, 2, SimulatorType::kQCSim, method, mutex);
                job.network = net;
                job.optSim = sim;
                job.executedGates.assign(circuit->size(), false);
                job.config.SetConfiguration("method", method == SimulationType::kMatrixProductState ? "matrix_product_state" : "matrix_product_operator");
                if (preparation >= 2)
                    Estimators::SimulatorsEstimatorInterface<>::ExecuteUpToMeasurements(circuit, 4, 2, 2, sim, job.executedGates);
                if (preparation == 3)
                    job.DoWork();
                else
                    job.DoWorkNoLock();
                sim->RestoreState();
                Check(sim->GetGatesCounter() == 0, "shot snapshot points inside the full circuit");
                if (!fusion || sim->IsRoutingLookaheadEnabled())
                {
                    Check(!Stats(raw).installed.empty(), "shot snapshot lost its routing list");
                    Check(Stats(raw).installed.front()->GetType() == Circuits::OperationType::kMeasurement,
                          "shot snapshot restored the prefix instead of the suffix");
                }
                sim->Measure({0});
                sim->ApplyCX(0, 3);
                sim->Flush();
                Check(std::abs(sim->Probability(9) - 1.) < 1e-10, "restored shot changed state");
            }
}

static void RetainedWorkerShotRouting()
{
    const auto left = CF::CreateGate(Kind::kCXGateType, 0, 1);
    auto circuit = CF::CreateCircuit({CF::CreateGate(Kind::kXGateType, 0), CF::CreateMeasurement({{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}}),
                                      CF::CreateGate(Kind::kCXGateType, 1, 2), left, left, CF::CreateGate(Kind::kCXGateType, 3, 4),
                                      CF::CreateGate(Kind::kCXGateType, 3, 5)});
    auto net = std::make_shared<Network::SimpleDisconnectedNetwork<>>(Types::qubits_vector{6}, std::vector<size_t>{6});
    net->SetMPSOptimizeSwaps(false);
    for (bool release : {false, true})
    {
        auto raw = MakeRecording("matrix_product_state");
        auto sim = std::make_shared<RecordingSimulator>(raw);
        sim->Configure(RoutingConfig::kFusionBranchRelease, release ? "true" : "false");
        sim->AllocateQubits(6);
        sim->Initialize();
        sim->SetLookaheadDepth(0);
        auto observer = std::make_shared<PairObserver>();
        raw->RegisterObserver(observer);
        Stats(raw).SetNotificationsForTest(true);

        Circuits::Circuit<>::ExecuteResults results;
        std::mutex mutex;
        Network::ExecuteJob<> job(circuit, results, 2, 6, 6, 6, SimulatorType::kQCSim, SimulationType::kMatrixProductState, mutex);
        job.network = net;
        job.optSim = sim;
        job.executedGates.assign(circuit->size(), false);
        job.DoWork();
        Check(results.size() == 1 && results.at({true, false, false, false, false, false}) == 2, "retained shots lost the state of the shared prefix");

        // The readout defers both branches to each shot. Restoring the shared X prefix
        // must reinstall the same suffix ordering that the first shot used.
        const Types::qubits_vector leaf{0, 1}, competing{3, 4};
        std::vector<Types::qubits_vector> order;
        for (const auto &pair : observer->pairs)
            if (pair == leaf || pair == competing)
                order.push_back(pair);
        const std::vector<Types::qubits_vector> expected =
            release ? std::vector<Types::qubits_vector>{leaf, competing, leaf, competing} : std::vector<Types::qubits_vector>{competing, leaf, competing, leaf};
        Check(order == expected, "restoring a retained worker changed the fusion order between shots");
    }
}

static void FlushScopeAndRoutingSettings()
{
    auto raw = MakeRecording("statevector");
    raw->AllocateQubits(2);
    raw->Initialize();
    auto circuit = CF::CreateCircuit({CF::CreateGate(Kind::kXGateType, 0)});
    Circuits::OperationState state;
    state.AllocateBits(2);
    circuit->Execute(raw, state);
    circuit->ExecuteNonMeasurements(raw, state);
    circuit->ExecuteMeasurements(raw, state, {});
    Check(Stats(raw).flushes == 0, "circuit completion flushed an unfused backend");
    raw = MakeRecording("matrix_product_state");
    raw->AllocateQubits(4);
    raw->Initialize();
    raw->SetUseOptimalMeetingPosition(false);
    raw->SetLookaheadDepth(3);
    Check(!raw->IsRoutingLookaheadEnabled(), "setting depth overrode explicit routing disable");
}

// Circuit boundaries only emit pending fused blocks. Waiting for the backend
// (a device sync on GPU) is left to reads of the state.
static void FusedBoundariesDoNotWait()
{
    for (const char *method : {"statevector", "matrix_product_state"})
    {
        auto raw = MakeRecording(method);
        auto sim = std::make_shared<RecordingSimulator>(raw);
        sim->Configure("method", method);
        sim->Configure("gate_fusion", "true");
        sim->SetMultithreading(false);
        sim->AllocateQubits(4);
        sim->Initialize();
        const auto x = [](Types::qubit_t q) { return std::static_pointer_cast<Circuits::IGateOperation<>>(CF::CreateGate(Kind::kXGateType, q)); };
        auto circuit = CF::CreateCircuit({CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, 1), CF::CreateDelay(1),
                                          CF::CreateNoOp(), CF::CreateConditionalGate(x(2), CF::CreateEqualCondition({1}, {true})),
                                          CF::CreateConditionalGate(x(2), CF::CreateEqualCondition({0}, {false})),
                                          CF::CreateCircuit({CF::CreateGate(Kind::kXGateType, 3)})});
        Circuits::OperationState state;
        state.AllocateBits(2);
        circuit->Execute(sim, state);
        Check(Stats(raw).flushes == 0, "a fused circuit boundary waited for the backend");
        Check(std::abs(sim->Probability(12) - .5) < 1e-10 && std::abs(sim->Probability(15) - .5) < 1e-10, "boundaries changed the fused circuit's result");
    }
}

// Exercise the exception barrier using an operation whose routing inspection
// fails; the quantum gate itself remains valid and must use native fallback.
struct ThrowingRoutingGate : Circuits::CXGate<>
{
    ThrowingRoutingGate() : CXGate(0, 3)
    {
    }

    Types::qubits_vector AffectedQubits() const override
    {
        throw std::runtime_error("unavailable routing metadata");
    }
};

static void CallbackFallback()
{
    RecordingImmediate<Private::QCSimMPSSimulator> raw;
    raw.Configure("method", "matrix_product_state");
    raw.AllocateQubits(4);
    raw.Initialize();
    raw.SetLookaheadDepth(2);
    raw.SetUpcomingGates({std::make_shared<ThrowingRoutingGate>()});
    raw.ApplyX(0);
    raw.SetGatesCounter(0);
    raw.ApplyCX(0, 3);
    Check(std::abs(raw.Probability(9) - 1.) < 1e-10, "callback fallback lost gate");
    if (raw.IsRoutingLookaheadEnabled())
        Check(raw.callbacks == 1, "exception fallback callback never ran");
}

static void PrepareChain(RecordingSimulator &sim, const char *method, bool fusion, size_t qubits)
{
    sim.Configure("method", method);
    sim.Configure("gate_fusion", fusion ? "true" : "false");
    sim.SetMultithreading(false);
    sim.AllocateQubits(qubits);
    sim.Initialize();
    sim.SetLookaheadDepth(4);
}

// Gates that depend on a mid-circuit measurement are deferred to the shots
// while the rest of the prefix still runs. With fusion, stepping over them
// used to drop the look-ahead routing for the remainder of the prefix.
static void DeferredGatesKeepRouting()
{
    for (const char *method : {"matrix_product_state", "matrix_product_operator"})
    {
        std::vector<double> reference;
        for (bool fusion : {false, true})
        {
            auto raw = MakeRecording(method);
            auto sim = std::make_shared<RecordingSimulator>(raw);
            PrepareChain(*sim, method, fusion, 6);
            std::vector<Op> operations;
            for (Types::qubit_t q = 0; q < 6; ++q)
                operations.push_back(CF::CreateGate(Kind::kHadamardGateType, q));
            operations.push_back(CF::CreateGate(Kind::kCXGateType, 0, 5));
            operations.push_back(CF::CreateMeasurement({{0, 0}}));
            operations.push_back(CF::CreateGate(Kind::kCXGateType, 0, 4)); // deferred
            operations.push_back(CF::CreateGate(Kind::kCXGateType, 1, 5));
            operations.push_back(CF::CreateGate(Kind::kCZGateType, 2, 5));
            operations.push_back(CF::CreateGate(Kind::kCXGateType, 3, 1));
            auto circuit = CF::CreateCircuit(operations);
            sim->SetUpcomingGates(circuit->GetOperations());
            Circuits::OperationState state;
            state.AllocateBits(1);
            const auto executed = circuit->ExecuteNonMeasurements(sim, state);
            // the mask starts at the measurement, the first operation not executed
            Check(executed == std::vector<bool>{false, false, true, true, true}, "unexpected executed mask");
            if (fusion && sim->IsRoutingLookaheadEnabled())
                Check(!Stats(raw).installed.empty(), "a deferred gate dropped the look-ahead routing");
            const auto probabilities = sim->AllProbabilities();
            if (!fusion)
                reference = probabilities;
            else
                for (size_t i = 0; i < reference.size(); ++i)
                    Check(std::abs(reference[i] - probabilities[i]) < 1e-10, "planned execution order changed the prefix state");
        }
    }
}

// A conditional gate that fires is applied as a plan boundary and keeps the
// look-ahead routing of the rest of the shot.
static void FiringConditionalKeepsRouting()
{
    for (const char *method : {"matrix_product_state", "matrix_product_operator"})
    {
        auto raw = MakeRecording(method);
        auto sim = std::make_shared<RecordingSimulator>(raw);
        PrepareChain(*sim, method, true, 6);
        sim->ApplyX(0);
        const auto flip = std::static_pointer_cast<Circuits::IGateOperation<>>(CF::CreateGate(Kind::kXGateType, 3));
        auto suffix = CF::CreateCircuit({CF::CreateMeasurement({{0, 0}}), CF::CreateConditionalGate(flip, CF::CreateEqualCondition({0}, {true})),
                                         CF::CreateGate(Kind::kCXGateType, 1, 5), CF::CreateGate(Kind::kCXGateType, 2, 4)});
        sim->SetUpcomingGates(suffix->GetOperations());
        Circuits::OperationState state;
        state.AllocateBits(1);
        suffix->ExecuteMeasurements(sim, state, std::vector<bool>(suffix->size(), false));
        if (sim->IsRoutingLookaheadEnabled())
            Check(!Stats(raw).installed.empty(), "a firing conditional gate dropped the look-ahead routing");
        Check(std::abs(sim->Probability(9) - 1.) < 1e-10, "the conditional gate was not applied");
    }
}

template <class Backend> struct HistoryProbe : RecordingImmediate<Backend>
{
    mutable size_t mapReads = 0, bondReads = 0;
    bool failMapRead = false;

    const void *Planner() const
    {
        return this->dummySim.get();
    }

    long long RoutingCap() const
    {
        return this->physicalBondCap;
    }

    bool UsesVirtualBonds() const
    {
        return this->virtualBondsEnabled;
    }

    void InvalidateHistory()
    {
        this->InvalidateDummyHistory();
    }

    void CorruptMap()
    {
        auto map = this->dummySim->getQubitsMap();
        std::swap(map[0], map[8]);
        this->dummySim->SetRoutingMap(map);
    }

    // What a backend reports after applying a two-qubit gate that left its chain as it was.
    void RecordUnroutedGate(Types::qubit_t q0, Types::qubit_t q1)
    {
        this->RecordExecutedTwoQubitGate(q0, q1, false, 2.);
    }

    std::vector<long long> PredictedMap() const
    {
        return this->dummySim->getQubitsMap();
    }

    std::vector<double> VirtualBonds() const
    {
        return this->CaptureDummyHistory();
    }

    double SiteRank(size_t qubit) const
    {
        return this->liveSiteRank.at(qubit);
    }

    bool Untouched(size_t qubit) const
    {
        return this->liveUntouched.at(qubit) != 0;
    }

    std::vector<double> DeflatedBonds() const
    {
        std::vector<double> bonds(this->nrQubits - 1, 16.);
        this->DeflateLiveBondDimensions(NativeMap(), bonds.data(), bonds.size());
        return bonds;
    }

    std::vector<double> NativeBonds() const
    {
        return Backend::CurrentBondDimensions();
    }

    std::vector<long long> NativeMap() const
    {
        return Backend::CurrentRoutingMap();
    }

  protected:
    std::vector<long long> CurrentRoutingMap() const override
    {
        ++mapReads;
        if (failMapRead)
            throw std::runtime_error("test routing read failure");
        return Backend::CurrentRoutingMap();
    }

    std::vector<double> CurrentBondDimensions() const override
    {
        ++bondReads;
        return Backend::CurrentBondDimensions();
    }
};

// Access inherited protected state through member pointers, so a real backend
// clone can be inspected without pretending it is a HistoryProbe instance.
template <class Backend> struct CloneRoutingInspection : Backend
{
    static auto NativeMap(const Backend &sim)
    {
        return (sim.*(&CloneRoutingInspection::CurrentRoutingMap))();
    }

    static auto VirtualBonds(const Backend &sim)
    {
        return (sim.*(&CloneRoutingInspection::CaptureDummyHistory))();
    }

    static auto PredictedMap(const Backend &sim)
    {
        return (sim.*(&CloneRoutingInspection::dummySim))->getQubitsMap();
    }
};

// The planner counts each CP(pi) as a rank-2 gate, but every pair on the same
// qubits cancels, so the estimated (virtual) bonds outgrow the real ones. A
// small-angle CP no longer works here: its effective rank is close to 1.
static void GrowVirtualHistory(ISimulator &sim)
{
    sim.ApplyH(0);
    sim.ApplyH(1);
    sim.ApplyCP(0, 1, M_PI);
    sim.ApplyH(2);
    sim.ApplyCP(1, 2, M_PI);
    sim.ApplyCX(2, 3);
    sim.ApplyCP(1, 2, M_PI);
    sim.ApplyH(4);
    sim.ApplyCP(3, 4, M_PI);
    sim.ApplyCX(4, 5);
    sim.ApplyCP(3, 4, M_PI);
}

enum class SwapRepresentation
{
    Named,
    Matrix,
    Operator
};

template <class Backend>
static void LogicalSwapHistory(const char *cap, SwapRepresentation representation = SwapRepresentation::Named, bool doublePrecision = true)
{
    HistoryProbe<Backend> sim;
    if (sim.GetType() == SimulatorType::kGpuSim)
        sim.Configure("use_double_precision", doublePrecision ? "true" : "false");
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(sim);
    // The first SWAP relabels qubit 8 into the control of the closing CX. A GPU
    // chain applies an isolated basis control without routing, so the control
    // has to be coherent for that CX to reach the meeting-position callback.
    sim.ApplyH(8);
    const auto history = sim.VirtualBonds(), bonds = sim.NativeBonds();
    Check(!history.empty(), "logical SWAP test needs virtual history");
    Check(sim.SwapGatesRelabelQubits(), "tensor chain did not advertise SWAP relabeling");
    auto map = sim.NativeMap();
    const auto before = sim.AllProbabilities();
    const auto planner = sim.Planner();
    sim.SetUpcomingGates({CF::CreateGate(Kind::kSwapGateType, 0, 8), CF::CreateGate(Kind::kSwapGateType, 2, 3), CF::CreateGate(Kind::kCXGateType, 0, 4)});
    const auto callbacks = sim.callbacks;
    for (const auto &[a, b] : {std::pair{0, 8}, std::pair{2, 3}})
    {
        if (representation == SwapRepresentation::Operator)
            sim.ApplyOperator({static_cast<Types::qubit_t>(a), static_cast<Types::qubit_t>(b)}, Circuits::SwapGate<>(a, b).GetMatrix(), false);
        else if (representation == SwapRepresentation::Matrix)
            sim.ApplyGenericTwoQubitGate(a, b, Circuits::SwapGate<>(a, b).GetMatrix());
        else
            sim.ApplySwap(a, b);
        std::swap(map[a], map[b]);
        Check(sim.NativeMap() == map && sim.PredictedMap() == map, "logical SWAP history map differs from backend");
        Check(sim.NativeBonds() == bonds && sim.VirtualBonds() == history, "logical SWAP changed bonds or discarded virtual history");
        Check(sim.callbacks == callbacks && sim.Planner() == planner, "logical SWAP routed qubits or replaced the planner");
    }
    Check(sim.GetGatesCounter() == 2, "logical SWAP did not advance the gate counter once");
    const auto after = sim.AllProbabilities();
    for (size_t i = 0; i < before.size(); ++i)
    {
        size_t permuted = i;
        for (const auto &[a, b] : {std::pair{0, 8}, std::pair{2, 3}})
            if (((permuted >> a) & 1) != ((permuted >> b) & 1))
                permuted ^= (size_t{1} << a) | (size_t{1} << b);
        Check(std::abs(after[permuted] - before[i]) < (doublePrecision ? 1e-10 : 1e-5), "logical SWAP changed the state beyond relabeling");
    }
#ifdef __linux__
    if constexpr (std::is_base_of_v<Private::GpuTensorChainSimulator, Backend>)
        for (const auto &[a, b] : {std::pair{0, 0}, std::pair{0, 9}})
        {
            bool rejected = false;
            try
            {
                sim.ApplySwap(a, b);
            }
            catch (const std::runtime_error &)
            {
                rejected = true;
            }
            Check(rejected && sim.GetGatesCounter() == 2 && sim.NativeMap() == map && sim.VirtualBonds() == history,
                  "invalid GPU SWAP was accepted or changed routing history");
        }
#endif
    sim.SaveState();
    auto clone = sim.Clone();
    auto &cloned = dynamic_cast<Backend &>(*clone);
    using Inspect = CloneRoutingInspection<Backend>;
    Check(clone->SwapGatesRelabelQubits(), "clone lost SWAP capability");
    Check(Inspect::NativeMap(cloned) == map && Inspect::PredictedMap(cloned) == map && Inspect::VirtualBonds(cloned) == history,
          "clone lost relabeled routing history");
    sim.ApplySwap(1, 7);
    sim.RestoreState();
    Check(sim.NativeMap() == map && sim.PredictedMap() == map && sim.VirtualBonds() == history, "restore lost relabeled routing history");
    sim.SetGatesCounter(2);
    clone->ApplyCX(0, 4);
    Check(Inspect::NativeMap(cloned) != map, "clone did not route after logical SWAPs");
    Check(Inspect::PredictedMap(cloned) == Inspect::NativeMap(cloned), "clone routing ignored relabeled map");
    Check(sim.NativeMap() == map && sim.VirtualBonds() == history, "clone routing changed original history");
    sim.ApplyCX(0, 4);
    Check(sim.callbacks > callbacks && sim.GetGatesCounter() == 3, "routing did not resume after logical SWAPs");
    Check(sim.PredictedMap() == sim.NativeMap(), "later routing ignored the relabeled map");
    sim.CorruptMap();
    sim.ApplySwap(0, 8);
    Check(sim.PredictedMap() == sim.NativeMap() && sim.VirtualBonds() == sim.NativeBonds(), "SWAP accepted unrelated map drift");
}

template <class Backend> static void LocalProductHistory(const char *cap)
{
    HistoryProbe<Backend> sim;
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(sim);
    sim.SetUpcomingGates({CF::CreateReset({2})});
    sim.ApplyReset({2});
    const auto history = sim.VirtualBonds(), bonds = sim.NativeBonds(), deflated = sim.DeflatedBonds();
    const auto map = sim.NativeMap();
    const bool mpo = sim.GetSimulationType() == SimulationType::kMatrixProductOperator;
    Check(!history.empty() && history != bonds && bonds[0] > 1. && bonds[4] > 1., "local product needs two distant entangled sites");
    Check(!mpo || deflated[1] < 16., "local product needs a pending reset between the sites");
    sim.SaveState();

    // X tensor Z and a nonunitary filter with either wire as a spectator.
    Eigen::Matrix4cd xz = Eigen::Matrix4cd::Zero(), first = Eigen::Matrix4cd::Identity(), second = Eigen::Matrix4cd::Identity();
    xz(0, 2) = xz(2, 0) = 1.;
    xz(1, 3) = xz(3, 1) = -1.;
    first(1, 1) = first(3, 3) = .5;
    second(2, 2) = second(3, 3) = .5;
    const auto checkMatrix = [&](const Eigen::Matrix4cd &matrix, const char *observable, double expected) {
        const auto check = [&](auto apply) {
            sim.RestoreState();
            sim.SetGatesCounter(0);
            apply();
            Check(sim.GetGatesCounter() == 1, "local product was not counted once");
            Check(sim.NativeMap() == map && sim.PredictedMap() == map && sim.NativeBonds() == bonds, "local product routed the sites");
            Check(sim.VirtualBonds() == history && sim.DeflatedBonds() == deflated, "local product lost bond history or swept a pending reset");
            Check(std::abs(sim.ExpectationValue(observable) - expected) < 1e-10, "local product changed the wrong state");
        };
        check([&] { sim.ApplyGenericTwoQubitGate(0, 4, matrix); });
        if (mpo)
            for (bool normalize : {false, true})
                check([&] { sim.ApplyOperator({0, 4}, matrix, normalize); });
    };
    // X flips the parity of the Bell pair on 4 and 5. Filtering either
    // balanced endpoint leaves probabilities 4/5 and 1/5 on that qubit.
    checkMatrix(xz, "IIIIZZIII", -1.);
    checkMatrix(2. * xz, "IIIIZZIII", -1.);
    checkMatrix(first, "ZIIIIIIII", .6);
    checkMatrix(second, "IIIIZIIII", .6);

    // Even a very small controlled phase requires a real sweep.
    sim.RestoreState();
    Eigen::Matrix4cd coupled = Eigen::Matrix4cd::Identity();
    coupled(3, 3) = std::polar(1., 1e-10);
    sim.ApplyGenericTwoQubitGate(0, 4, coupled);
    Check(sim.NativeMap() != map && sim.PredictedMap() == sim.NativeMap(), "weak coupling lost the routed map");
    Check(!mpo || sim.DeflatedBonds() == std::vector<double>(8, 16.), "a real sweep retained a pending reset");
}

static void MpsLocalFilterHistory()
{
    HistoryProbe<Private::QCSimMPSSimulator> sim;
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", "2");
    sim.Initialize();
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(sim);
    sim.ApplySwap(0, 8); // Logical qubit 8 is now at the left end of the chain.
    sim.SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 8, 3)});
    const auto history = sim.VirtualBonds();
    const auto map = sim.NativeMap();
    Check(!history.empty() && history != sim.NativeBonds() && map[8] == 0, "filter test needs relabeled virtual history");
    sim.SaveState();

    for (Types::qubit_t q : {8, 3})
    {
        const Types::qubit_t other = q == 8 ? 3 : 8;
        sim.RestoreState();
        sim.ApplyReset({q});
        const auto projected = sim.VirtualBonds();
        Check(!projected.empty() && projected != history, "filter test needs a visible local rank reduction");
        const auto checkFilter = [&](const Eigen::Matrix2cd &local, bool projects) {
            const auto check = [&](auto apply) {
                sim.RestoreState();
                sim.SetGatesCounter(0);
                apply();
                Check(sim.GetGatesCounter() == 1 && sim.NativeMap() == map && sim.PredictedMap() == map, "filter changed the map or gate count");
                Check(sim.VirtualBonds() == (projects ? projected : history), "MPS filter recorded the wrong bond history");
                Check(sim.SiteRank(q) == (projects ? 1. : 2.) && sim.SiteRank(other) == 2., "MPS filter changed the wrong site rank");
            };
            check([&] { sim.ApplyGenericOneQubitGate(q, local); });
            for (bool first : {true, false})
            {
                Eigen::Matrix4cd pair = Eigen::Matrix4cd::Zero();
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 2; ++j)
                        if (first)
                            pair(i, j) = pair(i + 2, j + 2) = local(i, j);
                        else
                            pair(2 * i, 2 * j) = pair(2 * i + 1, 2 * j + 1) = local(i, j);
                check([&] { sim.ApplyGenericTwoQubitGate(first ? q : other, first ? other : q, pair); });
            }
        };
        for (double weight : {0., .5, 1e-18, 1e-300})
        {
            Eigen::Matrix2cd local = Eigen::Matrix2cd::Identity();
            local(1, 1) = weight;
            checkFilter(local, weight == 0.);
        }
        // A common scale can make both determinant products underflow.
        checkFilter(1e-180 * Eigen::Vector2cd(1., .5).asDiagonal().toDenseMatrix(), false);
        // Rotated projectors can have a nonzero determinant from cancellation.
        Eigen::Vector2cd direction(std::cos(M_PI / 8), std::sin(M_PI / 8));
        checkFilter(direction * direction.adjoint(), true);
        direction[1] *= std::polar(1., .7);
        const Eigen::Matrix2cd rotated = direction * direction.adjoint();
        checkFilter(rotated, true);
        checkFilter(rotated + 1e-13 * Eigen::Matrix2cd::Identity(), false);
    }

    // Qubit 6 is still zero, so projecting it onto one must fail atomically.
    sim.RestoreState();
    sim.SetGatesCounter(0);
    Eigen::Matrix4cd rejected = Eigen::Matrix4cd::Zero();
    rejected(1, 1) = rejected(3, 3) = 1.;
    try
    {
        sim.ApplyGenericTwoQubitGate(6, 8, rejected);
    }
    catch (const std::runtime_error &)
    {
        Check(sim.GetGatesCounter() == 0 && sim.VirtualBonds() == history && sim.SiteRank(6) == 2., "rejected projector changed routing history");
        return;
    }
    Check(false, "MPS accepted a projector that annihilates the state");
}

template <class Backend> static void PhasedSwapHistory(const char *cap, bool doublePrecision = true)
{
    HistoryProbe<Backend> sim;
    const bool gpu = sim.GetType() == SimulatorType::kGpuSim;
    if (gpu)
        sim.Configure("use_double_precision", doublePrecision ? "true" : "false");
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.Reset();
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(sim);
    sim.ApplyX(6);
    const auto history = sim.VirtualBonds(), bonds = sim.NativeBonds();
    Check(!history.empty() && history != bonds, "phased SWAP test needs estimates above the physical cap");
    const auto map = sim.NativeMap();
    const bool mps = sim.GetSimulationType() == SimulationType::kMatrixProductState;
    const std::complex<double> phase(0., 1.);
    const auto amplitude = mps ? sim.Amplitude(1 << 6) : 0.;
    const Eigen::Matrix4cd phased = phase * Circuits::SwapGate<>(6, 7).GetMatrix();
    sim.SaveState();
    sim.SetUpcomingGates({}); // Install the gate counter without a routing hint.
    sim.ApplyGenericTwoQubitGate(6, 7, phased);
    Check(sim.GetGatesCounter() == 1, "phased SWAP did not advance the gate counter once");
    if (mps)
        Check(std::abs(amplitude) > 1e-3 && std::abs(sim.Amplitude(1 << 7) - phase * amplitude) < (doublePrecision ? 1e-10 : 1e-5),
              "phased SWAP lost the MPS phase or exchanged the wrong states");

    // QCSim and newer GPU plugins exchange the labels and preserve the physical
    // chain. Older GPU plugins can still apply the matrix physically.
    if (!gpu || sim.NativeMap() != map)
    {
        auto expected = map;
        std::swap(expected[6], expected[7]);
        Check(sim.NativeMap() == expected && sim.PredictedMap() == expected, "phased SWAP relabeled the wrong qubits");
        Check(sim.NativeBonds() == bonds && sim.VirtualBonds() == history, "phased SWAP relabeling discarded bond history");
    }
    else
    {
        Check(sim.NativeMap() == map && sim.PredictedMap() == map, "physical phased SWAP changed the map");
        Check(!sim.VirtualBonds().empty() && sim.VirtualBonds() != history, "physical phased SWAP was not recorded as a tensor gate");
    }

    // Different phases on the four entries cannot be factored out as a global phase.
    sim.RestoreState();
    Eigen::Matrix4cd relative = phased;
    relative(3, 3) = 1.;
    sim.ApplyGenericTwoQubitGate(7, 6, relative);
    Check(sim.NativeMap() == map && sim.PredictedMap() == map, "SWAP with a relative phase was relabeled");
    Check(!sim.VirtualBonds().empty() && sim.VirtualBonds() != history, "SWAP with a relative phase did not update bond history");

    // Both distant sites already carry bonds. An unrouted scalar identity must
    // preserve the estimates without relying on either site being isolated.
    sim.RestoreState();
    sim.ApplyGenericTwoQubitGate(1, 4, phase * Eigen::Matrix4cd::Identity());
    if (!gpu || sim.NativeMap() == map)
    {
        Check(sim.NativeMap() == map && sim.PredictedMap() == map, "scalar identity changed the map");
        Check(sim.VirtualBonds() == history && sim.NativeBonds() == bonds, "scalar identity lost bond history");
        if (mps)
            Check(std::abs(sim.Amplitude(1 << 6) - phase * amplitude) < (doublePrecision ? 1e-10 : 1e-5), "scalar identity lost its phase");
    }

    // The distant pair also distinguishes the states tracked for the two labels.
    sim.RestoreState();
    auto expected = map;
    std::swap(expected[0], expected[8]);
    Check(!sim.Untouched(0) && sim.Untouched(8), "distant phased SWAP needs an untouched site");
    sim.ApplyGenericTwoQubitGate(8, 0, phased);
    Check(sim.PredictedMap() == sim.NativeMap() && !sim.VirtualBonds().empty(), "distant phased SWAP lost routing history");
    if (!gpu || sim.NativeMap() == expected)
        Check(sim.NativeMap() == expected && sim.VirtualBonds() == history && sim.Untouched(0) && !sim.Untouched(8),
              "distant phased SWAP lost bond or site history");

    if constexpr (std::is_base_of_v<Private::QCSimTensorChainSimulator, Backend>)
    {
        // A non-unit scale cancels from the MPS norm and multiplies the MPO trace.
        sim.RestoreState();
        sim.ApplyGenericTwoQubitGate(6, 7, 2. * phased);
        Check(sim.VirtualBonds() == history && sim.PredictedMap() == sim.NativeMap(), "scaled SWAP lost routing history");
        if (mps)
            Check(std::abs(sim.Amplitude(1 << 7) - phase * amplitude) < 1e-10, "scaled SWAP changed the normalized amplitude");
        else
        {
            Check(std::abs(sim.DensityMatrixTrace() - 4.) < 1e-10, "scaled SWAP lost its MPO trace factor");
            for (bool normalize : {false, true})
            {
                sim.RestoreState();
                sim.ApplyOperator({8, 0}, 2. * phased, normalize);
                Check(sim.NativeMap() == expected && sim.PredictedMap() == expected && sim.VirtualBonds() == history, "MPO SWAP operator lost history");
                Check(std::abs(sim.DensityMatrixTrace() - (normalize ? 1. : 4.)) < 1e-10, "MPO SWAP operator ignored normalization");
            }
        }
    }
}

template <class Backend> static void FusedMatrixSwapHistory(const char *cap, bool doublePrecision = true)
{
    auto raw = std::make_shared<HistoryProbe<Backend>>();
    RecordingSimulator sim(raw);
    if (sim.GetType() == SimulatorType::kGpuSim)
        sim.Configure("use_double_precision", doublePrecision ? "true" : "false");
    sim.Configure("gate_fusion", "true");
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.AllocateQubits(9);
    sim.Initialize();
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(*raw);
    // As in LogicalSwapHistory: qubit 8 becomes the control of the closing CX,
    // which only routes when that control is coherent.
    raw->ApplyH(8);
    const auto history = raw->VirtualBonds(), bonds = raw->NativeBonds();
    auto map = raw->NativeMap();
    sim.SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 0, 8), CF::CreateGate(Kind::kCXGateType, 8, 0), CF::CreateGate(Kind::kCXGateType, 0, 8),
                          CF::CreateGate(Kind::kCXGateType, 0, 4)});
    const auto callbacks = raw->callbacks;
    sim.ApplyCX(0, 8);
    sim.ApplyCX(8, 0);
    sim.ApplyCX(0, 8);
    sim.Flush();
    std::swap(map[0], map[8]);
    Check(sim.GetGateFusionStatistics().backendGates == 1, "CX SWAP decomposition did not fuse into one matrix");
    Check(raw->callbacks == callbacks && raw->NativeMap() == map && raw->PredictedMap() == map, "fused matrix SWAP did not relabel exactly");
    Check(raw->NativeBonds() == bonds && raw->VirtualBonds() == history, "fused matrix SWAP changed bond history");
    sim.ApplyCX(0, 4);
    sim.Flush();
    Check(raw->callbacks > callbacks, "routing did not resume after a fused matrix SWAP");
    Check(raw->PredictedMap() == raw->NativeMap(), "routing after a fused matrix SWAP lost the relabeled map");
}

static void LogicalSwapFusion(bool gpu = false, bool doublePrecision = true)
{
    for (auto method : {SimulationType::kStatevector, SimulationType::kDensityMatrix})
    {
        auto sim = SimulatorsFactory::CreateSimulator(gpu ? SimulatorType::kGpuSim : SimulatorType::kQCSim, method);
        Check(!sim->SwapGatesRelabelQubits(), "non-chain backend advertised SWAP relabeling");
        sim->Configure("gate_fusion", "true");
        sim->AllocateQubits(4);
        sim->Initialize();
        sim->ApplyH(0);
        sim->ApplySwap(0, 1);
        sim->ApplyH(1);
        sim->Flush();
        Check(sim->GetGateFusionStatistics().backendGates == 1, "SWAP stopped fusing on a non-chain backend");
    }
    for (bool fusion : {false, true})
        for (const char *method : {"matrix_product_state", "matrix_product_operator"})
        {
            auto raw = MakeRecording(method, gpu);
            if (gpu)
                raw->Configure("use_double_precision", doublePrecision ? "true" : "false");
            auto sim = std::make_shared<RecordingSimulator>(raw);
            auto reference = MakeRecording("statevector");
            sim->Configure("gate_fusion", fusion ? "true" : "false");
            sim->Configure("matrix_product_state_max_bond_dimension", "64");
            sim->Configure("matrix_product_operator_max_bond_dimension", "64");
            for (const auto &s : std::vector<std::shared_ptr<ISimulator>>{sim, reference})
            {
                s->AllocateQubits(6);
                s->Initialize();
            }
            sim->SetLookaheadDepth(3);
            Check(sim->SwapGatesRelabelQubits(), "fusion wrapper lost SWAP capability");
            const std::vector<Op> ops{
                CF::CreateGate(Kind::kHadamardGateType, 0),      CF::CreateGate(Kind::kRyGateType, 2, 0, 0, 0.3), CF::CreateGate(Kind::kSwapGateType, 0, 5),
                CF::CreateGate(Kind::kRyGateType, 0, 0, 0, 0.7), CF::CreateGate(Kind::kCXGateType, 5, 4),         CF::CreateGate(Kind::kSwapGateType, 4, 1),
                CF::CreateGate(Kind::kCXGateType, 1, 3),         CF::CreateGate(Kind::kSwapGateType, 0, 2),       CF::CreateGate(Kind::kHadamardGateType, 2)};
            sim->SetUpcomingGates(ops);
            if (fusion)
            {
                size_t swaps = 0;
                for (const auto &op : Stats(raw).installed)
                    if (const auto info = std::dynamic_pointer_cast<RoutingGateInfo>(op); info && info->isSwap)
                        ++swaps;
                Check(swaps == 3, "fusion planner merged a relabeling SWAP into a matrix");
            }
            Circuits::OperationState state;
            for (size_t i = 0; i < ops.size(); ++i)
            {
                ops[i]->Execute(sim, state);
                ops[i]->Execute(reference, state);
                if (i == 2)
                {
                    Check(Stats(raw).callbacks == 0, "fusion turned a relabeling SWAP into a routed matrix");
                    if (fusion)
                        Check(sim->GetGateFusionStatistics().backendGates == 2, "standalone SWAP flushed a disjoint pending gate");
                }
            }
            const auto actual = sim->AllProbabilities(), expected = reference->AllProbabilities();
            for (size_t i = 0; i < actual.size(); ++i)
                Check(std::abs(actual[i] - expected[i]) < (doublePrecision ? 1e-10 : 1e-5), "fusion or routing changed a circuit with logical SWAPs");
        }
}

#ifdef __linux__
// Exercise the GPU recorder on CPU-only builders. The two plugin generations advertise
// the same SWAP capability but report different placements after a phased SWAP.
template <class Backend> static void GpuMatrixHistoryWithoutPlugin()
{
    struct Probe : HistoryProbe<Backend>
    {
        using Backend::RecordGpuTwoQubitMatrix;
        std::vector<long long> placement{0, 1, 2, 3, 4, 5, 6, 7, 8};

        Probe()
        {
            this->AllocateQubits(9);
            this->Configure("mps_routing_virtual_bonds", "true");
            this->Configure("matrix_product_state_max_bond_dimension", "2");
            this->SetLookaheadDepth(3);
            this->setGrowthFactorGate(1.);
            this->SetSwapGatesRelabelQubits(true);
            this->ResetLiveSiteRanks();
            this->MarkTouched(5);
            this->RestoreDummyHistory({2., 4., 2., 4., 2., 1., 1., 1.});
            this->mapReads = 0;
        }

        std::vector<long long> CurrentRoutingMap() const override
        {
            ++this->mapReads;
            return placement;
        }

        std::vector<double> CurrentBondDimensions() const override
        {
            ++this->bondReads;
            return {2., 2., 2., 2., 2., 1., 1., 1.};
        }
    };

    const std::complex<double> phase(0., 1.);
    const Eigen::Matrix4cd phased = phase * Circuits::SwapGate<>(5, 6).GetMatrix();
    for (bool relabel : {false, true})
    {
        Probe sim;
        auto expected = sim.VirtualBonds();
        Check(expected.size() == 8 && expected[1] > 2., "GPU matrix test needs uncapped estimates");
        if (relabel)
            std::swap(sim.placement[5], sim.placement[6]);
        else
            expected[5] = sim.GetSimulationType() == SimulationType::kMatrixProductState ? 2. : 4.;
        sim.RecordGpuTwoQubitMatrix(5, 6, phased);
        Check(sim.PredictedMap() == sim.placement && sim.VirtualBonds() == expected,
              relabel ? "phased SWAP relabeling changed a bond" : "legacy phased SWAP failed to update only the physical pair");
        Check(sim.mapReads == 1 && sim.bondReads == 0, "phased SWAP made redundant native queries");
    }

    Probe sim;
    const auto history = sim.VirtualBonds();
    const Eigen::Matrix4cd identity = phase * Eigen::Matrix4cd::Identity();
    sim.RecordGpuTwoQubitMatrix(1, 4, identity);
    Check(sim.VirtualBonds() == history && sim.mapReads == 1 && sim.bondReads == 0, "scalar identity discarded history on two nonisolated sites");
    std::swap(sim.placement[0], sim.placement[8]);
    sim.RecordGpuTwoQubitMatrix(1, 4, identity);
    Check(sim.VirtualBonds().empty(), "scalar identity retained estimates on an unrelated map");

    sim.SetLookaheadDepth(0);
    sim.mapReads = sim.bondReads = 0;
    sim.RecordGpuTwoQubitMatrix(5, 6, phased);
    Check(sim.Untouched(5) && !sim.Untouched(6), "inactive phased SWAP lost the tracked site states");
    Check(sim.mapReads == 0 && sim.bondReads == 0, "inactive phased SWAP queried the plugin");
}

template <class Backend> static void CachedGpuRoutingSettings()
{
    // Configuration replay must not depend on unordered alias iteration.
    // This check requires no initialized device or GPU plugin.
    HistoryProbe<Backend> sim;
    Check(!sim.SwapGatesRelabelQubits(), "uninitialized GPU tensor chain assumed SWAP relabeling");
    sim.Configure("matrix_product_state_max_bond_dimension", "2");
    Check(sim.RoutingCap() == 2 && sim.GetConfiguration("matrix_product_operator_max_bond_dimension") == "2", "MPS cap alias left stale GPU settings");
    sim.Configure("matrix_product_operator_max_bond_dimension", "4");
    Check(sim.RoutingCap() == 4 && sim.GetConfiguration("matrix_product_state_max_bond_dimension") == "4", "MPO cap alias left stale GPU settings");
    HistoryProbe<Backend> replay;
    for (const auto &[key, value] : sim.GetConfigMap())
        replay.Configure(key.c_str(), value.c_str());
    Check(replay.RoutingCap() == 4, "GPU cap changed during configuration replay");

    const auto cx = CF::CreateGate(Kind::kCXGateType, 0, 3);
    const auto read = CF::CreateMeasurement({{0, 0}, {3, 1}});
    sim.SetUpcomingGates({cx, read});
    Check(!sim.UsesVirtualBonds(), "terminal GPU readout changed the routing cost model");
    sim.SetUpcomingGates({cx, read, cx});
    Check(sim.UsesVirtualBonds(), "mid-circuit GPU measurement lost automatic virtual routing");
    sim.Configure("mps_routing_virtual_bonds", "false");
    Check(!sim.UsesVirtualBonds(), "mid-circuit measurement overrode an explicit physical cap");
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.SetUpcomingGates({cx, read});
    Check(sim.UsesVirtualBonds(), "terminal measurement overrode explicit virtual routing");
}
#endif

template <class Backend> static void AutomaticCheckpointHistory(const char *cap)
{
    HistoryProbe<Backend> sim;
    sim.AllocateQubits(9);
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.setGrowthFactorGate(1.);
    sim.SetLookaheadDepth(2);
    const auto reset = CF::CreateReset({0});
    const auto cx = CF::CreateGate(Kind::kCXGateType, 1, 2);
    sim.SetUpcomingGates({reset});
    GrowVirtualHistory(sim);
    const auto history = sim.VirtualBonds();
    Check(history.size() == 8 && history[1] > sim.NativeBonds()[1], "prefix did not acquire virtual bond history");
    sim.SetUpcomingGates({}); // Both checkpoint entry points detach the prefix window before saving.
    sim.SaveState();
    auto worker = sim.Clone();
    sim.SetUpcomingGates({cx});
    sim.ApplyCX(1, 2);
    sim.SetUpcomingGates({reset, cx});
    Check(sim.VirtualBonds().empty(), "a two-site gate in an inactive window retained the old history");
    for (ISimulator *s : {static_cast<ISimulator *>(&sim), worker.get()})
    {
        s->RestoreState();
        s->SetUpcomingGates({reset, cx});
        Check(CloneRoutingInspection<Backend>::VirtualBonds(dynamic_cast<const Backend &>(*s)) == history,
              "checkpoint restore lost prefix estimates when the suffix reactivated automatic routing");
    }
    // The prefix touched q0. Its leading reset is a mid-circuit projection;
    // still-untouched q8 can be crossed as a product site.
    Check(sim.SiteRank(8) == 1., "leading reset on a restored entangled qubit was classified as a fresh-register reset");
    sim.Initialize();
    sim.ApplyH(0);
    sim.ApplyCX(0, 1);
    const double rank = sim.SiteRank(0);
    sim.RestoreState();
    Check(sim.SiteRank(0) == rank && sim.VirtualBonds() != history, "reinitialization retained an obsolete routing snapshot");

    sim.Reset();
    sim.ApplyX(0);
    sim.ApplyResetToTargets({0, 0, 1}, {true, true, true});
    Check(std::abs(sim.Probability(2) - 1.) < 1e-10, "repeated reset targets must reset all occurrences before applying the requested flips");
}

template <class Backend> static void RelabelPreparedRegister(const char *cap)
{
    for (bool detach : {false, true})
    {
        HistoryProbe<Backend> sim;
        constexpr size_t n = 9;
        sim.AllocateQubits(n);
        sim.Configure("matrix_product_state_max_bond_dimension", cap);
        sim.Initialize();
        sim.SetLookaheadDepth(2);
        sim.setGrowthFactorGate(1.);
        const auto reset = CF::CreateReset({8});
        sim.SetUpcomingGates({reset});
        GrowVirtualHistory(sim);
        sim.ApplyReset({8});
        const auto bonds = sim.VirtualBonds(), deflated = sim.DeflatedBonds();
        Check(!bonds.empty() && sim.SiteRank(8) == 1. && !sim.Untouched(0) && sim.Untouched(8), "layout test requires distinguishable site states");
        if (detach)
            sim.SetUpcomingGates({});
        sim.SaveState();
        const auto oldMap = sim.NativeMap();
        auto map = oldMap;
        std::rotate(map.begin(), map.begin() + 2, map.end());
        std::vector<double> ranks(n);
        std::vector<bool> untouched(n);
        for (size_t q = 0; q < n; ++q)
        {
            ranks[q] = sim.SiteRank(q);
            untouched[q] = sim.Untouched(q);
        }
        sim.SetInitialQubitsMap(map);
        sim.SetUpcomingGates({reset});
        Check(sim.NativeMap() == map && sim.PredictedMap() == map && sim.VirtualBonds() == bonds && sim.DeflatedBonds() == deflated,
              "changing labels moved the physical bond estimates");
        for (size_t q = 0; q < n; ++q)
            Check(sim.SiteRank(q) == ranks[(q + 2) % n] && sim.Untouched(q) == untouched[(q + 2) % n], "routing state did not follow the physical site");
        sim.RestoreState();
        Check(sim.NativeMap() == oldMap && sim.SiteRank(8) == 1. && sim.Untouched(8) && sim.VirtualBonds() == bonds, "relabeling changed a saved snapshot");
    }
}

template <class Backend> static void VirtualHistoryBoundaries(const char *cap)
{
    HistoryProbe<Backend> sim;
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Configure("matrix_product_state_truncation_threshold", "1e-16");
    sim.Configure("matrix_product_operator_truncation_threshold", "1e-16");
    sim.SetMultithreading(false);
    sim.Initialize();
    sim.setGrowthFactorGate(1.);
    sim.setGrowthFactorSwap(1.);
    sim.SetLookaheadDepth(2);
    const Types::qubits_vector all{0, 1, 2, 3, 4, 5, 6, 7, 8};

    for (int boundary = 0; boundary < 9; ++boundary)
    {
        sim.Reset();
        GrowVirtualHistory(sim);
        const auto history = sim.VirtualBonds();
        Check(history.size() == 8 && history[1] > sim.NativeBonds()[1], "test prefix did not build virtual pressure");
        sim.SaveState();
        switch (boundary)
        {
        case 0:
            sim.ApplyReset(all);
            break;
        case 1:
            sim.Measure(all);
            break;
        case 2:
            sim.MeasureMany(all);
            break;
        case 3:
            Check(sim.NativeMap()[8] != 0, "reordering requires a site away from the front");
            sim.MoveAtBeginningOfChain({8});
            Check(sim.NativeMap()[8] == 0, "explicit reorder did not move the requested qubit");
            break;
        case 4:
            sim.Trim();
            break;
        case 5:
            sim.ReCanonicalize();
            break;
        case 6:
            if (!sim.SupportsQuantumChannels())
                continue;
            sim.ApplyQuantumChannel({1, 3}, QuantumChannel::TwoQubitDepolarizing(1.));
            break;
        case 7:
            if (!sim.SupportsQuantumChannels())
                continue;
            sim.ApplyOperator({1}, Eigen::Matrix2cd::Identity());
            break;
        case 8:
            if constexpr (std::is_base_of_v<Private::QCSimMPSSimulator, Backend>)
            {
                // |00><ab| resets both sites. Unlike Z-basis dephasing,
                // this channel cannot reduce to a sampled Pauli mixture.
                QuantumChannel::KrausOperators reset(4, Eigen::Matrix4cd::Zero());
                for (size_t index = 0; index < reset.size(); ++index)
                    reset[index](0, index) = 1.;
                sim.ApplyQuantumChannel({0, 3}, QuantumChannel(std::move(reset)));
            }
            else
                continue;
            break;
        }
        if (!sim.VirtualBonds().empty())
            throw std::runtime_error(std::string(sim.MethodName()) + " retained stale virtual bonds at boundary " + std::to_string(boundary));
        const auto map = sim.NativeMap();
        const auto q0 = static_cast<Types::qubit_t>(std::find(map.begin(), map.end(), 2) - map.begin());
        const auto q1 = static_cast<Types::qubit_t>(std::find(map.begin(), map.end(), 3) - map.begin());
        sim.ApplyH(q0);
        sim.ApplyCX(q0, q1);
        Check(sim.VirtualBonds() == sim.NativeBonds(), "first gate after a boundary did not seed from the native state");
        sim.RestoreState();
        Check(sim.VirtualBonds() == history, "history invalidation destroyed the saved snapshot");
    }

    // Saving while history is invalid must not resurrect a later gate's history.
    sim.ApplyReset(all);
    sim.SaveState();
    GrowVirtualHistory(sim);
    sim.RestoreState();
    Check(sim.VirtualBonds().empty(), "restoring a snapshot without history retained later virtual bonds");
    sim.ApplyH(2);
    sim.ApplyCX(2, 3);
    Check(sim.VirtualBonds() == sim.NativeBonds(), "restored state was not used to seed history");

    // Disabled lookahead, disabled optimal routing, legacy mode, unlimited bonds,
    // and caps without extra virtual capacity must avoid native map/bond queries.
    for (int mode = 0; mode < 6; ++mode)
    {
        // QCSim's MPS setter rejects zero; MPO exposes unlimited bonds as zero.
        if (mode == 3 && !sim.SupportsQuantumChannels())
            continue;
        sim.Reset();
        sim.Configure("mps_routing_legacy_cap", "false");
        sim.Configure("mps_routing_virtual_bonds", "true");
        sim.Configure("matrix_product_state_max_bond_dimension", cap);
        sim.Configure("matrix_product_operator_max_bond_dimension", cap);
        sim.SetUseOptimalMeetingPosition(true);
        sim.SetLookaheadDepth(2);
        GrowVirtualHistory(sim);
        if (mode == 0)
            sim.SetLookaheadDepth(0);
        else if (mode == 1)
            sim.SetUseOptimalMeetingPosition(false);
        else if (mode == 2)
            sim.Configure("mps_routing_legacy_cap", "true");
        else if (mode == 5)
            sim.Configure("mps_routing_virtual_bonds", "false");
        else
        {
            sim.Configure("matrix_product_state_max_bond_dimension", mode == 3 ? "0" : "256");
            sim.Configure("matrix_product_operator_max_bond_dimension", mode == 3 ? "0" : "256");
        }
        sim.mapReads = sim.bondReads = 0;
        for (int i = 0; i < 100; ++i)
            sim.ApplyCX(2, 3);
        Check(sim.mapReads == 0 && sim.bondReads == 0, "inactive virtual tracking queried the native chain");
        Check(sim.VirtualBonds().empty(), "inactive virtual tracking retained stale history");
        sim.Configure("mps_routing_legacy_cap", "false");
        sim.Configure("mps_routing_virtual_bonds", "true");
        sim.Configure("matrix_product_state_max_bond_dimension", cap);
        sim.Configure("matrix_product_operator_max_bond_dimension", cap);
        sim.SetUseOptimalMeetingPosition(true);
        sim.SetLookaheadDepth(2);
        sim.ApplyCX(2, 3);
        Check(sim.VirtualBonds() == sim.NativeBonds(), "reenabling tracking reused stale history");
    }
}

template <class Backend> static void RoutingHistoryRecovery(const char *cap)
{
    HistoryProbe<Backend> sim;
    sim.AllocateQubits(9);
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.SetLookaheadDepth(2);
    sim.setGrowthFactorGate(1.);
    sim.setGrowthFactorSwap(1.);
    GrowVirtualHistory(sim);
    Check(sim.VirtualBonds().empty(), "virtual history must be opt-in");
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Reset();
    GrowVirtualHistory(sim);
    const auto history = sim.VirtualBonds();
    const auto *planner = sim.Planner();
    Check(!history.empty(), "opt-in did not enable history");
    sim.SaveState();
    sim.InvalidateHistory();
    Check(sim.Planner() == planner, "history invalidation destroyed the planner/cache");
    sim.RestoreState();
    Check(sim.Planner() == planner && sim.VirtualBonds() == history, "restore replaced the planner or lost history");

    // Both gate operands remain adjacent; an unrelated part of the map differs.
    // A check of the active pair alone cannot catch this drift.
    sim.CorruptMap();
    sim.ApplyCX(2, 3);
    Check(sim.PredictedMap() == sim.NativeMap() && sim.VirtualBonds() == sim.NativeBonds(), "full-map mismatch did not reseed native bonds");

    const std::vector<Op> oneGate{CF::CreateGate(Kind::kCXGateType, 2, 3)};
    sim.SetUpcomingGates(oneGate);
    sim.failMapRead = true;
    sim.ApplyCX(2, 3);
    sim.failMapRead = false;
    Check(sim.GetGatesCounter() == 1 && sim.VirtualBonds().empty(), "advisory recording failure suppressed gate notification");

    // Reset must follow a nonidentity native map, not assume logical order.
    sim.MoveAtBeginningOfChain({8});
    sim.Reset();
    Check(sim.PredictedMap() == sim.NativeMap(), "reset installed a different map from the backend");
    Check(sim.Planner() == planner, "reset discarded the planner cache");

    if constexpr (std::is_base_of_v<Private::QCSimMPSSimulator, Backend>)
    {
        sim.Initialize();
        GrowVirtualHistory(sim);
        const auto beforeSampling = sim.VirtualBonds();
        const auto map = sim.NativeMap();
        const auto probabilities = sim.AllProbabilities();
        sim.SaveState();
        for (const char *algorithm : {"mps_probabilities", "mps_apply_measure"})
        {
            sim.Configure("mps_sample_measure_algorithm", algorithm);
            sim.SampleCounts({2, 3}, 8);
            Check(sim.NativeMap() == map && sim.VirtualBonds() == beforeSampling, "packed sampling changed the routing map or history");
            sim.SampleCountsMany({2, 3}, 8);
            Check(sim.NativeMap() == map && sim.VirtualBonds() == beforeSampling, "wide sampling changed the routing map or history");
            const auto after = sim.AllProbabilities();
            for (size_t i = 0; i < after.size(); ++i)
                Check(std::abs(after[i] - probabilities[i]) < 1e-10, "sampling changed the state");
        }
        sim.Reset();
        sim.RestoreState();
        Check(sim.VirtualBonds() == beforeSampling, "sampling overwrote the caller's saved snapshot");
    }
}

// A backend may apply a two-qubit gate without bringing its qubits together: a GPU chain does for a control that is
// an isolated basis state. Such a gate moves no qubit and changes no bond, so it must not cost the history.
template <class Backend> static void UnroutedGateHistory(const char *cap)
{
    HistoryProbe<Backend> sim;
    sim.AllocateQubits(9);
    sim.Configure("mps_routing_virtual_bonds", "true");
    sim.Configure("matrix_product_state_max_bond_dimension", cap);
    sim.Configure("matrix_product_operator_max_bond_dimension", cap);
    sim.Initialize();
    sim.Reset(); // The GPU chains mark their register as fresh here, not in Initialize.
    sim.SetLookaheadDepth(3);
    sim.setGrowthFactorGate(1.);
    GrowVirtualHistory(sim);
    const auto history = sim.VirtualBonds(), bonds = sim.NativeBonds();
    const auto map = sim.NativeMap();
    const auto isolated = [&](size_t q) {
        const auto site = static_cast<size_t>(map[q]);
        return (site == 0 || bonds[site - 1] == 1.) && (site == bonds.size() || bonds[site] == 1.);
    };
    Check(!history.empty() && history != bonds, "unrouted gate test needs virtual history above the native bonds");
    Check(isolated(8) && sim.Untouched(8) && !isolated(0) && !isolated(3) && !isolated(4), "unrouted gate test needs one isolated qubit");

    // Qubit 8 is isolated and apart from qubit 4, whichever of the two the gate names first.
    for (const auto &[q0, q1] : {std::pair{8, 4}, std::pair{4, 8}})
    {
        sim.mapReads = sim.bondReads = 0;
        sim.RecordUnroutedGate(q0, q1);
        Check(sim.VirtualBonds() == history && sim.PredictedMap() == map, "an unrouted gate on an isolated qubit discarded the history");
        Check(sim.Untouched(8), "an unrouted gate on an isolated qubit was recorded as an entangling gate");
        Check(sim.mapReads == 1 && sim.bondReads == 1, "an unrouted gate read the native chain more than once");
    }

    // Qubits 0 and 3 are apart as well, but both carry bonds: nothing shows that the chain was left alone.
    sim.SaveState();
    sim.RecordUnroutedGate(0, 3);
    Check(sim.VirtualBonds().empty(), "an unrouted gate between entangled qubits kept the history");
    sim.RestoreState();
    Check(sim.VirtualBonds() == history, "restore lost the history an unrouted gate had discarded");

    // The history has to belong to the map the gate ran on.
    sim.CorruptMap();
    sim.RecordUnroutedGate(8, 4);
    Check(sim.VirtualBonds().empty() && !sim.Untouched(8), "an unrouted gate kept a history recorded on another map");
}

#ifdef __linux__
// The same through the GPU library, with the control in each basis state: the identity for |0>, the target gate
// for |1>. Whether the library skips the routing is its own choice; when it does, the history has to survive.
template <class Backend> static void IsolatedControlHistory(const char *cap, bool doublePrecision)
{
    for (bool one : {false, true})
    {
        HistoryProbe<Backend> sim;
        sim.Configure("use_double_precision", doublePrecision ? "true" : "false");
        sim.AllocateQubits(9);
        sim.Configure("mps_routing_virtual_bonds", "true");
        sim.Configure("matrix_product_state_max_bond_dimension", cap);
        sim.Configure("matrix_product_operator_max_bond_dimension", cap);
        sim.Initialize();
        sim.Reset(); // Marks the register as fresh, as in UnroutedGateHistory.
        sim.SetLookaheadDepth(3);
        sim.setGrowthFactorGate(1.);
        GrowVirtualHistory(sim);
        if (one)
            sim.ApplyX(8);
        const auto history = sim.VirtualBonds(), bonds = sim.NativeBonds();
        const auto map = sim.NativeMap();
        const auto before = sim.AllProbabilities();
        Check(!history.empty() && history != bonds, "isolated control test needs virtual history above the native bonds");
        sim.SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 8, 4), CF::CreateGate(Kind::kHadamardGateType, 8), CF::CreateGate(Kind::kCXGateType, 8, 4)});
        auto callbacks = sim.callbacks;
        sim.ApplyCX(8, 4);
        if (sim.callbacks == callbacks && sim.NativeMap() == map)
            Check(sim.NativeBonds() == bonds && sim.VirtualBonds() == history && sim.PredictedMap() == map && sim.Untouched(8),
                  "a controlled gate applied without routing discarded the routing history");
        else
            Check(sim.PredictedMap() == sim.NativeMap() && !sim.VirtualBonds().empty(), "routing an isolated control lost the routing history");
        const auto after = sim.AllProbabilities();
        for (size_t i = 0; i < before.size(); ++i)
            Check(std::abs(after[one ? i ^ (size_t{1} << 4) : i] - before[i]) < (doublePrecision ? 1e-10 : 1e-5),
                  "a controlled gate on an isolated control applied the wrong operation");

        // A coherent control has to be routed, on top of the history kept so far.
        callbacks = sim.callbacks;
        sim.ApplyH(8);
        sim.ApplyCX(8, 4);
        Check(sim.callbacks > callbacks && sim.GetGatesCounter() == 3, "routing did not resume after an isolated control");
        Check(sim.PredictedMap() == sim.NativeMap() && !sim.VirtualBonds().empty(), "routing after an isolated control lost the routing history");
    }
}
#endif

static void DecompositionAndFusionRanks(bool gpu = false)
{
    for (const char *method : {"matrix_product_state", "matrix_product_operator"})
    {
        auto raw = MakeRecording(method, gpu);
        auto reference = MakeRecording("statevector");
        raw->Configure("mps_routing_virtual_bonds", "true");
        if (gpu)
            raw->Configure("use_double_precision", "true");
        for (const auto &sim : {raw, reference})
        {
            sim->AllocateQubits(6);
            sim->Configure("matrix_product_state_max_bond_dimension", "64");
            sim->Initialize();
            sim->SetLookaheadDepth(2);
        }
        const std::vector<Op> ops{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kXGateType, 4), CF::CreateGate(Kind::kCCXGateType, 0, 4, 2),
                                  CF::CreateGate(Kind::kCSwapGateType, 0, 1, 5), CF::CreateGate(Kind::kCXGateType, 1, 3)};
        raw->SetUpcomingGates(ops);
        Circuits::OperationState state;
        for (size_t i = 0; i < ops.size(); ++i)
        {
            ops[i]->Execute(raw, state);
            ops[i]->Execute(reference, state);
            Check(raw->GetGatesCounter() == static_cast<long long>(i + 1), "decomposition advanced past its logical operation");
        }
        const auto actual = raw->AllProbabilities(), expected = reference->AllProbabilities();
        for (size_t i = 0; i < actual.size(); ++i)
            Check(std::abs(actual[i] - expected[i]) < 1e-10, "decomposition/routing changed the circuit result");
        raw->SetGatesCounter(0);
        Stats(raw).SetNotificationsForTest(false);
        raw->ApplyCCX(0, 4, 2);
        raw->ApplyCX(1, 3);
        Check(raw->GetGatesCounter() == 0, "decomposition enabled suppressed observers");
        Stats(raw).SetNotificationsForTest(true);
        raw->ApplyCSwap(0, 1, 5);
        Check(raw->GetGatesCounter() == 1, "decomposition failed to restore observer delivery");
    }

    auto raw = MakeRecording("matrix_product_state", gpu);
    auto fused = std::make_shared<RecordingSimulator>(raw);
    fused->AllocateQubits(6);
    fused->Initialize();
    fused->Configure("gate_fusion", "true");
    fused->SetLookaheadDepth(2);
    fused->SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 0, 2), CF::CreateGate(Kind::kSwapGateType, 1, 3)});
    const auto &routing = Stats(raw).installed;
    Check(routing.size() == 2, "isolated gates unexpectedly merged");
    const auto first = std::dynamic_pointer_cast<RoutingGateInfo>(routing[0]);
    const auto second = std::dynamic_pointer_cast<RoutingGateInfo>(routing[1]);
    const auto cx = first && !first->isSwap ? first : second;
    const auto swap = first && first->isSwap ? first : second;
    Check(cx && cx->schmidtRank == 2 && !cx->isSwap && swap && swap->isSwap, "fusion discarded single-gate rank/swap metadata");
    const auto &cxOperation = routing[first == cx ? 0 : 1];
    const auto copied = std::dynamic_pointer_cast<RoutingGateInfo>(cxOperation->Clone());
    Check(copied && copied->schmidtRank == 2, "routing metadata lost on clone");
    for (bool mpo : {false, true})
    {
        MPSDummySimulator predicted(6, mpo), actual(6, mpo);
        predicted.setGrowthFactorGate(1.);
        actual.setGrowthFactorGate(1.);
        predicted.SetCurrentBondDimensions({2, 2, 2, 2, 2});
        actual.SetCurrentBondDimensions({2, 2, 2, 2, 2});
        predicted.ApplyGate(cxOperation);
        actual.ApplyGate(CF::CreateGate(Kind::kCXGateType, 0, 2));
        Check(predicted.getCurrentBondDimensions() == actual.getCurrentBondDimensions(), "planner rank differs from the emitted native gate");
    }
}

static void AdaptiveRoutingReplay()
{
    const auto cx = [](size_t a, size_t b) { return CF::CreateGate(Kind::kCXGateType, a, b); };
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    for (bool mpo : {false, true})
    {
        MPSDummySimulator warm(6, mpo), inputs(6, mpo);
        const auto update = [&](auto change) {
            change(warm);
            change(inputs);
        };
        update([](auto &planner) {
            planner.SetRoutingCostModel(4, 1.);
            planner.SetCurrentBondDimensions({2, 3, 4, 2, 2});
        });
        const auto future = cx(5, 2);
        const auto measurement = std::static_pointer_cast<Circuits::MeasurementOperation<>>(CF::CreateMeasurement({{2, 0}}));
        std::vector<Op> suffix{cx(0, 5), future, measurement, cx(3, 0), cx(1, 4), cx(5, 0)};
        const auto alternate = std::vector<Op>{cx(0, 5), cx(0, 1), cx(3, 1), cx(2, 4)};
        const auto verify = [&](const std::vector<Op> &ops, int depth = 4, double incurred = 0., double incumbent = std::numeric_limits<double>::infinity()) {
            // 'inputs' has never planned a route. Each comparison starts from a fresh estimator.
            auto cold = inputs.Clone();
            double cost = incumbent, expected = incumbent;
            const auto position = warm.SelectMeetingPositionAdaptive(ops, 0, depth, depth - 1, incurred, cost);
            const auto reference = cold->SelectMeetingPositionAdaptive(ops, 0, depth, depth - 1, incurred, expected);
            Check(position == reference && cost == expected, "warm adaptive route or cost differs from a fresh estimator");
            return std::make_pair(reference, expected);
        };

        const auto original = verify(suffix);
        verify(suffix);
        Check(verify(alternate) != original, "alternate suffix must distinguish a stale adaptive route");
        Check(verify(suffix) == original, "alternating suffixes changed a repeated forecast");
        // Keep the window and gate addresses stable while the next directed interaction and projection change.
        future->SetQubit(0, 0);
        verify(suffix);
        measurement->SetQubit(0, 4);
        verify(suffix);
        suffix[2] = CF::CreateConditionalMeasurement(measurement, CF::CreateEqualCondition({0}, {true}));
        verify(suffix);
        suffix[2] = CF::CreateReset({1, 3});
        verify(suffix);
        verify(suffix, 3);
        verify(suffix);
        update([](auto &planner) { planner.SetRoutingMap({3, 1, 2, 5, 4, 0}); });
        verify(suffix);
        update([](auto &planner) { planner.SetCurrentBondDimensions({2, 2, 8, 3, 2}); });
        verify(suffix);
        update([](auto &planner) { planner.SetCurrentSiteRanks({1, 2, 1, 2, 1, 2}); });
        verify(suffix);
        update([](auto &planner) { planner.SetRoutingCostModel(2, 3.); });
        verify(suffix);
        update([](auto &planner) { planner.SetModelDisentangling(false); });
        const auto unbounded = verify(suffix);
        Check(verify(suffix, 4, 0., 0.).second == 0., "adaptive replay replaced a better incumbent");
        Check(verify(suffix, 4, 7., infinity).second > unbounded.second, "adaptive replay lost prior cost");
    }
}

static void NonGateRoutingFallbacks(bool gpu = false)
{
    for (bool fusion : {false, true})
        for (const char *method : {"matrix_product_state", "matrix_product_operator"})
        {
            const bool mpo = std::string(method) == "matrix_product_operator";
            for (bool channel : {false, true})
            {
                if (channel && !mpo)
                    continue;
                auto raw = MakeRecording(method, gpu);
                // The GPU defaults to fp32; the state is compared at 1e-10.
                if (gpu)
                    raw->Configure("use_double_precision", "true");
                auto sim = std::make_shared<RecordingSimulator>(raw);
                PrepareChain(*sim, method, fusion, 4);
                std::vector<Op> operations;
                if (channel)
                    operations.push_back(
                        std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{1, 3}, QuantumChannel::TwoQubitDepolarizing(0.2)));
                else
                {
                    operations.push_back(CF::CreateGate(Kind::kHadamardGateType, 1));
                    const auto cx = std::static_pointer_cast<Circuits::IGateOperation<>>(CF::CreateGate(Kind::kCXGateType, 1, 3));
                    operations.push_back(CF::CreateConditionalGate(cx, CF::CreateEqualCondition({0}, {false})));
                }
                operations.push_back(CF::CreateGate(Kind::kCXGateType, 0, 2));
                auto circuit = CF::CreateCircuit(operations);
                sim->SetUpcomingGates(operations);
                Circuits::OperationState state;
                state.AllocateBits(1);
                circuit->Execute(sim, state);
                sim->Flush();
                if (!gpu)
                    Check(Stats(raw).callbacks > 0, "non-gate routing test did not exercise the callback");

                auto reference = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, mpo ? SimulationType::kDensityMatrix : SimulationType::kStatevector);
                reference->AllocateQubits(4);
                reference->Initialize();
                Circuits::OperationState referenceState;
                referenceState.AllocateBits(1);
                circuit->Execute(reference, referenceState);
                const auto expected = reference->AllProbabilities(), actual = sim->AllProbabilities();
                Check(expected.size() == actual.size(), "fallback probability size mismatch");
                for (size_t i = 0; i < expected.size(); ++i)
                    Check(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) < 1e-10, "non-gate fallback changed the quantum state");
            }
        }

    MPSDummySimulator dummy(4);
    double cost = std::numeric_limits<double>::infinity();
    Check(dummy.FindBestMeetingPosition({}, 0, 2, 0, 0., cost) == -1, "empty lookahead returned a meeting position");
    const std::vector<Op> oneQubit{CF::CreateGate(Kind::kHadamardGateType, 1)};
    Check(dummy.FindBestMeetingPosition(oneQubit, 0, 2, 0, 0., cost) == -1, "empty two-qubit window returned a meeting position");
    const std::vector<Op> channel{std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{1, 3}, QuantumChannel::TwoQubitDepolarizing(0.2))};
    Check(dummy.FindBestMeetingPosition(channel, 0, 2, 0, 0., cost) == -1, "channel boundary returned a meeting position");
}

template <class Backend> struct AutomaticRoutingProbe : RecordingImmediate<Backend>
{
    size_t boundedCallbacks = 0, automaticInstalls = 0;
    std::vector<std::vector<long long>> initialMaps;

    AutomaticRoutingProbe()
    {
        auto original = this->meetingPositionCallback;
        this->meetingPositionCallback = [this, original](const auto &bonds) {
            const auto chosen = original(bonds);
            boundedCallbacks += bool(this->boundedRouting);
            return chosen;
        };
    }

    bool Bounded() const
    {
        return bool(this->boundedRouting);
    }

    bool Eligible() const
    {
        return this->UsesBoundedRouting();
    }

    auto PreparedOperations() const
    {
        return this->boundedRoutingOperations;
    }

    const void *PlannerAddress() const
    {
        return this->boundedRouting.get();
    }

    bool Automatic() const
    {
        return this->automaticRoutingDepth;
    }

    long long PreparedCap() const
    {
        return this->boundedRoutingCap;
    }

    auto NativeMap() const
    {
        return Backend::CurrentRoutingMap();
    }

    auto NativeBonds() const
    {
        return Backend::CurrentBondDimensions();
    }

    void SetAutomaticLookaheadDepth(int depth) override
    {
        ++automaticInstalls;
        Backend::SetAutomaticLookaheadDepth(depth);
    }

    void SetInitialQubitsMap(const std::vector<long long> &map) override
    {
        initialMaps.push_back(map);
        Backend::SetInitialQubitsMap(map);
    }

    long long Choose(size_t index)
    {
        this->SetGatesCounter(static_cast<long long>(index));
        const auto dimensions = NativeBonds();
        using Bond = QC::TensorNetworks::MPSSimulatorInterface::IndexType;
        const std::vector<Bond> nativeDimensions(dimensions.begin(), dimensions.end());
        return this->meetingPositionCallback(nativeDimensions);
    }
};

template <class Backend> struct AutomaticCloneInspection : Backend
{
    static bool Automatic(const Backend &sim)
    {
        return sim.*(&AutomaticCloneInspection::automaticRoutingDepth);
    }

    static bool Bounded(const Backend &sim)
    {
        return bool(sim.*(&AutomaticCloneInspection::boundedRouting));
    }

    static auto PreparedOperations(const Backend &sim)
    {
        return sim.*(&AutomaticCloneInspection::boundedRoutingOperations);
    }

    static const void *PlannerAddress(const Backend &sim)
    {
        return (sim.*(&AutomaticCloneInspection::boundedRouting)).get();
    }

    static auto NativeMap(const Backend &sim)
    {
        return (sim.*(&AutomaticCloneInspection::CurrentRoutingMap))();
    }
};

static std::vector<Op> AutomaticRoutingOperations(size_t n, bool noisy = false)
{
    std::vector<Op> ops{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kRyGateType, 2, 0, 0, .37),
                        CF::CreateGate(Kind::kCXGateType, 0, n - 1), CF::CreateGate(Kind::kCZGateType, 2, n - 2), CF::CreateGate(Kind::kCXGateType, n - 1, 1)};
    if (noisy)
    {
        ops.push_back(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{0}, QuantumChannel::AmplitudeDamping(.17)));
        ops.push_back(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{1, n - 2}, QuantumChannel::TwoQubitDepolarizing(.09)));
    }
    ops.push_back(CF::CreateGate(Kind::kCXGateType, 0, 3));
    return ops;
}

static void ConfigureExactAutomatic(ISimulator &sim, size_t n, bool optIn = true)
{
    if (optIn && sim.GetConfigMap().find("mps_routing_strategy") == sim.GetConfigMap().end())
        sim.Configure("mps_routing_strategy", "combined");
    sim.Configure("matrix_product_state_max_bond_dimension", "64");
    sim.Configure("matrix_product_operator_max_bond_dimension", "64");
    sim.Configure("matrix_product_state_truncation_threshold", "0");
    sim.Configure("matrix_product_operator_truncation_threshold", "0");
    sim.SetMultithreading(false);
    sim.AllocateQubits(n);
    sim.Initialize();
    sim.SetUseOptimalMeetingPosition(true);
}

template <class Backend> struct ProjectionSeedProbe : AutomaticRoutingProbe<Backend>
{
    mutable std::vector<double> seededBonds;

    void DeflateLiveBondDimensions(const std::vector<long long> &map, double *dims, size_t count, bool automaticLookahead) const override
    {
        Backend::DeflateLiveBondDimensions(map, dims, count, automaticLookahead);
        seededBonds.assign(dims, dims + count);
    }

    std::vector<double> Seed()
    {
        seededBonds.clear();
        this->SaveState();
        this->SetGatesCounter(0);
        this->ApplyCX(0, 6);
        this->RestoreState();
        Check(seededBonds.size() + 1 == this->nrQubits, "native routing callback did not seed the forecast");
        return seededBonds;
    }
};

static void ProjectedMpsRoutingSeed()
{
    for (const bool reset : {false, true})
    {
        ProjectionSeedProbe<Private::QCSimMPSSimulator> sim;
        ConfigureExactAutomatic(sim, 7);
        sim.Configure("matrix_product_state_truncation_threshold", "1e-12");
        // The product cut after site 4 separates a GHZ block from a Bell pair.
        sim.ApplyH(0);
        for (size_t q = 0; q < 4; ++q)
            sim.ApplyCX(q, q + 1);
        sim.ApplyH(5);
        sim.ApplyCX(5, 6);
        Check(sim.NativeBonds() == std::vector<double>{2., 2., 2., 2., 1., 2.}, "unexpected physical MPS ranks before projection");
        if (reset)
            sim.ApplyReset({2});
        else
            sim.Measure({2});
        const auto physical = sim.NativeBonds();
        Check(physical == std::vector<double>{1., 1., 1., 1., 1., 2.}, "MPS projection did not compress the GHZ block up to the product cut");
        sim.SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 0, 6), CF::CreateGate(Kind::kCXGateType, 1, 5)});
        sim.SetAutomaticLookaheadDepth(2);
        Check(sim.Seed() == physical, "MPS lookahead did not see the remote cuts reduced by the projection");
    }
}

static void ProjectedMpoRoutingSeed()
{
    for (const bool reset : {false, true})
    {
        ProjectionSeedProbe<Private::QCSimMPOSimulator> sim;
        ConfigureExactAutomatic(sim, 7);
        // A GHZ state on sites 0..2 gives the projection two rank-four neighbors.
        sim.ApplyH(0);
        sim.ApplyCX(0, 1);
        sim.ApplyCX(1, 2);
        // Two crossing Bell pairs give the independent cut between sites 4 and 5 rank 16.
        sim.ApplyH(3);
        sim.ApplyCX(3, 4);
        sim.ApplyH(5);
        sim.ApplyCX(5, 6);
        sim.ApplyCX(4, 5);
        sim.ApplyCX(5, 4);
        sim.ApplyCX(4, 5);
        const auto physical = sim.NativeBonds();
        Check(physical == std::vector<double>{4., 4., 1., 4., 16., 4.}, "unexpected physical MPO ranks before projection");
        if (reset)
            sim.ApplyReset({1});
        else
            sim.Measure({1});
        Check(sim.NativeBonds() == physical, "MPO projection did not retain the native tensor sizes");
        sim.SetUpcomingGates({CF::CreateGate(Kind::kCXGateType, 0, 6), CF::CreateGate(Kind::kCXGateType, 1, 5)});
        sim.SetLookaheadDepth(2);
        const auto analytical = sim.Seed();
        Check(analytical[0] < physical[0] && analytical[1] < physical[1] && std::equal(analytical.begin() + 2, analytical.end(), physical.begin() + 2),
              "explicit MPO forecast did not reduce only the cuts neighboring the projection");
        sim.SetAutomaticLookaheadDepth(0);
        Check(sim.Seed() == analytical, "bounded MPO routing changed its projection estimate");
        sim.SetAutomaticLookaheadDepth(2);
        Check(sim.Seed() == physical, "automatic MPO lookahead underestimated the below-cap cost of moving allocated tensors");
        sim.Configure("matrix_product_operator_max_bond_dimension", "0");
        Check(sim.Seed() == physical, "automatic MPO lookahead underestimated the cost of moving uncapped tensors");
        sim.Configure("matrix_product_operator_max_bond_dimension", "16");
        Check(sim.Seed() == analytical, "MPO lookahead ignored a saturated cut elsewhere in the same chain");
    }
}

template <class Backend> static void AutomaticRoutingSelection(size_t n, bool eligible)
{
    AutomaticRoutingProbe<Backend> sim;
    ConfigureExactAutomatic(sim, n, false);
    Check(sim.GetConfiguration("mps_routing_strategy") == "legacy", "legacy routing is not the default strategy");
    const auto ops = AutomaticRoutingOperations(n);
    sim.SetUpcomingGates(ops);
    Check(!sim.Bounded(), "bounded policy activated before automatic depth resolution");
    sim.SetAutomaticLookaheadDepth(0);
    Check(!sim.Eligible() && !sim.Bounded() && !sim.IsRoutingLookaheadEnabled(), "default legacy unexpectedly enabled bounded routing");
    sim.Configure("mps_routing_strategy", "combined");
    Check(sim.Eligible() == eligible && sim.IsRoutingLookaheadEnabled() == eligible, "automatic policy selected the wrong register-size branch");
    Check(!sim.Bounded() && !sim.PreparedOperations(), "routing settings eagerly constructed bounded metadata");
    sim.Configure("mps_routing_strategy", "legacy");
    Check(!sim.Bounded() && !sim.IsRoutingLookaheadEnabled(), "legacy strategy did not retain the native depth-zero router");
    sim.Configure("mps_routing_strategy", "combined");
    Check(sim.Eligible() == eligible, "combined strategy did not rebuild after legacy strategy");
    sim.SetLookaheadDepth(0);
    Check(!sim.Automatic() && !sim.Bounded() && !sim.IsRoutingLookaheadEnabled(), "explicit depth zero did not override automatic policy");
    sim.SetAutomaticLookaheadDepth(2);
    Check(!sim.Bounded() && sim.IsRoutingLookaheadEnabled(), "positive automatic depth replaced the existing adaptive router");
    sim.SetLookaheadDepth(2);
    Check(!sim.Automatic() && !sim.Bounded(), "explicit positive depth selected bounded routing");
    sim.SetUseOptimalMeetingPosition(false);
    sim.SetAutomaticLookaheadDepth(0);
    Check(!sim.Bounded() && !sim.IsRoutingLookaheadEnabled(), "automatic routing overrode explicit disable");
    sim.SetUseOptimalMeetingPosition(true);
    Check(sim.Eligible() == eligible, "routing re-enable did not restore the automatic policy");
    if (!eligible)
        return;
    sim.setGrowthFactorGate(.6);
    Check(!sim.Bounded(), "custom gate-growth model was ignored");
    sim.setGrowthFactorGate(.7);
    Check(sim.Eligible(), "default gate-growth model did not restore bounded eligibility");
    sim.Configure("mps_routing_virtual_bonds", "true");
    Check(!sim.Bounded(), "explicit virtual-bond model was ignored");
    sim.Configure("mps_routing_virtual_bonds", "false");
    Check(sim.Eligible(), "physical-rank model did not restore bounded eligibility");
    sim.Configure("matrix_product_state_max_bond_dimension", "32");
    sim.Configure("matrix_product_operator_max_bond_dimension", "32");
    Check(!sim.Bounded() && sim.Eligible(), "cap configuration eagerly constructed bounded planner");
    Check(sim.Choose(2) >= 0 && sim.Bounded() && sim.PreparedCap() == 32, "first routing query failed to build with current physical cap");
    sim.SetUpcomingGates({CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, n - 1)});
    Check(sim.Choose(0) == -1 && sim.Choose(1) >= 0, "replacement operation list retained stale planner indices");
    sim.SetUpcomingGates({});
    Check(!sim.Bounded(), "empty upcoming list retained a bounded planner");
    sim.SetUpcomingGates(ops);
    Check(!sim.Bounded() && sim.Eligible(), "restoring the operation list should retain lazy eligibility");
    sim.Clear();
    ConfigureExactAutomatic(sim, n);
    sim.SetUpcomingGates(ops);
    Check(!sim.Automatic() && !sim.Bounded(), "clear and reallocation retained an old automatic routing decision");
}

static void CheckAutomaticState(const std::shared_ptr<ISimulator> &actual, const std::shared_ptr<ISimulator> &expected, bool mpo)
{
    actual->Flush();
    expected->Flush();
    if (mpo)
    {
        // The dense QCSim backend exposes its full density through PartialTrace
        // over all qubits; GetDensityMatrix is an MPO extension.
        Eigen::MatrixXcd reference;
        if (expected->GetSimulationType() == SimulationType::kDensityMatrix)
        {
            Types::qubits_vector qubits(expected->GetNumberOfQubits());
            std::iota(qubits.begin(), qubits.end(), 0);
            reference = expected->PartialTrace(qubits);
        }
        else
            reference = expected->GetDensityMatrix(false);
        Check((actual->GetDensityMatrix(false) - reference).norm() < 1e-10, "automatic routing changed the mixed density matrix");
    }
    else
        for (size_t i = 0; i < (size_t(1) << actual->GetNumberOfQubits()); ++i)
            Check(std::abs(actual->Amplitude(i) - expected->Amplitude(i)) < 1e-10, "automatic routing changed the statevector");
}

template <class Backend> static void AutomaticRoutingLifecycle(size_t n)
{
    auto sim = std::make_shared<AutomaticRoutingProbe<Backend>>();
    ConfigureExactAutomatic(*sim, n);
    const auto ops = AutomaticRoutingOperations(n);
    sim->SetAutomaticLookaheadDepth(0);
    sim->SetUpcomingGates(ops);
    Circuits::OperationState state;
    state.AllocateBits(n);
    ops[0]->Execute(sim, state);
    const auto savedMap = sim->NativeMap();
    sim->SaveState();
    std::shared_ptr<ISimulator> clone = sim->Clone();
    auto &backendClone = dynamic_cast<Backend &>(*clone);
    Check(AutomaticCloneInspection<Backend>::Automatic(backendClone) && !AutomaticCloneInspection<Backend>::Bounded(backendClone),
          "clone should retain automatic routing without eager planner construction");
    for (size_t i = 1; i < ops.size(); ++i)
        ops[i]->Execute(sim, state);
    const auto completedMap = sim->NativeMap();
    const auto completedBonds = sim->NativeBonds();
    Check(sim->boundedCallbacks > 0, "automatic lifecycle test never called the bounded planner");
    for (size_t i = 1; i < ops.size(); ++i)
        ops[i]->Execute(clone, state);
    Check(AutomaticCloneInspection<Backend>::NativeMap(backendClone) == completedMap, "clone automatic routing diverged");
    CheckAutomaticState(sim, clone, sim->GetSimulationType() == SimulationType::kMatrixProductOperator);
    sim->RestoreState();
    sim->SetGatesCounter(1); // raw backend SaveState stores quantum state, not the circuit counter
    Check(sim->NativeMap() == savedMap && sim->Bounded(), "restore lost automatic planner or physical map");
    for (size_t i = 1; i < ops.size(); ++i)
        ops[i]->Execute(sim, state);
    Check(sim->NativeMap() == completedMap && sim->NativeBonds() == completedBonds, "restored automatic routing did not reseed actual state");
    sim->Reset();
    Check(sim->GetGatesCounter() == 0 && sim->Bounded(), "reset dropped prepared automatic routing");
    for (const auto &op : ops)
        op->Execute(sim, state);
    CheckAutomaticState(sim, clone, sim->GetSimulationType() == SimulationType::kMatrixProductOperator);
}

static void AutomaticFactoryFusionAndChannels()
{
    for (bool fusion : {false, true})
        for (bool mpo : {false, true})
            for (const char *strategy : {"combined", "legacy"})
            {
                const size_t n = mpo ? 6 : 12;
                auto sim = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim,
                                                              mpo ? SimulationType::kMatrixProductOperator : SimulationType::kMatrixProductState);
                auto reference = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, mpo ? SimulationType::kDensityMatrix : SimulationType::kStatevector);
                sim->Configure("gate_fusion", fusion ? "true" : "false");
                sim->Configure("mps_routing_strategy", strategy);
                ConfigureExactAutomatic(*sim, n);
                reference->Configure("gate_fusion", "false");
                reference->AllocateQubits(n);
                reference->Initialize();
                auto operations = AutomaticRoutingOperations(n, mpo);
                sim->SetUpcomingGates(operations);
                sim->SetAutomaticLookaheadDepth(0);
                Check(sim->IsRoutingLookaheadEnabled() == (std::string(strategy) == "combined"),
                      "factory/fusion wrapper did not forward automatic policy selection");
                Circuits::OperationState state;
                state.AllocateBits(n);
                for (size_t i = 0; i < operations.size(); ++i)
                {
                    operations[i]->Execute(sim, state);
                    operations[i]->Execute(reference, state);
                    Check(sim->GetGatesCounter() == static_cast<long long>(i + 1), "fusion/channel automatic counter advanced incorrectly");
                }
                CheckAutomaticState(sim, reference, mpo);
                std::shared_ptr<ISimulator> clone = sim->Clone();
                Check(clone->IsRoutingLookaheadEnabled() == sim->IsRoutingLookaheadEnabled(), "factory clone lost automatic selection");
                CheckAutomaticState(clone, reference, mpo);
            }
}

template <class Backend> static void AutomaticFusedSwap(size_t n)
{
    auto raw = std::make_shared<AutomaticRoutingProbe<Backend>>();
    auto sim = std::make_shared<RecordingSimulator>(raw);
    sim->Configure("gate_fusion", "true");
    ConfigureExactAutomatic(*sim, n);
    sim->SetAutomaticLookaheadDepth(0);
    const std::vector<Op> ops{CF::CreateGate(Kind::kCXGateType, 0, n - 1), CF::CreateGate(Kind::kCXGateType, n - 1, 0),
                              CF::CreateGate(Kind::kCXGateType, 0, n - 1), CF::CreateGate(Kind::kCXGateType, 0, 3)};
    raw->ApplyH(0);
    sim->SetUpcomingGates(ops);
    auto map = raw->NativeMap();
    const auto bonds = raw->NativeBonds();
    Circuits::OperationState state;
    for (size_t i = 0; i < 3; ++i)
        ops[i]->Execute(sim, state);
    sim->Flush();
    std::swap(map[0], map[n - 1]);
    Check(raw->NativeMap() == map && raw->NativeBonds() == bonds, "automatic fused exact SWAP did not relabel native state");
    Check(raw->boundedCallbacks == 0 && sim->GetGatesCounter() == 3, "automatic fused exact SWAP routed or advanced incorrectly");
    ops.back()->Execute(sim, state);
    sim->Flush();
    Check(raw->boundedCallbacks > 0 && sim->GetGatesCounter() == 4, "routing after fused SWAP lost automatic callback/index");
    const size_t expected = size_t(1) << (n - 1);
    Check(std::abs(sim->Probability(0) - .5) < 1e-10 && std::abs(sim->Probability(expected) - .5) < 1e-10,
          "routing after fused SWAP did not reseed actual relabeled state");
}

struct AutomaticNetworkProbe : Network::SimpleDisconnectedNetwork<>
{
    using SimpleDisconnectedNetwork::OptimizeMPSInitialQubitsMap;
    using SimpleDisconnectedNetwork::SimpleDisconnectedNetwork;
};

template <class Backend> static void AutomaticNetworkLayoutParity(size_t n)
{
    for (bool fusion : {false, true})
    {
        std::vector<std::vector<long long>> layouts;
        for (const char *strategy : {"legacy", "combined"})
        {
            auto raw = std::make_shared<AutomaticRoutingProbe<Backend>>();
            std::shared_ptr<ISimulator> sim = std::make_shared<RecordingSimulator>(raw);
            sim->Configure("gate_fusion", fusion ? "true" : "false");
            sim->Configure("mps_routing_strategy", strategy);
            ConfigureExactAutomatic(*sim, n);
            AutomaticNetworkProbe net(Types::qubits_vector{n}, std::vector<size_t>{n});
            net.Configure("matrix_product_state_max_bond_dimension", "64");
            net.Configure("matrix_product_operator_max_bond_dimension", "64");
            net.SetInitialQubitsMapOptimization(true);
            net.SetMPSOptimizeSwaps(true);
            for (int repeat = 0; repeat < 2; ++repeat)
            {
                auto circuit = CF::CreateCircuit(AutomaticRoutingOperations(n));
                net.OptimizeMPSInitialQubitsMap(sim, circuit, n);
                Check(raw->automaticInstalls == size_t(repeat + 1), "SimpleDisconnectedNetwork did not resolve automatic depth");
                Check(raw->Eligible() == (std::string(strategy) == "combined") && !raw->Bounded(), "network automatic branch was not kept lazy");
                Check(raw->initialMaps.size() == size_t(repeat + 1), "network skipped initial-map installation");
                if (std::string(strategy) == "legacy")
                    layouts.push_back(raw->initialMaps.back());
                else
                    Check(raw->initialMaps.back() == layouts[repeat], "combined strategy changed the current initial map on fresh/reused simulator");
                sim->Reset();
            }
            std::shared_ptr<ISimulator> clonedRaw = raw->Clone();
            std::shared_ptr<ISimulator> cloned = std::make_shared<RecordingSimulator>(clonedRaw);
            cloned->Configure("gate_fusion", fusion ? "true" : "false");
            auto circuit = CF::CreateCircuit(AutomaticRoutingOperations(n));
            net.OptimizeMPSInitialQubitsMap(cloned, circuit, n);
            auto map = AutomaticCloneInspection<Backend>::NativeMap(dynamic_cast<Backend &>(*clonedRaw));
            if (std::string(strategy) == "legacy")
                layouts.push_back(map);
            else
                Check(map == layouts[2], "combined strategy changed initial layout after backend cloning");
        }
    }
}

// A circuit on a line of qubits that does not run in index order, as one laid out on a device. The network places
// the qubits along the line, which needs no swap, and orders the operations for the chain in those places: the same
// order, and the same state, as for the circuit written on index neighbours.
// The qubit at each place of a line through a register: the indices in steps of `step`, which shares no factor with
// their number (0 5 10 3 8 1 ... for twelve qubits in steps of five).
static std::vector<size_t> DeviceLine(size_t n, size_t step)
{
    std::vector<size_t> at(n);
    for (size_t i = 0; i < n; ++i)
        at[i] = i * step % n;
    return at;
}

// Gates and sampled channels between neighbours of the line `at`, or of the chain in index order.
static std::vector<Op> LineOperations(const std::vector<size_t> &at, bool line)
{
    const size_t n = at.size();
    const auto q = [&](size_t place) { return line ? at[place] : place; };
    std::vector<Op> ops;
    for (size_t i = 0; i < n; ++i)
        ops.push_back(CF::CreateGate(Kind::kRyGateType, q(i), 0, 0, .3 + .1 * static_cast<double>(i)));
    for (size_t layer = 0; layer < 4; ++layer)
    {
        for (size_t i = layer % 2; i + 1 < n; i += 2)
        {
            ops.push_back(CF::CreateGate(Kind::kCXGateType, q(i), q(i + 1)));
            ops.push_back(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q(i)}, QuantumChannel::AmplitudeDamping(.05)));
        }
        // from the far end, so that the circuit as listed jumps along the chain
        for (size_t i = n; i-- > 0;)
            ops.push_back(CF::CreateGate(Kind::kRzGateType, q(i), 0, 0, .2 + .05 * static_cast<double>(i)));
    }
    return ops;
}

template <class Backend> static void DeviceLineLayout(size_t n, bool mpo)
{
    const std::vector<size_t> at = DeviceLine(n, 5);
    std::vector<long long> identity(n), along(n);
    std::iota(identity.begin(), identity.end(), 0);
    for (size_t i = 0; i < n; ++i)
        along[at[i]] = static_cast<long long>(i);
    const auto operations = [&](bool line) { return LineOperations(at, line); };

    std::vector<std::vector<size_t>> orders;
    for (bool line : {false, true})
    {
        auto raw = std::make_shared<AutomaticRoutingProbe<Backend>>();
        std::shared_ptr<ISimulator> sim = std::make_shared<RecordingSimulator>(raw);
        sim->Configure("gate_fusion", "false");
        ConfigureExactAutomatic(*sim, n);
        AutomaticNetworkProbe net(Types::qubits_vector{n}, std::vector<size_t>{n});
        net.Configure("matrix_product_state_max_bond_dimension", "64");
        net.Configure("matrix_product_operator_max_bond_dimension", "64");
        net.SetInitialQubitsMapOptimization(true);
        net.SetMPSOptimizeSwaps(true);
        const auto given = operations(line);
        auto circuit = CF::CreateCircuit(given);
        net.OptimizeMPSInitialQubitsMap(sim, circuit, n);
        Check(!raw->initialMaps.empty(), "the network installed no layout for a chain");
        Check(raw->initialMaps.back() == (line ? along : identity),
              line ? "the qubits of a line were not placed along it" : "a chain in index order was given another layout");

        // The place, in the circuit as given, of each operation of the circuit the network left.
        std::vector<size_t> order;
        for (const auto &op : circuit->GetOperations())
            order.push_back(static_cast<size_t>(std::find(given.begin(), given.end(), op) - given.begin()));
        Check(order.size() == given.size() && *std::max_element(order.begin(), order.end()) < given.size(),
              "the layout pass replaced an operation of the circuit");
        orders.push_back(order);

        // Run as ordered: no qubit moves, and on the operator the state is that of the circuit as given.
        auto reference = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, SimulationType::kDensityMatrix);
        reference->Configure("gate_fusion", "false");
        reference->AllocateQubits(n);
        reference->Initialize();
        Circuits::OperationState state, referenceState;
        state.AllocateBits(n);
        referenceState.AllocateBits(n);
        for (const auto &op : circuit->GetOperations())
            op->Execute(sim, state);
        sim->Flush();
        Check(raw->NativeMap() == raw->initialMaps.back(), line ? "a circuit on a line was routed with swaps" : "a chain in index order was routed");
        if (mpo)
        {
            for (const auto &op : given)
                op->Execute(reference, referenceState);
            CheckAutomaticState(sim, reference, true);
        }
    }
    std::vector<size_t> listed(orders[0].size());
    std::iota(listed.begin(), listed.end(), size_t{0});
    Check(orders[0] != listed, "the chain order left a jumping circuit as it was listed");
    Check(orders[0] == orders[1], "a line out of index order is not ordered as the same chain in index order");
}

// Below the sizes at which the network plans a layout. With a bond limit under 32 on a register of twelve routed
// qubits or more, a line out of index order still gets its qubits placed along it and its operations ordered
// along it (`placed`). A smaller register is left alone, and so is a chain in index order, as before.
template <class Backend> static void DeviceLineBelowPlanning(size_t n, size_t step, const char *bondLimit, bool placed, Circuits::ChainOrder chain)
{
    const std::vector<size_t> at = DeviceLine(n, step);
    std::vector<long long> along(n);
    for (size_t i = 0; i < n; ++i)
        along[at[i]] = static_cast<long long>(i);
    for (bool line : {false, true})
    {
        auto raw = std::make_shared<AutomaticRoutingProbe<Backend>>();
        std::shared_ptr<ISimulator> sim = std::make_shared<RecordingSimulator>(raw);
        sim->Configure("gate_fusion", "false");
        ConfigureExactAutomatic(*sim, n);
        AutomaticNetworkProbe net(Types::qubits_vector{n}, std::vector<size_t>{n});
        net.Configure("matrix_product_state_max_bond_dimension", bondLimit);
        net.Configure("matrix_product_operator_max_bond_dimension", bondLimit);
        net.SetInitialQubitsMapOptimization(true);
        net.SetMPSOptimizeSwaps(true);
        const auto given = LineOperations(at, line);
        auto circuit = CF::CreateCircuit(given);
        net.OptimizeMPSInitialQubitsMap(sim, circuit, n);
        if (line && placed)
        {
            Check(raw->initialMaps.size() == 1 && raw->initialMaps.back() == along, "a line under a small bond limit was not placed along its qubits");
            const auto ordered = Circuits::ChainOrdered(CF::CreateCircuit(given), chain, &along);
            Check(ordered->GetOperations() != given && circuit->GetOperations() == ordered->GetOperations(),
                  "a line under a small bond limit was not ordered along its qubits");
        }
        else
        {
            Check(raw->initialMaps.empty(), line ? "a small register on a line was given a layout" : "a chain in index order was given a layout");
            Check(circuit->GetOperations() == given, "a circuit that gets no layout was reordered");
        }
        if (!line || placed)
        {
            Circuits::OperationState state;
            state.AllocateBits(n);
            const auto before = raw->NativeMap();
            for (const auto &op : circuit->GetOperations())
                op->Execute(sim, state);
            sim->Flush();
            Check(raw->NativeMap() == before, line ? "a circuit placed on its line was routed with swaps" : "a chain in index order was routed");
        }
    }
    // With the layout optimization off nothing is placed.
    auto raw = std::make_shared<AutomaticRoutingProbe<Backend>>();
    std::shared_ptr<ISimulator> sim = std::make_shared<RecordingSimulator>(raw);
    sim->Configure("gate_fusion", "false");
    ConfigureExactAutomatic(*sim, n);
    AutomaticNetworkProbe net(Types::qubits_vector{n}, std::vector<size_t>{n});
    net.Configure("matrix_product_state_max_bond_dimension", bondLimit);
    net.Configure("matrix_product_operator_max_bond_dimension", bondLimit);
    net.SetInitialQubitsMapOptimization(false);
    net.SetMPSOptimizeSwaps(true);
    auto circuit = CF::CreateCircuit(LineOperations(at, true));
    net.OptimizeMPSInitialQubitsMap(sim, circuit, n);
    Check(raw->initialMaps.empty(), "a line was placed although the layout optimization is off");
}

struct AutomaticFusionInspection : Private::FusionState
{
    static const ISimulator &Immediate(const Private::FusionState &sim)
    {
        return *(sim.*(&AutomaticFusionInspection::immediate_));
    }
};

static void AutomaticNetworkJobs()
{
    std::map<std::pair<bool, bool>, std::vector<long long>> initialMaps;
    for (bool fusion : {false, true})
        for (bool mpo : {false, true})
            for (const char *strategy : {"legacy", "combined"})
            {
                const size_t n = mpo ? 6 : 12;
                auto circuit = CF::CreateCircuit(AutomaticRoutingOperations(n, mpo));
                auto net = std::make_shared<Network::SimpleDisconnectedNetwork<>>(Types::qubits_vector{n}, std::vector<size_t>{n});
                net->SetInitialQubitsMapOptimization(true);
                net->SetMPSOptimizeSwaps(true);
                Circuits::Circuit<>::ExecuteResults results;
                std::mutex mutex;
                Network::ExecuteJob<> job(circuit, results, 1, n, n, n, SimulatorType::kQCSim,
                                          mpo ? SimulationType::kMatrixProductOperator : SimulationType::kMatrixProductState, mutex);
                job.network = net;
                job.optimiseMultipleShotsExecution = false;
                job.config.SetConfiguration("gate_fusion", fusion ? "true" : "false");
                job.config.SetConfiguration("mps_routing_strategy", strategy);
                job.config.SetConfiguration("matrix_product_state_max_bond_dimension", "64");
                job.config.SetConfiguration("matrix_product_operator_max_bond_dimension", "64");
                job.config.SetConfiguration("matrix_product_state_truncation_threshold", "0");
                job.config.SetConfiguration("matrix_product_operator_truncation_threshold", "0");
                bool ready = false;
                job.onSimulatorReady = [&](const ISimulator &sim) {
                    ready = true;
                    Check(sim.IsRoutingLookaheadEnabled() == (std::string(strategy) == "combined"),
                          "ExecuteJob failed to distinguish automatic combined/legacy branches");
                    const auto &raw = AutomaticFusionInspection::Immediate(dynamic_cast<const Private::FusionState &>(sim));
                    const auto map =
                        mpo ? AutomaticCloneInspection<Private::QCSimMPOSimulator>::NativeMap(dynamic_cast<const Private::QCSimMPOSimulator &>(raw))
                            : AutomaticCloneInspection<Private::QCSimMPSSimulator>::NativeMap(dynamic_cast<const Private::QCSimMPSSimulator &>(raw));
                    if (std::string(strategy) == "legacy")
                        initialMaps[{fusion, mpo}] = map;
                    else
                        Check(map == initialMaps.at({fusion, mpo}), "ExecuteJob changed initial layout with combined routing");
                };
                job.DoWork();
                Check(ready && !results.empty(), "automatic network job did not execute");
                auto reference = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, mpo ? SimulationType::kDensityMatrix : SimulationType::kStatevector);
                reference->AllocateQubits(n);
                reference->Initialize();
                Circuits::OperationState state;
                state.AllocateBits(n);
                for (const auto &op : circuit->GetOperations())
                    op->Execute(reference, state);
                CheckAutomaticState(job.optSim, reference, mpo);
            }
}

// Record both the selected meeting and the native map/counter used to choose it.
template <class Backend> struct RoutingSetterProbe : AutomaticRoutingProbe<Backend>
{
    std::vector<std::tuple<long long, long long, std::vector<long long>>> routes;

    RoutingSetterProbe()
    {
        auto original = this->meetingPositionCallback;
        this->meetingPositionCallback = [this, original](const auto &bonds) {
            const auto position = original(bonds);
            routes.emplace_back(this->upcomingGateIndex, position, this->NativeMap());
            return position;
        };
    }
};

static std::vector<Op> RoutingSetterOperations(size_t n)
{
    return {CF::CreateGate(Kind::kRyGateType, 0, 0, 0, .37), CF::CreateGate(Kind::kRzGateType, 0, 0, 0, .19), CF::CreateGate(Kind::kCXGateType, 0, n - 1),
            CF::CreateGate(Kind::kCXGateType, 2, n - 2),     CF::CreateGate(Kind::kSwapGateType, 1, n - 1),   CF::CreateGate(Kind::kCXGateType, 0, n - 2),
            CF::CreateGate(Kind::kCXGateType, 1, n - 1)};
}

static void ForceRoutingSetterRebuild(RecordingSimulator &sim)
{
    // With the cache already flushed, toggling fusion forces the old setter's
    // unconditional suffix preparation without executing any additional gate.
    sim.Configure("gate_fusion", "false");
    sim.Configure("gate_fusion", "true");
}

template <class Backend>
static void CheckRoutingSetterParity(const std::shared_ptr<RecordingSimulator> &actual, const std::shared_ptr<RoutingSetterProbe<Backend>> &raw,
                                     const std::shared_ptr<RecordingSimulator> &reference, const std::shared_ptr<RoutingSetterProbe<Backend>> &referenceRaw)
{
    actual->Flush();
    reference->Flush();
    Check(!raw->routes.empty() && raw->routes == referenceRaw->routes, "routing setter changed meeting positions, maps or callback indices");
    Check(actual->GetGatesCounter() == reference->GetGatesCounter() && raw->GetGatesCounter() == referenceRaw->GetGatesCounter(),
          "routing setter changed source/backend counters");
    Check(raw->NativeMap() == referenceRaw->NativeMap() && raw->NativeBonds() == referenceRaw->NativeBonds(), "routing setter changed final maps or ranks");
    if constexpr (std::is_same_v<Backend, Private::QCSimMPOSimulator>)
        Check((actual->GetDensityMatrix(false).array() == reference->GetDensityMatrix(false).array()).all(),
              "routing setter changed the exact density-matrix output");
    else
        Check(actual->GetStateVector() == reference->GetStateVector(), "routing setter changed the exact statevector output");
}

template <class Backend> static void InitialRoutingSetterReuse(size_t n)
{
    for (bool automatic : {false, true})
    {
        auto raw = std::make_shared<RoutingSetterProbe<Backend>>(), referenceRaw = std::make_shared<RoutingSetterProbe<Backend>>();
        auto sim = std::make_shared<RecordingSimulator>(raw), reference = std::make_shared<RecordingSimulator>(referenceRaw);
        const auto ops = RoutingSetterOperations(n);
        for (const auto &target : {sim, reference})
        {
            target->Configure("gate_fusion", "true");
            ConfigureExactAutomatic(*target, n);
            if (automatic)
                target->SetAutomaticLookaheadDepth(0);
            else
                target->SetLookaheadDepth(3);
            target->SetUpcomingGates(ops);
        }
        const auto installs = raw->installs, copied = raw->copied;
        auto update = [&](auto setter) {
            setter(*sim);
            setter(*reference);
            ForceRoutingSetterRebuild(*reference);
            Check(raw->installs == installs && raw->copied == copied, "initial setter redundantly reinstalled a valid routing plan");
            Check(sim->GetGatesCounter() == 0 && raw->GetGatesCounter() == 0, "initial setter advanced a gate counter");
        };
        for (int repeat = 0; repeat < 3; ++repeat)
        {
            update([](auto &target) { target.SetUseOptimalMeetingPosition(true); });
            update([&](auto &target) { target.SetLookaheadDepthWithHeuristic(automatic ? 0 : 1); });
            update([&](auto &target) { target.SetAutomaticLookaheadDepth(automatic ? 0 : 3); });
            if (!automatic)
                update([](auto &target) { target.SetLookaheadDepth(3); });
        }
        Circuits::OperationState state;
        state.AllocateBits(n);
        for (const auto &op : ops)
        {
            op->Execute(sim, state);
            op->Execute(reference, state);
        }
        CheckRoutingSetterParity(sim, raw, reference, referenceRaw);
        Check(sim->GetGatesCounter() == static_cast<long long>(ops.size()), "initial setter lost source operations");
    }
}

template <class Backend> static void RoutingSetterActivationTransitions(size_t n)
{
    auto raw = std::make_shared<RoutingSetterProbe<Backend>>(), referenceRaw = std::make_shared<RoutingSetterProbe<Backend>>();
    auto sim = std::make_shared<RecordingSimulator>(raw), reference = std::make_shared<RecordingSimulator>(referenceRaw);
    const auto ops = RoutingSetterOperations(n);
    for (const auto &target : {sim, reference})
    {
        target->Configure("gate_fusion", "true");
        ConfigureExactAutomatic(*target, n);
        target->SetUpcomingGates(ops);
    }
    auto update = [&](auto setter, bool active, bool automatic, bool bounded) {
        setter(*sim);
        setter(*reference);
        ForceRoutingSetterRebuild(*reference);
        Check(sim->IsRoutingLookaheadEnabled() == active && raw->Automatic() == automatic && raw->Eligible() == bounded && !raw->Bounded(),
              "routing setter lost manual/automatic or enabled/disabled semantics");
        Check(raw->installed.empty() != active, "routing activation transition left the wrong backend operation list");
    };
    update([](auto &target) { target.SetAutomaticLookaheadDepth(0); }, true, true, true);
    update([](auto &target) { target.SetLookaheadDepth(0); }, false, false, false);
    const auto installs = raw->installs;
    update([](auto &target) { target.SetLookaheadDepth(0); }, false, false, false);
    Check(raw->installs == installs, "inactive same-value setter reinstalled routing");
    update([](auto &target) { target.SetAutomaticLookaheadDepth(0); }, true, true, true);
    update([](auto &target) { target.SetUseOptimalMeetingPosition(false); }, false, true, false);
    update([](auto &target) { target.SetUseOptimalMeetingPosition(true); }, true, true, true);
    // Raising the heuristic depth calls the virtual manual-depth setter even
    // though lookahead stays active; a same-activation shortcut must forward it.
    update([](auto &target) { target.SetLookaheadDepthWithHeuristic(2); }, true, false, false);
    update([](auto &target) { target.SetAutomaticLookaheadDepth(0); }, true, true, true);
    update([](auto &target) { target.SetLookaheadDepthWithHeuristic(0); }, true, true, true);
    Circuits::OperationState state;
    state.AllocateBits(n);
    for (const auto &op : ops)
    {
        op->Execute(sim, state);
        op->Execute(reference, state);
    }
    CheckRoutingSetterParity(sim, raw, reference, referenceRaw);
}

template <class Backend> static void RoutingSetterInvalidPlanRecovery(size_t n)
{
    for (bool rewind : {false, true})
        for (int setter = 0; setter < 4; ++setter)
        {
            auto raw = std::make_shared<RoutingSetterProbe<Backend>>(), referenceRaw = std::make_shared<RoutingSetterProbe<Backend>>();
            auto sim = std::make_shared<RecordingSimulator>(raw), reference = std::make_shared<RecordingSimulator>(referenceRaw);
            const auto ops = RoutingSetterOperations(n);
            Circuits::OperationState state;
            state.AllocateBits(n);
            for (const auto &target : {sim, reference})
            {
                target->Configure("gate_fusion", "true");
                ConfigureExactAutomatic(*target, n);
                target->SetAutomaticLookaheadDepth(0);
                target->SetUpcomingGates(ops);
                ops.front()->Execute(target, state); // Only part of a prepared fused block.
                if (rewind)
                    target->SetGatesCounter(0); // Flush invalidates the plan before the setter.
            }
            if (rewind)
                Check(raw->installed.empty() && sim->GetGatesCounter() == 0, "rewind did not exercise an invalid plan at source zero");
            const auto installs = raw->installs;
            for (const auto &target : {sim, reference})
                switch (setter)
                {
                case 0:
                    target->SetUseOptimalMeetingPosition(true);
                    break;
                case 1:
                    target->SetLookaheadDepth(2);
                    break;
                case 2:
                    target->SetAutomaticLookaheadDepth(0);
                    break;
                case 3:
                    target->SetLookaheadDepthWithHeuristic(0);
                    break;
                }
            ForceRoutingSetterRebuild(*reference);
            Check(raw->installs > installs && !raw->installed.empty(), "setter failed to restore routing after a partial fused block or rewind");
            Check(sim->GetGatesCounter() == (rewind ? 0 : 1), "recovery setter changed the source counter");
            for (size_t i = rewind ? 0 : 1; i < ops.size(); ++i)
            {
                ops[i]->Execute(sim, state);
                ops[i]->Execute(reference, state);
            }
            CheckRoutingSetterParity(sim, raw, reference, referenceRaw);
            Check(sim->GetGatesCounter() == static_cast<long long>(ops.size()), "recovery setter lost source operations");
        }
}

template <class Backend> static void LazyBoundedRoutingAndSharing(size_t n)
{
    auto sim = std::make_shared<AutomaticRoutingProbe<Backend>>();
    ConfigureExactAutomatic(*sim, n);
    sim->SetAutomaticLookaheadDepth(0);
    const std::vector<Op> adjacent{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, 1), CF::CreateGate(Kind::kCZGateType, 2, 3),
                                   CF::CreateGate(Kind::kSwapGateType, 4, 5)};
    sim->SetUpcomingGates(adjacent);
    Check(sim->Eligible() && !sim->Bounded() && !sim->PreparedOperations(), "eligible zero-routing circuit eagerly prepared a planner");
    Circuits::OperationState state(n);
    for (const auto &op : adjacent)
        op->Execute(sim, state);
    Check(!sim->Bounded() && !sim->PreparedOperations() && sim->boundedCallbacks == 0, "adjacent-only execution or logical SWAP allocated a bounded planner");
    std::shared_ptr<ISimulator> unbuiltClone = sim->Clone();
    const auto &unbuiltBackend = dynamic_cast<const Backend &>(*unbuiltClone);
    Check(!AutomaticCloneInspection<Backend>::Bounded(unbuiltBackend) && !AutomaticCloneInspection<Backend>::PreparedOperations(unbuiltBackend),
          "cloning an unrouted circuit parsed its operation window");

    sim->Reset();
    const std::vector<Op> routed{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, n - 1),
                                 CF::CreateGate(Kind::kCXGateType, 1, n - 2)};
    sim->SetUpcomingGates(routed);
    routed[0]->Execute(sim, state);
    Check(!sim->Bounded() && !sim->PreparedOperations(), "single-qubit execution prepared the bounded planner");
    routed[1]->Execute(sim, state);
    const auto shared = sim->PreparedOperations();
    Check(sim->Bounded() && bool(shared) && sim->boundedCallbacks == 1, "first actual route did not lazily prepare exactly once");
    std::shared_ptr<ISimulator> clone = sim->Clone();
    auto &backend = dynamic_cast<Backend &>(*clone);
    Check(AutomaticCloneInspection<Backend>::PreparedOperations(backend) == shared && !AutomaticCloneInspection<Backend>::Bounded(backend),
          "native clone reparsed immutable operations or eagerly allocated scratch");
    routed[2]->Execute(sim, state);
    routed[2]->Execute(clone, state);
    Check(AutomaticCloneInspection<Backend>::Bounded(backend) && AutomaticCloneInspection<Backend>::PlannerAddress(backend) != sim->PlannerAddress(),
          "routed clones did not own independent planner scratch");
    Check(sim->PreparedOperations() == shared && AutomaticCloneInspection<Backend>::PreparedOperations(backend) == shared,
          "independent clone execution replaced shared immutable metadata");
    CheckAutomaticState(sim, clone, sim->GetSimulationType() == SimulationType::kMatrixProductOperator);
    Check(sim->NativeMap() == AutomaticCloneInspection<Backend>::NativeMap(backend), "shared-table clone changed selected routes");

    // Cap/depth changes alter evaluation, not the operation-derived table.
    sim->Configure("matrix_product_state_max_bond_dimension", "32");
    sim->Configure("matrix_product_operator_max_bond_dimension", "32");
    Check(!sim->Bounded() && sim->PreparedOperations() == shared, "cap change reparsed operation metadata");
    Check(sim->Choose(2) >= 0 && sim->PreparedCap() == 32 && sim->PreparedOperations() == shared, "lazy cap rebuild lost shared metadata or current cap");
    sim->SetLookaheadDepth(0);
    sim->SetAutomaticLookaheadDepth(0);
    Check(!sim->Bounded() && sim->PreparedOperations() == shared, "manual/automatic transition reparsed immutable metadata");
    sim->SetUpcomingGates(routed);
    Check(!sim->PreparedOperations() && AutomaticCloneInspection<Backend>::PreparedOperations(backend) == shared,
          "operation replacement leaked invalidation into a clone");
}

template <class Backend> static void InactiveRoutingViewLifetime(size_t n)
{
    auto raw = std::make_shared<RoutingSetterProbe<Backend>>(), referenceRaw = std::make_shared<RoutingSetterProbe<Backend>>();
    auto sim = std::make_shared<RecordingSimulator>(raw), reference = std::make_shared<RecordingSimulator>(referenceRaw);
    const std::vector<Op> ops{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, n - 1), CF::CreateGate(Kind::kCXGateType, 0, 2),
                              CF::CreateGate(Kind::kHadamardGateType, 3), CF::CreateGate(Kind::kCXGateType, 3, n - 2)};
    const auto signature = [](const auto &operations) {
        std::vector<std::tuple<Types::qubits_vector, double, bool>> result;
        for (const auto &operation : operations)
        {
            const auto info = std::dynamic_pointer_cast<RoutingGateInfo>(operation);
            Check(bool(info), "initial routing view did not contain fused metadata");
            result.emplace_back(operation->AffectedQubits(), info->schmidtRank, info->isSwap);
        }
        return result;
    };
    for (const auto &target : {sim, reference})
    {
        target->Configure("gate_fusion", "true");
        target->Configure("mps_routing_strategy", "legacy");
        ConfigureExactAutomatic(*target, n, false);
        target->SetLookaheadDepth(0);
        target->SetUpcomingGates(ops);
    }
    const auto installs = raw->installs;
    const auto initial = signature(sim->GetUpcomingRoutingOperations());
    Check(!initial.empty() && initial == signature(reference->GetUpcomingRoutingOperations()), "initial routing view changed");
    const auto data = sim->GetUpcomingRoutingOperations().data();
    Check(data == sim->GetUpcomingRoutingOperations().data() && raw->installs == installs && sim->GetGatesCounter() == 0 && raw->GetGatesCounter() == 0,
          "initial routing view was rebuilt, installed or advanced a counter");

    const auto checkInactiveRead = [&] {
        const auto source = sim->GetGatesCounter(), backend = raw->GetGatesCounter();
        const auto oldInstalls = raw->installs, flushes = raw->flushes;
        const auto emitted = sim->GetGateFusionStatistics().backendGates;
        for (int repeat = 0; repeat < 2; ++repeat)
            Check(sim->GetUpcomingRoutingOperations().empty(), "inactive mid-execution routing view exposed stale metadata");
        Check(sim->GetGatesCounter() == source && raw->GetGatesCounter() == backend && raw->installs == oldInstalls && raw->flushes == flushes &&
                  sim->GetGateFusionStatistics().backendGates == emitted,
              "inactive routing view flushed gates, installed a plan or changed counters");
    };
    Circuits::OperationState state(n);
    ops[0]->Execute(sim, state);
    ops[0]->Execute(reference, state);
    Check(sim->GetGatesCounter() == 1 && sim->GetGateFusionStatistics().backendGates == 0, "cached-view fixture has no pending partial block");
    checkInactiveRead();
    // These setters flush the partial block but do not activate routing. The
    // view must stay empty both with a retained cache and after invalidation.
    for (const auto &target : {sim, reference})
        target->setGrowthFactorGate(.7);
    checkInactiveRead();
    for (const auto &target : {sim, reference})
        target->Configure("matrix_product_state_max_bond_dimension", "64");
    checkInactiveRead();
    for (const auto &target : {sim, reference})
        target->SetLookaheadDepth(0);
    checkInactiveRead();

    const auto checkContinuation = [&] {
        sim->Flush();
        reference->Flush();
        Check(raw->NativeMap() == referenceRaw->NativeMap() && raw->NativeBonds() == referenceRaw->NativeBonds() && raw->routes == referenceRaw->routes &&
                  sim->GetGatesCounter() == reference->GetGatesCounter() && raw->GetGatesCounter() == referenceRaw->GetGatesCounter(),
              "routing-view read changed continuation maps, ranks, routes or counters");
        if constexpr (std::is_same_v<Backend, Private::QCSimMPOSimulator>)
            Check((sim->GetDensityMatrix(false).array() == reference->GetDensityMatrix(false).array()).all(),
                  "routing-view read changed continuation density matrix");
        else
            Check(sim->GetStateVector() == reference->GetStateVector(), "routing-view read changed continuation statevector");
    };
    for (size_t i = 1; i < ops.size(); ++i)
    {
        ops[i]->Execute(sim, state);
        ops[i]->Execute(reference, state);
    }
    checkContinuation();
    checkInactiveRead();
    sim->SetGatesCounter(0);
    Check(initial == signature(sim->GetUpcomingRoutingOperations()), "counter rewind failed to refresh the initial routing view");
    for (const auto &target : {sim, reference})
        target->Reset();
    Check(sim->GetGatesCounter() == 0 && initial == signature(sim->GetUpcomingRoutingOperations()), "reset failed to refresh the initial routing view");
    for (const auto &operation : ops)
    {
        operation->Execute(sim, state);
        operation->Execute(reference, state);
    }
    checkContinuation();
}

template <class Backend> static void SharedFusionPlanClone(size_t n)
{
    const bool mpo = std::is_same_v<Backend, Private::QCSimMPOSimulator>;
    const auto method = mpo ? SimulationType::kMatrixProductOperator : SimulationType::kMatrixProductState;
    for (bool fusion : {false, true})
        for (bool partial : {false, true})
        {
            auto sim = SimulatorsFactory::CreateSimulator(SimulatorType::kQCSim, method);
            sim->Configure("gate_fusion", fusion ? "true" : "false");
            ConfigureExactAutomatic(*sim, n);
            sim->SetAutomaticLookaheadDepth(0);
            const std::vector<Op> ops{CF::CreateGate(Kind::kHadamardGateType, 0), CF::CreateGate(Kind::kCXGateType, 0, n - 1),
                                      CF::CreateGate(Kind::kCXGateType, 0, 2), CF::CreateGate(Kind::kHadamardGateType, 3),
                                      CF::CreateGate(Kind::kCXGateType, 3, n - 2)};
            sim->SetUpcomingGates(ops);
            const auto initialRouting = sim->GetUpcomingRoutingOperations();
            Circuits::OperationState state(n);
            const size_t executed = partial ? 1 : 2;
            for (size_t i = 0; i < executed; ++i)
                ops[i]->Execute(sim, state);
            if (!partial)
                sim->Flush();
            const auto &sourceRaw = dynamic_cast<const Backend &>(AutomaticFusionInspection::Immediate(dynamic_cast<const Private::FusionState &>(*sim)));
            const auto prepared = AutomaticCloneInspection<Backend>::PreparedOperations(sourceRaw);
            // Clone performs the necessary Flush itself in the partial case.
            std::shared_ptr<ISimulator> clone = sim->Clone();
            const auto &cloneRaw = dynamic_cast<const Backend &>(AutomaticFusionInspection::Immediate(dynamic_cast<const Private::FusionState &>(*clone)));
            Check(sim->GetGatesCounter() == static_cast<long long>(executed) && clone->GetGatesCounter() == static_cast<long long>(executed),
                  "fusion clone changed the source cursor while flushing");
            Check(!AutomaticCloneInspection<Backend>::Bounded(cloneRaw), "fusion clone eagerly allocated mutable planner scratch");
            if (!partial)
            {
                Check(prepared && AutomaticCloneInspection<Backend>::PreparedOperations(cloneRaw) == prepared,
                      "valid-boundary fusion clone rebuilt its operation table");
                if (fusion)
                {
                    Check(sim->GetUpcomingRoutingOperations() == initialRouting && clone->GetUpcomingRoutingOperations() == initialRouting,
                          "active routing view became a suffix instead of retaining its indexed window");
                    Check(sim->GetUpcomingRoutingOperations().data() == clone->GetUpcomingRoutingOperations().data(),
                          "valid-boundary clone copied or rebuilt the immutable fusion routing plan");
                }
            }
            for (size_t i = executed; i < ops.size(); ++i)
            {
                ops[i]->Execute(sim, state);
                ops[i]->Execute(clone, state);
            }
            CheckAutomaticState(sim, clone, mpo);
            Check(sim->GetGatesCounter() == static_cast<long long>(ops.size()) && clone->GetGatesCounter() == sim->GetGatesCounter(),
                  "partial or valid clone continuation lost source operations");
            if (!partial)
            {
                if (fusion)
                    Check(sim->GetUpcomingRoutingOperations() == initialRouting && clone->GetUpcomingRoutingOperations() == initialRouting,
                          "completed active routing view lost its indexed window");
                // Readout clones must preserve the completed plan without any
                // further route or parser work, just as during shot sampling.
                const auto &finishedRaw = dynamic_cast<const Backend &>(AutomaticFusionInspection::Immediate(dynamic_cast<const Private::FusionState &>(*sim)));
                const auto finishedTable = AutomaticCloneInspection<Backend>::PreparedOperations(finishedRaw);
                std::shared_ptr<ISimulator> readout = sim->Clone();
                const auto &readoutRaw =
                    dynamic_cast<const Backend &>(AutomaticFusionInspection::Immediate(dynamic_cast<const Private::FusionState &>(*readout)));
                Check(AutomaticCloneInspection<Backend>::PreparedOperations(readoutRaw) == finishedTable &&
                          !AutomaticCloneInspection<Backend>::Bounded(readoutRaw),
                      "completed-circuit clone reparsed metadata or allocated scratch");
                Check(std::abs(readout->Probability(0) - sim->Probability(0)) < 1e-12, "readout clone changed probability");
                Check(!AutomaticCloneInspection<Backend>::Bounded(readoutRaw), "readout unexpectedly routed");
            }
        }
}

int main(int argc, char **argv)
{
    try
    {
#ifdef __linux__
        CachedGpuRoutingSettings<Private::GpuMPSSimulator>();
        CachedGpuRoutingSettings<Private::GpuMPOSimulator>();
        GpuMatrixHistoryWithoutPlugin<Private::GpuMPSSimulator>();
        GpuMatrixHistoryWithoutPlugin<Private::GpuMPOSimulator>();
        if (argc > 1 && std::string(argv[1]) == "--gpu")
        {
            if (!SimulatorsFactory::InitGpuLibraryWithMute())
                return 77;
            NonGateRoutingFallbacks(true);
            LocalFusionPairPlacement(true);
            VirtualHistoryBoundaries<Private::GpuMPSSimulator>("2");
            VirtualHistoryBoundaries<Private::GpuMPOSimulator>("4");
            RoutingHistoryRecovery<Private::GpuMPSSimulator>("2");
            RoutingHistoryRecovery<Private::GpuMPOSimulator>("4");
            UnroutedGateHistory<Private::GpuMPSSimulator>("2");
            UnroutedGateHistory<Private::GpuMPOSimulator>("4");
            DecompositionAndFusionRanks(true);
            for (bool doublePrecision : {false, true})
            {
                CompletedPairRouting(false, true, doublePrecision);
                CompletedPairRouting(true, true, doublePrecision);
                for (auto representation : {SwapRepresentation::Named, SwapRepresentation::Matrix})
                {
                    LogicalSwapHistory<Private::GpuMPSSimulator>("2", representation, doublePrecision);
                    LogicalSwapHistory<Private::GpuMPOSimulator>("4", representation, doublePrecision);
                }
                LogicalSwapHistory<Private::GpuMPOSimulator>("4", SwapRepresentation::Operator, doublePrecision);
                IsolatedControlHistory<Private::GpuMPSSimulator>("2", doublePrecision);
                IsolatedControlHistory<Private::GpuMPOSimulator>("4", doublePrecision);
                PhasedSwapHistory<Private::GpuMPSSimulator>("2", doublePrecision);
                PhasedSwapHistory<Private::GpuMPOSimulator>("4", doublePrecision);
                FusedMatrixSwapHistory<Private::GpuMPSSimulator>("2", doublePrecision);
                FusedMatrixSwapHistory<Private::GpuMPOSimulator>("4", doublePrecision);
                LogicalSwapFusion(true, doublePrecision);
            }
            std::cout << "GPU routing fallbacks, virtual history boundaries and inactive tracking passed\n";
            return 0;
        }
#endif
        RetryChannelFlush();
        BoundaryPlanning();
        CompletedPairRouting(false);
        CompletedPairRouting(true);
        GroupedBranchRouting();
        AdjacentBranchUpdates();
        CompletedPairRoutingSnapshots();
        RetainedWorkerShotRouting();
        LocalFusionPairPlacement();
        FusionWindowCapabilityFallback();
        LazyBoundedRoutingAndSharing<Private::QCSimMPSSimulator>(12);
        LazyBoundedRoutingAndSharing<Private::QCSimMPOSimulator>(6);
        InactiveRoutingViewLifetime<Private::QCSimMPSSimulator>(12);
        InactiveRoutingViewLifetime<Private::QCSimMPOSimulator>(6);
        SharedFusionPlanClone<Private::QCSimMPSSimulator>(12);
        SharedFusionPlanClone<Private::QCSimMPOSimulator>(6);
        InitialRoutingSetterReuse<Private::QCSimMPSSimulator>(12);
        InitialRoutingSetterReuse<Private::QCSimMPOSimulator>(6);
        RoutingSetterActivationTransitions<Private::QCSimMPSSimulator>(12);
        RoutingSetterActivationTransitions<Private::QCSimMPOSimulator>(6);
        RoutingSetterInvalidPlanRecovery<Private::QCSimMPSSimulator>(12);
        RoutingSetterInvalidPlanRecovery<Private::QCSimMPOSimulator>(6);
        AutomaticRoutingSelection<Private::QCSimMPSSimulator>(10, false);
        AutomaticRoutingSelection<Private::QCSimMPSSimulator>(11, true);
        AutomaticRoutingSelection<Private::QCSimMPSSimulator>(12, true);
        AutomaticRoutingSelection<Private::QCSimMPOSimulator>(6, true);
        AutomaticRoutingSelection<Private::QCSimMPOSimulator>(8, true);
        AutomaticRoutingSelection<Private::QCSimMPOSimulator>(9, false);
        ProjectedMpsRoutingSeed();
        ProjectedMpoRoutingSeed();
        AutomaticRoutingLifecycle<Private::QCSimMPSSimulator>(12);
        AutomaticRoutingLifecycle<Private::QCSimMPOSimulator>(6);
        AutomaticFactoryFusionAndChannels();
        AutomaticFusedSwap<Private::QCSimMPSSimulator>(12);
        AutomaticFusedSwap<Private::QCSimMPOSimulator>(6);
        AutomaticNetworkLayoutParity<Private::QCSimMPSSimulator>(12);
        AutomaticNetworkLayoutParity<Private::QCSimMPOSimulator>(6);
        DeviceLineLayout<Private::QCSimMPSSimulator>(12, false);
        DeviceLineLayout<Private::QCSimMPOSimulator>(6, true);
        DeviceLineBelowPlanning<Private::QCSimMPSSimulator>(12, 5, "16", true, Circuits::ChainOrder::kSampledChannels);
        DeviceLineBelowPlanning<Private::QCSimMPOSimulator>(6, 5, "16", true, Circuits::ChainOrder::kMixedState);
        DeviceLineBelowPlanning<Private::QCSimMPSSimulator>(8, 5, "64", false, Circuits::ChainOrder::kSampledChannels);
        DeviceLineBelowPlanning<Private::QCSimMPOSimulator>(4, 3, "64", false, Circuits::ChainOrder::kMixedState);
        AutomaticNetworkJobs();
        ChainPrefixDependencies();
        MultishotNetwork();
        FlushScopeAndRoutingSettings();
        FusedBoundariesDoNotWait();
        CallbackFallback();
        DeferredGatesKeepRouting();
        FiringConditionalKeepsRouting();
        AdaptiveRoutingReplay();
        NonGateRoutingFallbacks();
        VirtualHistoryBoundaries<Private::QCSimMPSSimulator>("2");
        VirtualHistoryBoundaries<Private::QCSimMPOSimulator>("4");
        AutomaticCheckpointHistory<Private::QCSimMPSSimulator>("2");
        AutomaticCheckpointHistory<Private::QCSimMPOSimulator>("4");
        RelabelPreparedRegister<Private::QCSimMPSSimulator>("2");
        RelabelPreparedRegister<Private::QCSimMPOSimulator>("4");
        RoutingHistoryRecovery<Private::QCSimMPSSimulator>("2");
        RoutingHistoryRecovery<Private::QCSimMPOSimulator>("4");
        UnroutedGateHistory<Private::QCSimMPSSimulator>("2");
        UnroutedGateHistory<Private::QCSimMPOSimulator>("4");
        DecompositionAndFusionRanks();
        for (auto representation : {SwapRepresentation::Named, SwapRepresentation::Matrix})
        {
            LogicalSwapHistory<Private::QCSimMPSSimulator>("2", representation);
            LogicalSwapHistory<Private::QCSimMPOSimulator>("4", representation);
        }
        LogicalSwapHistory<Private::QCSimMPOSimulator>("4", SwapRepresentation::Operator);
        LocalProductHistory<Private::QCSimMPSSimulator>("2");
        LocalProductHistory<Private::QCSimMPOSimulator>("4");
        MpsLocalFilterHistory();
        PhasedSwapHistory<Private::QCSimMPSSimulator>("2");
        PhasedSwapHistory<Private::QCSimMPOSimulator>("4");
        FusedMatrixSwapHistory<Private::QCSimMPSSimulator>("2");
        FusedMatrixSwapHistory<Private::QCSimMPOSimulator>("4");
        LogicalSwapFusion();
        std::cout << "Routing reuse, multishot snapshots, observers, flush scope, "
                     "fused boundaries, callback fallback, deferred gates and "
                     "conditional gates, virtual history boundaries and inactive tracking passed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
