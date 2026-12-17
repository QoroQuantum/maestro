#pragma once
#include "MPSDummySimulator.h"
#include "../Fusion/MatrixOperationBatch.h"
#include "RoutingConfig.h"
#include "TensorFactors.h"
#include <cmath>
#include <complex>
#include <optional>
#include <utility>

namespace Simulators::Private
{
// CPU and GPU adapters supply native maps and bonds; all history and planning
// policy lives here so a boundary has identical semantics on both backends.
template <class Backend> class TensorChainRouting : public Backend, public IPairRoutingHints, public MatrixOperationBatch
{
  protected:
    TensorStatistics statistics;

    virtual bool HasBatchApi() const = 0;
    virtual void ApplyUnitaryBatch(const std::vector<Operation> &batch) = 0;

    bool CanBatch() const final
    {
        return !trackPeakBond && !statistics.observingCuts && upcomingGates.empty() && !this->HasObserversOtherThan(this->gateCounterObserver.get()) &&
               configuration.GetConfiguration("reproducible_trajectory") != "true" && HasBatchApi();
    }

    bool QueueGate(const FusionGate *original, const Types::qubits_vector &targets, const Eigen::MatrixXcd &matrix) final
    {
        if (!collecting)
            return false;
        Operation op{original ? original->Targets() : targets, original ? original->Matrix() : matrix};
        const auto &sites = op.targets;
        if (sites.empty() || sites.size() > 2 || !(this->NormDeviation(op.matrix) <= 1.e-13))
        {
            FlushBatch();
            return false;
        }
        if (sites.size() == 2)
        {
            // Moving or relabeling a site would invalidate the map used for
            // the next admission. Keep these operations on the scalar path.
            const auto map = CurrentRoutingMap();
            if (map.size() != nrQubits || std::abs(map[sites[0]] - map[sites[1]]) != 1 || PairMatrixAction(op.matrix) != MapCheck::None)
            {
                FlushBatch();
                return false;
            }
        }
        operations.push_back(std::move(op));
        this->NotifyObservers(operations.back().targets);
        return true;
    }

    void ApplyBatch(const std::vector<Operation> &batch) final
    {
        try
        {
            ApplyUnitaryBatch(batch);
        }
        catch (...)
        {
            InvalidateDummyHistory();
            MarkAllTouched();
            throw;
        }
        statistics.batchedGates += batch.size();
        for (const auto &op : batch)
            if (op.targets.size() == 2)
                RecordExecutedTwoQubitGate(op.targets[0], op.targets[1], false, EffectiveSchmidtRank(op.matrix));
    }

    bool nativePairHints = false;
    bool trackPeakBond = true;

    using Backend::configuration;
    using Backend::nrQubits;
    using Backend::RefreshRoutingCallback;
    using Backend::upcomingGateIndex;
    using Backend::upcomingGates;

    explicit TensorChainRouting(bool isOperatorChain, bool relabelSwaps = false) : operatorChain(isOperatorChain), swapGatesRelabelQubits(relabelSwaps)
    {
    }

    // Match scale * SWAP exactly. Even a small relative phase can require a tensor update.
    static bool IsExactSwapMatrix(const Eigen::Matrix4cd &gate, std::complex<double> scale = 1.)
    {
        if (scale == 0. || !std::isfinite(scale.real()) || !std::isfinite(scale.imag()))
            return false;
        for (Eigen::Index row = 0; row < 4; ++row)
            for (Eigen::Index col = 0; col < 4; ++col)
            {
                const Eigen::Index swapped = ((col & 1) << 1) | (col >> 1);
                if (gate(row, col) != (row == swapped ? scale : 0.))
                    return false;
            }
        return true;
    }

    virtual std::vector<long long> CurrentRoutingMap() const = 0;
    virtual std::vector<double> CurrentBondDimensions() const = 0;
    const bool operatorChain;
    bool swapGatesRelabelQubits;

  public:
    bool SwapGatesRelabelQubits() const override
    {
        return swapGatesRelabelQubits;
    }

    bool IsRoutingLookaheadEnabled() const override
    {
        return useOptimalMeetingPosition && lookaheadDepth > 0 && lookaheadDepth != std::numeric_limits<int>::max() && nrQubits > 1 &&
               CurrentRoutingMap().size() == nrQubits;
    }

    void SetLookaheadDepth(int depth) override
    {
        lookaheadDepth = depth;
        RefreshRoutingSettings();
        RefreshRoutingCallback();
    }

    void SetLookaheadDepthWithHeuristic(int depth) override
    {
        lookaheadDepthWithHeuristic = depth;
        if (lookaheadDepth < depth)
            SetLookaheadDepth(depth);
    }

    double getGrowthFactorSwap() const override
    {
        return growthFactorSwap;
    }

    double getGrowthFactorGate() const override
    {
        return growthFactorGate;
    }

    void setGrowthFactorSwap(double factor) override
    {
        growthFactorSwap = factor;
        if (dummySim)
            dummySim->setGrowthFactorSwap(factor);
    }

    void setGrowthFactorGate(double factor) override
    {
        growthFactorGate = factor;
        if (dummySim)
            dummySim->setGrowthFactorGate(factor);
    }

    void SetUpcomingGates(const std::vector<std::shared_ptr<Circuits::IOperation<double>>> &gates) override
    {
        midCircuitProjection.reset();
        // GPU placement uses the physical cap by default. A terminal readout
        // cannot lower the cost of a later gate, so keep that same cost model
        // during evolution. QCSim also uses projection-only checkpoint windows
        // to carry virtual bond estimates into a later suffix.
        if (this->GetType() == SimulatorType::kGpuSim)
        {
            midCircuitProjection = RoutingConfig::ContainsMidCircuitDisentangling(gates, liveUntouched, liveSiteRank);
            upcomingHasDisentangle = *midCircuitProjection;
        }
        else
            upcomingHasDisentangle = RoutingConfig::ContainsDisentanglingOperations(gates);
        RefreshRoutingSettings(true);
        // A qubit no entangling operation has acted on is a product state, so crossing it costs no bond: the idle
        // sites of a sparse register, and ancillas before their first gate. Taken into account for circuits that
        // measure or reset before their end, where it was measured (rotated memories sampled from a checkpoint ran
        // 12% to 43% faster at half the peak bond); on unitary circuits it only reshuffled the routing. Only the
        // lookahead reads the ranks: with routing off the circuit is not even scanned.
        if (TracksDisentangling() && upcomingHasDisentangle && useOptimalMeetingPosition && (lookaheadDepth != 0 || IsRoutingLookaheadEnabled()))
        {
            if (!midCircuitProjection)
                midCircuitProjection = RoutingConfig::ContainsMidCircuitDisentangling(gates, liveUntouched, liveSiteRank);
            if (*midCircuitProjection)
                StartUntouchedAsProducts();
        }
        Backend::SetUpcomingGates(gates);
    }

    bool UsesPairHints() const override
    {
        return nativePairHints;
    }

    size_t GetCurrentMaxBondDimension() const override
    {
        // Zero already means unavailable to the reporting layer.
        return trackPeakBond ? curMaxBondDim : 0;
    }

  protected:
    const char *MaxBondDimensionConfigKey() const
    {
        return operatorChain && configuration.IsSet("matrix_product_operator_max_bond_dimension") ? "matrix_product_operator_max_bond_dimension"
                                                                                                  : "matrix_product_state_max_bond_dimension";
    }

    MPSDummySimulator::IndexType EffectiveLookaheadMaxBondDimension(size_t nQ, MPSDummySimulator::IndexType cap) const
    {
        return virtualBondsEnabled ? MPSDummySimulator::EffectiveLookaheadMaxBondDimension(nQ, operatorChain, cap) : cap;
    }

    MPSDummySimulator::IndexType EffectiveLookaheadMaxBondDimension(size_t nQ) const
    {
        return EffectiveLookaheadMaxBondDimension(nQ, physicalBondCap);
    }

    // Called when configuration, register size or lookahead changes, never on
    // the gate hot path. Invalidation retains memoized plans: their keys include
    // the full map, bond estimates and upcoming gate window.
    void RefreshRoutingSettings(bool windowChanged = false)
    {
        const auto cap = configuration.GetConfigurationAsInt(MaxBondDimensionConfigKey());
        const bool explicitEnabled = RoutingConfig::VirtualBondsEnabled(configuration);
        const bool enabled = explicitEnabled || (TracksDisentangling() && upcomingHasDisentangle && RoutingConfig::VirtualBondsAutoAllowed(configuration));
        const double weight = RoutingConfig::TruncationWeight(configuration);
        const bool tracking = enabled && useOptimalMeetingPosition && lookaheadDepth > 0 && lookaheadDepth != std::numeric_limits<int>::max() && nrQubits > 1 &&
                              cap > 0 && MPSDummySimulator::EffectiveLookaheadMaxBondDimension(nrQubits, operatorChain, cap) > cap;
        if (cap != physicalBondCap || explicitEnabled != explicitVirtualBondsEnabled || enabled != virtualBondsEnabled || tracking != trackVirtualBonds ||
            weight != truncationWeight)
        {
            // Detaching the gate window does not change the tensors. Keep
            // their uncapped estimates until another compatible window is
            // installed, or an operation changes the state in between.
            if (windowChanged && trackVirtualBonds && !tracking && dummyHistoryValid)
            {
                inactiveBondDims = dummySim->getCurrentBondDimensions();
                dummyHistoryValid = false;
            }
            else if (!windowChanged)
                InvalidateDummyHistory();
        }
        physicalBondCap = cap;
        explicitVirtualBondsEnabled = explicitEnabled;
        virtualBondsEnabled = enabled;
        truncationWeight = weight;
        trackVirtualBonds = tracking;
        if (dummySim)
            ConfigureDummy();
        if (tracking && !inactiveBondDims.empty())
            RestoreDummyHistory(std::exchange(inactiveBondDims, {}));
    }

    bool ShouldTrackVirtualBonds() const
    {
        return trackVirtualBonds;
    }

    void InvalidateDummyHistory() noexcept
    {
        dummyHistoryValid = false;
        inactiveBondDims.clear();
    }

    void ValidateDummyHistoryMap() noexcept
    {
        if (!trackVirtualBonds || !dummyHistoryValid || !dummySim)
            return;
        try
        {
            if (dummySim->getQubitsMap() != CurrentRoutingMap())
                InvalidateDummyHistory();
        }
        catch (...)
        {
            InvalidateDummyHistory();
        }
    }

    void SetSwapGatesRelabelQubits(bool enabled)
    {
        if (swapGatesRelabelQubits == enabled)
            return;
        swapGatesRelabelQubits = enabled;
        InvalidateDummyHistory();
        if (dummySim)
            ConfigureDummy();
    }

    void ConfigureDummy()
    {
        dummySim->SetSwapGatesRelabelQubits(swapGatesRelabelQubits);
        dummySim->SetModelDisentangling(TracksDisentangling());
        dummySim->SetMaxBondDimension(EffectiveLookaheadMaxBondDimension(dummySim->getNrQubits()));
        dummySim->SetRoutingCostModel(virtualBondsEnabled ? physicalBondCap : 0, truncationWeight);
        dummySim->setGrowthFactorGate(growthFactorGate);
        dummySim->setGrowthFactorSwap(growthFactorSwap);
    }

    void EnsureDummySimulator(size_t nQ)
    {
        if (!dummySim || dummySim->getNrQubits() != nQ)
        {
            dummySim = std::make_unique<MPSDummySimulator>(nQ, operatorChain);
            InvalidateDummyHistory();
            ConfigureDummy();
        }
    }

    virtual void DeflateLiveBondDimensions(const std::vector<long long> & /*map*/, double * /*dims*/, size_t /*count*/,
                                           bool /*automaticLookahead*/ = false) const
    {
    }

    // A logical SWAP exchanged the states of two qubits: a backend that keeps more per-qubit routing state than
    // the site ranks exchanges it here.
    virtual void ExchangeTrackedStates(Types::qubit_t /*q0*/, Types::qubit_t /*q1*/) noexcept
    {
    }

    // Whether the backend reports the qubits its measurements and resets collapse (RecordDisentangledQubits), so
    // that the site ranks follow the state. Only then do measurements and resets enter the routing model and
    // switch its overflow pricing on.
    virtual bool TracksDisentangling() const
    {
        return false;
    }

    // Ranks of a state nothing is known about: every site may be entangled.
    void EnsureLiveSiteRanks()
    {
        if (nrQubits > 0 && liveSiteRank.size() != nrQubits)
        {
            liveSiteRank.assign(nrQubits, operatorChain ? 4. : 2.);
            liveUntouched.assign(nrQubits, 0);
        }
    }

    // Ranks of a fresh register. Its qubits are product states, which liveUntouched records; the ranks stay at
    // their cautious full value until a circuit asks for the products (StartUntouchedAsProducts).
    void ResetLiveSiteRanks()
    {
        if (nrQubits > 0)
        {
            liveSiteRank.assign(nrQubits, operatorChain ? 4. : 2.);
            liveUntouched.assign(nrQubits, 1);
        }
        else
        {
            liveSiteRank.clear();
            liveUntouched.clear();
        }
    }

    void StartUntouchedAsProducts()
    {
        if (liveSiteRank.size() != nrQubits || liveUntouched.size() != nrQubits)
            return;
        for (size_t q = 0; q < nrQubits; ++q)
            if (liveUntouched[q])
                liveSiteRank[q] = 1.;
    }

    // An operation that can entangle the qubit acted on it.
    void MarkTouched(Types::qubit_t q) noexcept
    {
        if (q < liveUntouched.size())
            liveUntouched[q] = 0;
    }

    // The register was prepared in a state that is not a product of its qubits.
    void MarkAllTouched() noexcept
    {
        std::fill(liveUntouched.begin(), liveUntouched.end(), uint8_t{0});
    }

    void SeedDummyHistory(const std::vector<long long> &map)
    {
        InvalidateDummyHistory();
        const auto bonds = CurrentBondDimensions();
        if (map.size() != nrQubits || bonds.size() + 1 != nrQubits)
            return;
        dummySim->SetRoutingMap(map);
        dummySim->SetCurrentBondDimensions(bonds);
        if (liveSiteRank.size() == nrQubits)
            dummySim->SetCurrentSiteRanks(liveSiteRank);
        dummyHistoryValid = true;
    }

    template <class Bond> long long PlanMeetingPosition(const Bond *bonds, size_t count, bool automaticDepth = false)
    {
        if (!useOptimalMeetingPosition || lookaheadDepth <= 0 || lookaheadDepth == std::numeric_limits<int>::max() || decompositionDepth || !bonds ||
            nrQubits <= 1 || count + 1 != nrQubits || upcomingGateIndex < 0 || static_cast<size_t>(upcomingGateIndex) >= upcomingGates.size())
            return -1;
        const auto &op = upcomingGates[upcomingGateIndex];
        if (!op || op->GetType() != Circuits::OperationType::kGate)
            return -1;
        const auto qubits = op->AffectedQubits();
        if (qubits.size() != 2 || qubits[0] >= nrQubits || qubits[1] >= nrQubits || qubits[0] == qubits[1])
            return -1;
        const auto map = CurrentRoutingMap();
        if (map.size() != nrQubits)
            return -1;
        EnsureDummySimulator(nrQubits);
        EnsureLiveSiteRanks();
        std::vector<double> estimates(bonds, bonds + count);
        DeflateLiveBondDimensions(map, estimates.data(), estimates.size(), automaticDepth);
        if (trackVirtualBonds && dummyHistoryValid && dummySim->getQubitsMap() == map)
        {
            const auto &previous = dummySim->getCurrentBondDimensions();
            for (size_t i = 0; i < count; ++i)
                if (estimates[i] >= static_cast<double>(physicalBondCap))
                    estimates[i] = std::max(estimates[i], previous[i]);
        }
        dummySim->SetRoutingMap(map);
        dummySim->SetCurrentBondDimensions(estimates);
        if (liveSiteRank.size() == nrQubits)
            dummySim->SetCurrentSiteRanks(liveSiteRank);
        dummySim->setTotalSwappingCost(0.);
        dummyHistoryValid = trackVirtualBonds;
        double bestCost = std::numeric_limits<double>::infinity();
        int depth = lookaheadDepth, heuristicDepth = lookaheadDepthWithHeuristic;
        // Projected ranks are forecasts of a sampled branch. On MPS memory
        // circuits, a 12-gate horizon retained accuracy and avoided costly
        // routes chosen by longer rollouts. Keep the exact branching prefix.
        constexpr int projectedMpsHorizon = 12;
        if (automaticDepth && !operatorChain && upcomingHasDisentangle && depth > projectedMpsHorizon)
        {
            // A network may install the gate window before enabling lookahead.
            if (!midCircuitProjection)
                midCircuitProjection = RoutingConfig::ContainsMidCircuitDisentangling(upcomingGates, liveUntouched, liveSiteRank);
            if (*midCircuitProjection)
            {
                const int exactSteps = depth - std::clamp(heuristicDepth, 0, depth);
                depth = projectedMpsHorizon;
                heuristicDepth = std::max(0, depth - exactSteps);
            }
        }
        const auto position = dummySim->SelectMeetingPositionAdaptive(upcomingGates, upcomingGateIndex, depth, heuristicDepth, 0., bestCost);
        if (position < std::min(map[qubits[0]], map[qubits[1]]) || position >= std::max(map[qubits[0]], map[qubits[1]]))
            return -1;
        if (trackVirtualBonds)
            dummySim->SwapQubitsToPosition(qubits[0], qubits[1], position);
        return position;
    }

    // Effective Schmidt rank (EffectiveSchmidtRank) of a QCSim gate object.
    template <class Gate> static double NativeGateSchmidtRank(const Gate &gate)
    {
        return gate.isSwapGate() ? 4. : EffectiveSchmidtRank(gate.getRawOperatorMatrix());
    }

    // Whether a gate on q0 and q1 that the backend applied without bringing them together left the chain as it
    // was. A GPU chain does so for a control that is an isolated basis state: it applies the identity or the
    // one-site target gate, which moves no qubit and changes no bond. Both are read back rather than assumed: the
    // map is still the one the history was recorded on, and one of the two qubits has unit bonds on both sides,
    // so the gate did not entangle it.
    bool ChainLeftUnchanged(const std::vector<long long> &map, Types::qubit_t q0, Types::qubit_t q1) const
    {
        if (!dummyHistoryValid || !dummySim || map.size() != nrQubits || std::abs(map[q0] - map[q1]) <= 1 || dummySim->getQubitsMap() != map)
            return false;
        const auto bonds = CurrentBondDimensions();
        if (bonds.size() + 1 != nrQubits)
            return false;
        const auto isolated = [&](Types::qubit_t q) {
            if (map[q] < 0 || static_cast<size_t>(map[q]) >= nrQubits)
                return false;
            const auto site = static_cast<size_t>(map[q]);
            return (site == 0 || bonds[site - 1] <= 1.) && (site + 1 == nrQubits || bonds[site] <= 1.);
        };
        return isolated(q0) || isolated(q1);
    }

    // Older GPU plugins can route scalar multiples of identity or SWAP as ordinary gates.
    enum class MapCheck
    {
        None,
        LocalProduct,
        ScaledSwap
    };

    // Both tensor backends can apply these matrices without splitting a bond.
    // Match every entry so a relative phase still goes through the tensor update.
    MapCheck ScalarMatrixAction(const Eigen::Matrix4cd &gate) const
    {
        const auto scale = gate(0, 0);
        if (scale != 0. && gate(1, 1) == scale && gate == scale * Eigen::Matrix4cd::Identity())
            return MapCheck::LocalProduct;
        if (swapGatesRelabelQubits && IsExactSwapMatrix(gate, scale))
            return MapCheck::ScaledSwap;
        return MapCheck::None;
    }

    // Use the same exact tests as QCSim's pair dispatch. An effective Schmidt
    // rank near one does not rule out a coupling that requires a real sweep.
    MapCheck PairMatrixAction(const Eigen::MatrixXcd &matrix) const
    {
        const auto scalar = ScalarMatrixAction(matrix);
        if (scalar != MapCheck::None)
            return scalar;
        if (QC::TensorNetworks::detail::DropSpectator(matrix, 0, nullptr) || QC::TensorNetworks::detail::DropSpectator(matrix, 1, nullptr))
            return MapCheck::LocalProduct;
        Eigen::MatrixXcd local[3];
        double gain;
        return QC::TensorNetworks::detail::ScaledLocalProduct(matrix, local, gain) ? MapCheck::LocalProduct : MapCheck::None;
    }

    // A relabeling changes logical labels without moving tensors. Bond estimates stay
    // on the same cuts, while site ranks and reset markers follow the old label
    // to its new logical index. Older QCSim releases cannot supply that map.
    template <class Apply> bool RelabelMap(const std::vector<long long> &map, Apply apply)
    {
        if (map.size() != nrQubits)
            throw std::invalid_argument("Initial qubit map must match the register size");
        std::vector<size_t> logicalAtSite(nrQubits, nrQubits);
        for (size_t q = 0; q < nrQubits; ++q)
        {
            const auto p = static_cast<size_t>(map[q]);
            if (p >= nrQubits || logicalAtSite[p] != nrQubits)
                throw std::invalid_argument("Initial qubit map must be a permutation");
            logicalAtSite[p] = q;
        }
        EnsureLiveSiteRanks();
        auto oldMap = CurrentRoutingMap();
        if (oldMap == map)
            return true;
        apply();
        if (oldMap.size() != nrQubits)
        {
            InvalidateDummyHistory();
            if (std::find(liveUntouched.begin(), liveUntouched.end(), uint8_t{0}) != liveUntouched.end())
            {
                MarkAllTouched();
                std::fill(liveSiteRank.begin(), liveSiteRank.end(), operatorChain ? 4. : 2.);
            }
            return false;
        }
        if (dummyHistoryValid && dummySim->getQubitsMap() != oldMap)
            InvalidateDummyHistory();
        // Convert the old map to each logical qubit's new index, then apply
        // that permutation to every per-qubit field in the same swaps.
        for (auto &p : oldMap)
            p = static_cast<long long>(logicalAtSite[p]);
        for (size_t q = 0; q < nrQubits; ++q)
        {
            while (static_cast<size_t>(oldMap[q]) != q)
            {
                const auto other = static_cast<size_t>(oldMap[q]);
                std::swap(liveSiteRank[q], liveSiteRank[other]);
                std::swap(liveUntouched[q], liveUntouched[other]);
                ExchangeTrackedStates(q, other);
                std::swap(oldMap[q], oldMap[other]);
            }
        }
        if (dummySim)
        {
            dummySim->SetRoutingMap(map);
            dummySim->SetCurrentSiteRanks(liveSiteRank);
        }
        return true;
    }

    void RecordTwoQubitMatrix(Types::qubit_t q0, Types::qubit_t q1, const Eigen::Matrix4cd &gate, MapCheck action)
    {
        if (action == MapCheck::LocalProduct)
            RecordExecutedTwoQubitGate(q0, q1, false, 1., action);
        else if (action == MapCheck::ScaledSwap)
            RecordExecutedTwoQubitGate(q0, q1, true, 4., gate(0, 0) == 1. ? MapCheck::None : action);
        else
            RecordExecutedTwoQubitGate(q0, q1, false, EffectiveSchmidtRank(gate));
    }

    // schmidtRank: the executed gate's effective Schmidt rank (2 for CX, 4 for
    // SWAP or a generic gate, near 1 for a small-angle controlled rotation).
    void RecordExecutedTwoQubitGate(Types::qubit_t q0, Types::qubit_t q1, bool isSwap, double schmidtRank, MapCheck check = MapCheck::None) noexcept
    {
        inactiveBondDims.clear();
        // One map read serves the check for an untouched chain and the history update below.
        const bool validPair = q0 < nrQubits && q1 < nrQubits && q0 != q1;
        std::vector<long long> map;
        bool mapRead = false, unchanged = false;
        if (trackVirtualBonds && validPair)
        {
            try
            {
                map = CurrentRoutingMap();
                mapRead = true;
                if (check != MapCheck::None && dummyHistoryValid && dummySim && map.size() == nrQubits)
                {
                    const auto &previous = dummySim->getQubitsMap();
                    // Local factors cannot entangle the sites, even when both already carry bonds.
                    // If the backend routed them, account for the new placement below.
                    if (check == MapCheck::LocalProduct && map == previous)
                        return;
                    if (check == MapCheck::ScaledSwap)
                        isSwap = map[q0] == previous[q1] && map[q1] == previous[q0];
                }
                unchanged = !isSwap && ChainLeftUnchanged(map, q0, q1);
            }
            catch (...)
            {
            }
        }
        try
        {
            if (isSwap)
            {
                // A SWAP exchanges the states of its qubits, whether the chain relabels them or moves its tensors:
                // what describes those states goes with them.
                if (q0 < nrQubits && q1 < nrQubits && q0 != q1)
                {
                    EnsureLiveSiteRanks();
                    std::swap(liveSiteRank[q0], liveSiteRank[q1]);
                    if (liveUntouched.size() == nrQubits)
                        std::swap(liveUntouched[q0], liveUntouched[q1]);
                    ExchangeTrackedStates(q0, q1);
                }
            }
            else if (!unchanged && check != MapCheck::LocalProduct)
            {
                MarkTouched(q0);
                MarkTouched(q1);
            }
            if (validPair && !isSwap && !unchanged && schmidtRank > 1. + 1e-9)
            {
                EnsureLiveSiteRanks();
                const double d = operatorChain ? 4. : 2.;
                const double fullRank = operatorChain ? schmidtRank * schmidtRank : schmidtRank;
                const double factor = 1. + growthFactorGate * (std::min(d, fullRank) - 1.);
                liveSiteRank[q0] = std::clamp(liveSiteRank[q0] * factor, 1., d);
                liveSiteRank[q1] = std::clamp(liveSiteRank[q1] * factor, 1., d);
            }
        }
        catch (...)
        {
        }

        if (!trackVirtualBonds)
            return;
        // Recording is advisory. Never throw after a successful native gate:
        // observers must still advance the logical operation index.
        try
        {
            if (!validPair || !mapRead || map.size() != nrQubits)
                return InvalidateDummyHistory();
            EnsureDummySimulator(nrQubits);
            if (isSwap && swapGatesRelabelQubits)
            {
                if (!dummyHistoryValid)
                    return SeedDummyHistory(map);
                dummySim->RelabelQubits(q0, q1);
                if (dummySim->getQubitsMap() != map)
                    SeedDummyHistory(map);
                return; // The tensors and their bond estimates have not changed.
            }
            if (unchanged)
                return; // Neither have they here: the history still describes this chain.
            if (std::abs(map[q0] - map[q1]) != 1)
                return InvalidateDummyHistory();
            if (!dummyHistoryValid)
                return SeedDummyHistory(map); // Native bonds already include this gate.
            const auto &predicted = dummySim->getQubitsMap();
            const auto position = std::min(map[q0], map[q1]);
            if (std::abs(predicted[q0] - predicted[q1]) > 1 && position >= std::min(predicted[q0], predicted[q1]) &&
                position < std::max(predicted[q0], predicted[q1]))
                dummySim->SwapQubitsToPosition(q0, q1, position);
            // Never attach estimates to different chain cuts by overwriting
            // the permutation. Unknown native reorders require a fresh seed.
            if (dummySim->getQubitsMap() != map)
                return SeedDummyHistory(map);
            // The rank describes the actual native call: a lone fused CX keeps
            // rank 2; a merged matrix is ranked from its own entries.
            dummySim->RecordAdjacentTwoQubitGate(position, isSwap, schmidtRank);
        }
        catch (...)
        {
            InvalidateDummyHistory();
        }
    }

    void RecordDisentangledQubits(const Types::qubits_vector &qubits, double probability = 1.) noexcept
    {
        try
        {
            EnsureLiveSiteRanks();
            for (const Types::qubit_t q : qubits)
                if (q < liveSiteRank.size())
                    liveSiteRank[q] = probability >= 1. ? 1. : std::max(1., liveSiteRank[q] + probability * (1. - liveSiteRank[q]));

            if (!trackVirtualBonds || upcomingGates.empty() || !dummyHistoryValid || !dummySim)
                return InvalidateDummyHistory();
            const auto map = CurrentRoutingMap();
            if (map.size() != nrQubits || dummySim->getQubitsMap() != map)
                return InvalidateDummyHistory();
            for (const Types::qubit_t q : qubits)
                if (q < nrQubits)
                    dummySim->ApplyDisentangleQubit(static_cast<MPSDummySimulator::IndexType>(q), probability);
            const auto &dims = dummySim->getCurrentBondDimensions();
            if (std::all_of(dims.begin(), dims.end(), [](double b) { return b <= 1. + 1e-9; }))
                InvalidateDummyHistory();
        }
        catch (...)
        {
            InvalidateDummyHistory();
        }
    }

    void NoteTwoQubitNonUnitaryTouch(Types::qubit_t q0, Types::qubit_t q1) noexcept
    {
        try
        {
            EnsureLiveSiteRanks();
            MarkTouched(q0);
            MarkTouched(q1);
            const double d = operatorChain ? 4. : 2.;
            if (q0 < liveSiteRank.size())
                liveSiteRank[q0] = d;
            if (q1 < liveSiteRank.size())
                liveSiteRank[q1] = d;
        }
        catch (...)
        {
        }
    }

    std::vector<double> CaptureDummyHistory() const
    {
        return trackVirtualBonds && dummyHistoryValid && dummySim ? dummySim->getCurrentBondDimensions() : inactiveBondDims;
    }

    void RestoreDummyHistory(const std::vector<double> &bonds)
    {
        InvalidateDummyHistory();
        if (bonds.empty() || bonds.size() + 1 != nrQubits)
            return;
        if (!trackVirtualBonds)
        {
            inactiveBondDims = bonds;
            return;
        }
        EnsureDummySimulator(nrQubits);
        const auto map = CurrentRoutingMap();
        if (map.size() != nrQubits)
            return;
        dummySim->SetRoutingMap(map);
        dummySim->SetCurrentBondDimensions(bonds);
        if (liveSiteRank.size() == nrQubits)
            dummySim->SetCurrentSiteRanks(liveSiteRank);
        dummyHistoryValid = true;
    }

    void SaveDummyState()
    {
        savedDummyBondDims = CaptureDummyHistory();
        savedSiteRank = liveSiteRank;
        savedUntouched = liveUntouched;
        hasSavedSiteRank = true;
    }

    void RestoreDummyState()
    {
        if (!hasSavedSiteRank)
            return;
        liveSiteRank = savedSiteRank;
        liveUntouched = savedUntouched;
        RestoreDummyHistory(savedDummyBondDims);
    }

    void ResetDummySimulator()
    {
        ResetLiveSiteRanks();
        InvalidateDummyHistory();
        if (!dummySim || !trackVirtualBonds)
            return;
        const auto map = CurrentRoutingMap();
        if (map.size() != nrQubits)
            return;
        dummySim->SetRoutingMap(map);
        dummySim->setTotalSwappingCost(0.);
        dummySim->ResetBondDimensions();
        dummyHistoryValid = true;
    }

    void CopyRoutingHistoryTo(TensorChainRouting &copy) const
    {
        copy.dummySim = dummySim ? dummySim->Clone() : nullptr;
        copy.dummyHistoryValid = dummyHistoryValid;
        copy.inactiveBondDims = inactiveBondDims;
        copy.savedDummyBondDims = savedDummyBondDims;
        copy.liveSiteRank = liveSiteRank;
        copy.liveUntouched = liveUntouched;
        copy.savedSiteRank = savedSiteRank;
        copy.savedUntouched = savedUntouched;
        copy.hasSavedSiteRank = hasSavedSiteRank;
        copy.midCircuitProjection = midCircuitProjection;
    }

    void ClearSavedRoutingState()
    {
        savedDummyBondDims.clear();
        savedUntouched.clear();
        savedSiteRank.clear();
        hasSavedSiteRank = false;
    }

    void ClearDummySimulator()
    {
        dummySim.reset();
        ClearSavedRoutingState();
        liveSiteRank.clear();
        liveUntouched.clear();
        upcomingHasDisentangle = false;
        midCircuitProjection.reset();
        InvalidateDummyHistory();
    }

    // Decompositions must advance the public circuit counter once. Their
    // primitive gates use native routing because the lookahead entry describes
    // the enclosing three-qubit operation, not a particular primitive.
    class DecompositionScope
    {
      public:
        explicit DecompositionScope(TensorChainRouting &owner) : owner(owner), notificationsEnabled(owner.NotificationsEnabled())
        {
            ++owner.decompositionDepth;
            owner.DontNotify();
        }

        ~DecompositionScope()
        {
            if (notificationsEnabled)
                owner.Notify();
            else
                owner.DontNotify();
            --owner.decompositionDepth;
        }

      private:
        TensorChainRouting &owner;
        const bool notificationsEnabled;
    };

    int lookaheadDepth = 0, lookaheadDepthWithHeuristic = 0;
    bool useOptimalMeetingPosition = true;
    double growthFactorSwap = 1., growthFactorGate = 0.7;
    std::unique_ptr<MPSDummySimulator> dummySim;
    std::vector<double> inactiveBondDims;
    std::vector<double> savedDummyBondDims;
    std::vector<double> liveSiteRank;
    std::vector<double> savedSiteRank;
    std::vector<uint8_t> liveUntouched; // 1: no entangling operation acted on the qubit since the register was created
    std::vector<uint8_t> savedUntouched;
    bool hasSavedSiteRank = false;
    bool upcomingHasDisentangle = false;
    std::optional<bool> midCircuitProjection;
    bool dummyHistoryValid = false;
    size_t curMaxBondDim = 0;
    MPSDummySimulator::IndexType physicalBondCap = 0;
    bool explicitVirtualBondsEnabled = false;
    bool virtualBondsEnabled = false, trackVirtualBonds = false;
    double truncationWeight = 1.;
    unsigned decompositionDepth = 0;
};
} // namespace Simulators::Private
