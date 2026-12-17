#pragma once
#if defined(INCLUDED_BY_FACTORY)
#include "../TensorNetworks/BoundedRoutingPlanner.h"
#include "../TensorNetworks/TensorChainRouting.h"
#include "QCSimGateSimulator.h"
#include "QCSimTensorUtils.h"
#include "RoutingMap.h"
#include "TensorFactors.h"

#include <optional>

namespace Simulators::Private
{
class QCSimTensorChainSimulator : public TensorChainRouting<QCSimGateSimulator>
{
    using RoutingBase = TensorChainRouting<QCSimGateSimulator>;

  public:
    bool IsRoutingLookaheadEnabled() const override
    {
        return RoutingBase::IsRoutingLookaheadEnabled() || (UsesBoundedRouting() && CurrentRoutingMap().size() == nrQubits);
    }

    void SetLookaheadDepth(int depth) override
    {
        automaticRoutingDepth = false;
        InvalidateBoundedRouting();
        RoutingBase::SetLookaheadDepth(depth);
    }

    void SetAutomaticLookaheadDepth(int depth) override
    {
        automaticRoutingDepth = true;
        InvalidateBoundedRouting();
        RoutingBase::SetLookaheadDepth(depth);
    }

    void SetUpcomingGates(const std::vector<std::shared_ptr<Circuits::IOperation<double>>> &gates) override
    {
        InvalidateBoundedRouting(true);
        RoutingBase::SetUpcomingGates(gates);
    }

    void setGrowthFactorSwap(double factor) override
    {
        RoutingBase::setGrowthFactorSwap(factor);
        RefreshRoutingCallback();
    }

    void setGrowthFactorGate(double factor) override
    {
        RoutingBase::setGrowthFactorGate(factor);
        RefreshRoutingCallback();
    }

    std::string GetConfiguration(const char *key) const override
    {
        if (key && Configuration::CanonicalKey(key) == "matrix_product_state_truncation_threshold")
            return configuration.IsSet(key) ? configuration.GetConfiguration(key) : kDefaultTruncationThreshold;
        if (key && std::string(key) == RoutingConfig::kStrategy && !configuration.IsSet(key))
            return "legacy";
        return RoutingBase::GetConfiguration(key);
    }

    const std::unordered_map<std::string, std::string> &GetConfigMap() const override
    {
        effectiveConfig = configuration.GetConfigMap();
        effectiveConfig.try_emplace("matrix_product_state_truncation_threshold", kDefaultTruncationThreshold);
        if (operatorChain)
            effectiveConfig["matrix_product_operator_truncation_threshold"] = effectiveConfig.at("matrix_product_state_truncation_threshold");
        return effectiveConfig;
    }

    const std::unordered_map<std::string, std::string> &GetExplicitConfigMap() const override
    {
        return configuration.GetConfigMap();
    }

  protected:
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

    // QCSim changes logical labels without moving tensors. Bond estimates stay
    // on the same cuts, while site ranks and reset markers follow the old label
    // to its new logical index. Older QCSim releases cannot supply that map.
    template <class Chain> bool RelabelQubitsMap(Chain &chain, const std::vector<long long> &map)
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
        auto oldMap = ReadRoutingMap(&chain);
        if (oldMap == map)
            return true;
        chain.SetInitialQubitsMap(map);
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

    // A configured zero still sets QCSim's threshold flag, disabling its fixed-cap
    // solver and the MPO direct path for correlated channels.
    template <class Chain> static void SetCutoff(Chain &chain, double threshold)
    {
        if (threshold == 0.)
            chain.dontLimitEntanglement();
        else
            chain.setLimitEntanglement(threshold);
    }

    static constexpr const char *kDefaultTruncationThreshold = "1e-15";
    mutable std::unordered_map<std::string, std::string> effectiveConfig;

    // QCSim packs size_t words. Count narrow records that way even for the bit-vector API,
    // materializing one vector per occupied bin. Wider records retain every requested bit.
    template <bool Many, class Chain> static Utils::Sampling::Counts<Many> NativeTensorCounts(Chain &chain, const Types::qubits_vector &qubits, size_t shots)
    {
        const std::vector<size_t> selected(qubits.begin(), qubits.end());
        if (selected.size() <= std::numeric_limits<size_t>::digits)
        {
            auto counts = chain.SampleCounts(selected, shots);
            if constexpr (!Many)
            {
                if constexpr (std::is_same_v<Types::qubit_t, size_t>)
                    return counts;
                else
                    return {counts.begin(), counts.end()};
            }
            else
            {
                Utils::Sampling::Counts<true> result;
                result.reserve(counts.size());
                for (const auto &bin : counts)
                    result.emplace(Utils::Sampling::Outcome<true>(selected.size(), [&bin](size_t i) { return (bin.first & Types::BitAt(i)) != 0; }),
                                   bin.second);
                return result;
            }
        }
        auto counts = chain.SampleCountsMany(selected, shots);
        if constexpr (Many)
        {
            if constexpr (std::is_same_v<Types::qubit_t, size_t>)
                return counts;
            else
                return {counts.begin(), counts.end()};
        }
        else
        {
            // A Maestro word can be wider than size_t. The packed MPS API also
            // historically drops bits above its result word after warning the caller.
            Utils::Sampling::Counts<false> result;
            for (const auto &bin : counts)
                result[Utils::Sampling::Outcome<false>(bin.first.size(), [&bin](size_t i) { return bin.first[i]; })] += bin.second;
            return result;
        }
    }

    // One distinct measured qubit, possibly repeated. Its marginal comes from a
    // single chain contraction and one binomial draw splits all shots; native
    // terminal sampling contracts once per shot instead. probabilityZero(q)
    // returns P(q = 0) for a logical qubit, or nothing when the native sampler
    // must keep the request. No RNG is consumed before that decision.
    template <bool Many, class ProbabilityZero>
    bool SingleQubitCounts(const Types::qubits_vector &qubits, size_t shots, Utils::Sampling::Counts<Many> &result, const ProbabilityZero &probabilityZero)
    {
        if (qubits.empty() || !Utils::Sampling::PreferMultinomial(shots, 2) || !AllowMultinomialCounts() ||
            !std::all_of(qubits.begin(), qubits.end(), [&](auto q) { return q == qubits.front(); }))
            return false;
        const std::optional<double> marginal = probabilityZero(qubits.front());
        if (!marginal)
            return false;
        const double prob0 = *marginal;
        if (!std::isfinite(prob0))
            throw std::domain_error("Tensor-chain sampling requires a finite marginal probability");
        const size_t zeros = Utils::Sampling::BinomialCount(shots, std::clamp(prob0, 0., 1.), [&] { return Utils::RandomStream::Uniform(rng); });
        StoreSingleQubitCounts<Many>(qubits.size(), shots, zeros, result);
        NotifyObservers(qubits);
        return true;
    }

    template <bool Many> static void StoreSingleQubitCounts(size_t width, size_t shots, size_t zeros, Utils::Sampling::Counts<Many> &result)
    {
        if constexpr (Many)
        {
            if (zeros)
                result.emplace(std::vector<bool>(width, false), zeros);
            if (shots > zeros)
                result.emplace(std::vector<bool>(width, true), shots - zeros);
        }
        else
        {
            if (zeros)
                result.emplace(0, zeros);
            if (shots > zeros)
                result.emplace(Types::BitAt(width) - 1, shots - zeros);
        }
    }

    explicit QCSimTensorChainSimulator(bool isOperatorChain) : TensorChainRouting(isOperatorChain, true)
    {
        meetingPositionCallback = [this](const auto &bonds) -> QC::TensorNetworks::MPSSimulatorInterface::IndexType {
            try
            {
                if (!decompositionDepth && upcomingGateIndex >= 0)
                {
                    if (!boundedRoutingPrepared && UsesBoundedRouting() && static_cast<size_t>(upcomingGateIndex) < upcomingGates.size())
                    {
                        const auto &operation = upcomingGates[static_cast<size_t>(upcomingGateIndex)];
                        // Native routing invokes this callback only for nonadjacent
                        // operands. Unsupported boundaries need no operation table.
                        if (operation && operation->GetType() == Circuits::OperationType::kGate && operation->AffectedQubits().size() == 2)
                            PrepareBoundedRouting();
                    }
                    if (boundedRouting)
                    {
                        const auto map = CurrentRoutingMap();
                        std::vector<double> liveBonds(bonds.begin(), bonds.end());
                        DeflateLiveBondDimensions(map, liveBonds.data(), liveBonds.size());
                        EnsureLiveSiteRanks();
                        return boundedRouting->Select(map, liveBonds.data(), liveBonds.size(), static_cast<size_t>(upcomingGateIndex),
                                                      liveSiteRank.size() == nrQubits ? liveSiteRank.data() : nullptr, liveSiteRank.size());
                    }
                }
                return PlanMeetingPosition(bonds.data(), bonds.size(), automaticRoutingDepth);
            }
            catch (...)
            {
                InvalidateDummyHistory();
                return -1;
            }
        };
        bondDimensionCallback = [this](auto maximum) { curMaxBondDim = std::max(curMaxBondDim, static_cast<size_t>(maximum)); };
    }

    // Measure, MeasureMany and ApplyReset of the QCSim chains report the qubits they collapse.
    bool TracksDisentangling() const override
    {
        return true;
    }

    bool UsesBoundedRouting() const
    {
        // Apply the measured policy only to automatic CPU routing. Explicit
        // depth and cost-model overrides continue to select the legacy policy.
        return automaticRoutingDepth && useOptimalMeetingPosition && lookaheadDepth == 0 && nrQubits > 1 &&
               RoutingConfig::GetStrategy(configuration) == RoutingConfig::Strategy::Combined && !explicitVirtualBondsEnabled && growthFactorGate == 0.7 &&
               growthFactorSwap == 1. && (operatorChain ? nrQubits <= 8 : nrQubits > 10);
    }

    void InvalidateBoundedRouting(bool operationsChanged = false)
    {
        boundedRouting.reset();
        boundedRoutingPrepared = false;
        if (operationsChanged)
        {
            boundedRoutingOperations.reset();
            boundedRoutingOperationsQubits = 0;
        }
    }

    // Setters and cloning update eligibility without parsing gates or allocating
    // forecast scratch. Actual nonadjacent execution performs preparation once.
    void RefreshBoundedRouting()
    {
        if (boundedRoutingOperations && boundedRoutingOperationsQubits != nrQubits)
            InvalidateBoundedRouting(true);
        else if (!UsesBoundedRouting() || upcomingGates.empty() ||
                 (boundedRoutingPrepared && (boundedRoutingQubits != nrQubits || boundedRoutingCap != physicalBondCap)))
            InvalidateBoundedRouting();
    }

    void PrepareBoundedRouting()
    {
        if (!UsesBoundedRouting() || upcomingGates.empty())
        {
            InvalidateBoundedRouting();
            return;
        }
        if (boundedRoutingPrepared && boundedRoutingQubits == nrQubits && boundedRoutingCap == physicalBondCap)
            return;
        boundedRouting.reset();
        boundedRoutingPrepared = true;
        boundedRoutingQubits = nrQubits;
        boundedRoutingCap = physicalBondCap;
        try
        {
            if (!boundedRoutingOperations || boundedRoutingOperationsQubits != nrQubits)
            {
                boundedRoutingOperations = BoundedRoutingPlanner::PrepareOperations(nrQubits, upcomingGates);
                boundedRoutingOperationsQubits = nrQubits;
            }
            boundedRouting =
                std::make_unique<BoundedRoutingPlanner>(nrQubits, operatorChain, physicalBondCap, boundedRoutingOperations,
                                                        operatorChain ? BoundedRoutingPlanner::Policy::Work4 : BoundedRoutingPlanner::Policy::Work24);
        }
        catch (...)
        {
            // Routing metadata is advisory. A failed preparation must leave
            // execution on the native routing fallback, without retrying per gate.
        }
    }

    bool automaticRoutingDepth = false;
    std::unique_ptr<BoundedRoutingPlanner> boundedRouting;
    BoundedRoutingPlanner::SharedOperations boundedRoutingOperations;
    size_t boundedRoutingOperationsQubits = 0;
    bool boundedRoutingPrepared = false;
    size_t boundedRoutingQubits = 0;
    MPSDummySimulator::IndexType boundedRoutingCap = 0;

    QC::TensorNetworks::MPSSimulator::MeetingPositionCallback meetingPositionCallback = nullptr;
    std::function<void(Eigen::Index)> bondDimensionCallback = nullptr;
};
} // namespace Simulators::Private
#endif
