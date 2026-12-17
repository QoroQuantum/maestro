#pragma once
#if defined(INCLUDED_BY_FACTORY)
#include "MPSSimulator.h"
#include "QCSimTensorChainSimulator.h"
#include <boost/container/static_vector.hpp>
#include <limits>
#define _USE_MATH_DEFINES
#include <math.h>

namespace Simulators::Private
{
// matrix_product_state backend. Owns exactly one native QCSim implementation.
class QCSimMPSSimulator : public QCSimTensorChainSimulator
{
  public:
    QCSimMPSSimulator() : QCSimTensorChainSimulator(false)
    {
        configuration.SetConfiguration("method", "matrix_product_state");
    }

    const char *MethodName() const override
    {
        return "matrix_product_state";
    }

    void Initialize() override
    {
        statistics = {};
        normDeviation = 0.;
        normSaved = false; // the chain is replaced, and its save with it
        InvalidateBoundedRouting(true);
        RefreshRoutingSettings();
        InvalidateDummyHistory();
        ClearSavedRoutingState();
        ResetLiveSiteRanks();
        if (nrQubits != 0)
        {
            InitializeSamplingSeed();
            {
                mpsSimulator = std::make_unique<QC::TensorNetworks::MPSSimulator>(nrQubits, Utils::RandomStream::FreshNativeSeed());
                // Keep Maestro's local bond-cost policy when lookahead supplies no meeting position.
                mpsSimulator.Read().SetUseBondCostRouting(true);
                SetCutoff(mpsSimulator.Read(), std::stod(GetConfiguration("matrix_product_state_truncation_threshold")));
                if (!useOptimalMeetingPosition)
                    mpsSimulator.Read().SetUseOptimalMeetingPosition(false);
                InstallBondSummary(*mpsSimulator, bondDimensionCallback);
                curMaxBondDim = 1;
            }
            SeedBackend(mpsSimulator.get(), samplingSeed);
            SetMultithreading(enableMultithreading);
            for (const auto &[key, value] : configuration.GetConfigMap())
                if (key != "method")
                    Configure(key.c_str(), value.c_str());
        }
        RefreshRoutingCallback();
    }

    void InitializeToBasisState(size_t num_qubits, Types::qubit_t basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        mpsSimulator->setToBasisState(static_cast<size_t>(basisState));
    }

    void InitializeToBasisState(size_t num_qubits, const std::vector<bool> &basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        mpsSimulator->setToBasisState(basisState);
    }

    void Reset() override
    {
        normDeviation = 0.;
        if (mpsSimulator)
        {
            mpsSimulator->Clear();
            curMaxBondDim = 1;
        }
        upcomingGateIndex = 0;
        ResetDummySimulator();
    }

    void SetInitialQubitsMap(const std::vector<long long int> &initialMap) override
    {
        if (mpsSimulator)
        {
            const auto &current = mpsSimulator.Read().getQubitsMap();
            if (initialMap.size() != nrQubits || !std::equal(current.begin(), current.end(), initialMap.begin(), initialMap.end()))
                RelabelQubitsMap(*mpsSimulator, initialMap);
        }
    }

    void SetUseOptimalMeetingPosition(bool enable) override
    {
        useOptimalMeetingPosition = enable;
        RefreshRoutingSettings();
        if (mpsSimulator)
            mpsSimulator.Read().SetUseOptimalMeetingPosition(enable);
        RefreshRoutingCallback();
    }

    void Configure(const char *key, const char *value) override
    {
        if (std::string("method") == key)
        {
            ValidateMethod(value);
            configuration.SetConfiguration(key, value);
            return;
        }
        if (!configuration.WasApplied(key, value))
            configuration.SetConfiguration(key, value);
        RefreshRoutingSettings();
        if (std::string("seed") == key)
        {
            SeedForExecution(std::stoull(value));
            return;
        }
        if (mpsSimulator)
        {
            const std::string_view setting(key);
            const bool enabled = std::string_view(value) == "true" || std::string_view(value) == "1";
            if (setting == "tensor_pair_routing")
            {
                const int mode = RoutingConfig::PairMode(value);
                mpsSimulator.Read().SetPairRoutingMode(mode);
                nativePairHints = mode == 2;
            }
            else if (setting == "tensor_track_peak_bond")
            {
                trackPeakBond = enabled;
                mpsSimulator.Read().SetBondDimensionSummaryCallback(enabled ? bondDimensionCallback : nullptr);
            }
            else if (setting == "keep_nonzero_singular_values")
                mpsSimulator.Read().setKeepNonzeroSingularValues(enabled);
            else if (setting == "tensor_cut_statistics")
            {
                statistics.observingCuts = enabled;
                QC::TensorNetworks::TensorCutObserver observer;
                if (enabled)
                    observer = [this](const QC::TensorNetworks::TensorCut &cut) {
                        statistics.RecordCut(cut.numericalRank, cut.retainedRank, cut.discardedWeight);
                    };
                mpsSimulator.Read().setCutObserver(std::move(observer));
            }
            else if (setting == "mps_stage_independent_gates")
                mpsSimulator.Read().setStageIndependentGates(enabled);
            else if (setting == "mps_use_gram_split")
                mpsSimulator.Read().setUseGramSplit(enabled);
            else if (setting == "mps_environment_cache_bytes")
                mpsSimulator.Read().SetEnvironmentCacheBytes(std::stoull(value));
            else if (std::string(key) == "matrix_product_state_max_bond_dimension")
            {
                const auto limit = configuration.GetConfigurationAsInt(key);
                mpsSimulator.Read().setLimitBondDimension(limit);
                if (dummySim)
                    dummySim->SetMaxBondDimension(EffectiveLookaheadMaxBondDimension(dummySim->getNrQubits(), limit));
            }
            else if (Configuration::CanonicalKey(key) == "matrix_product_state_truncation_threshold")
            {
                const double threshold = configuration.GetConfigurationAsDouble(key);
                if (threshold >= 0.)
                    SetCutoff(mpsSimulator.Read(), threshold);
            }
            else if (std::string(key) == "matrix_product_state_truncation_mode")
            {
                if (std::string(value) == "relative_max")
                    mpsSimulator.Read().setTruncationMode(QC::TensorNetworks::MPSSimulator::TruncationMode::RelativeToMax);
                else if (std::string(value) == "discarded_weight")
                    mpsSimulator.Read().setTruncationMode(QC::TensorNetworks::MPSSimulator::TruncationMode::DiscardedWeight);
            }
        }
        if (std::string(key) == "pauli_propagator_workers")
        {
            const auto workers = configuration.GetConfigurationAsUnsigned(key);
            if (workers > 1024)
                throw std::invalid_argument("pauli_propagator_workers exceeds 1024");
        }
        RefreshRoutingCallback();
    }

    void SeedForExecution(uint64_t seed) override
    {
        SeedAuxiliaryRng(seed);
        SeedSampling(seed);
        if (mpsSimulator)
        {
            mpsSimulator.ForgetWork();
            SeedBackend(&mpsSimulator.Read(), seed);
        }
    }

    size_t AllocateQubits(size_t num_qubits) override
    {
        if (mpsSimulator)
            return 0;
        const size_t oldNrQubits = nrQubits;
        nrQubits += num_qubits;
        return oldNrQubits;
    }

    void Clear() override
    {
        normDeviation = 0.;
        normSaved = false; // the chain is replaced, and its save with it
        automaticRoutingDepth = false;
        InvalidateBoundedRouting(true);
        mpsSimulator = nullptr;
        ClearDummySimulator();
        nrQubits = 0;
        upcomingGateIndex = 0;
        upcomingGates.clear();
    }

    size_t Measure(const Types::qubits_vector &qubits) override
    {
        if (qubits.size() > sizeof(size_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the size_t type, the outcome will be undefined"
                      << std::endl;
        size_t res = 0;
        size_t mask = 1ULL;
        DontNotify();
        {
            const std::set<Eigen::Index> qubitsSet(qubits.begin(), qubits.end());
            auto measured = mpsSimulator->MeasureQubits(qubitsSet);
            for (Types::qubit_t qubit : qubits)
            {
                if (measured[qubit])
                    res |= mask;
                mask <<= 1;
            }
        }
        RecordDisentangledQubits(qubits);
        Notify();
        NotifyObservers(qubits);
        return res;
    }

    std::vector<bool> MeasureMany(const Types::qubits_vector &qubits) override
    {
        std::vector<bool> res(qubits.size(), false);
        DontNotify();
        {
            const std::set<Eigen::Index> qubitsSet(qubits.begin(), qubits.end());
            auto measured = mpsSimulator->MeasureQubits(qubitsSet);
            for (size_t q = 0; q < qubits.size(); ++q)
                if (measured[qubits[q]])
                    res[q] = true;
        }
        RecordDisentangledQubits(qubits);
        Notify();
        NotifyObservers(qubits);
        return res;
    }

    void ApplyReset(const Types::qubits_vector &qubits) override
    {
        ApplyResetToTargets(qubits, {});
    }

    void ApplyResetToTargets(const Types::qubits_vector &qubits, const std::vector<bool> &resetTargets) override
    {
        DontNotify();
        {
            for (size_t qubit : qubits)
                if (mpsSimulator->MeasureQubit(static_cast<unsigned int>(qubit)))
                    mpsSimulator->ApplyGate(xgate, static_cast<unsigned int>(qubit));
            // Reset every occurrence before the requested flips, including when targets repeat.
            for (size_t qi = 0; qi < std::min(qubits.size(), resetTargets.size()); ++qi)
                if (resetTargets[qi])
                    mpsSimulator->ApplyGate(xgate, static_cast<unsigned int>(qubits[qi]));
        }
        RecordDisentangledQubits(qubits);
        Notify();
        NotifyObservers(qubits);
    }

    // A matrix product state holds no ensemble: it takes a channel as one
    // sampled branch, a trajectory of the channel.
    bool SamplesQuantumChannels() const override
    {
        return true;
    }

    /**
     * @brief Applies one sampled branch of a one- or two-qubit channel.
     *
     * The Pauli and unitary-mixture parts of the channel are drawn without the
     * state and applied as gates. A relaxation with T2 <= T1 is drawn as the
     * mixture it is: nothing, a phase flip, or a reset. Every other part is a
     * Kraus set whose operator is drawn from the reduced density matrix of its
     * one or two qubits and applied to those sites alone: the chain keeps
     * explicit environments from then on instead of being swept back into its
     * canonical form (QC::TensorNetworks::MPSSimulatorImpl::ApplyKrausOperator).
     * Draws come from the channel stream (ChannelUniform), which SetSeed seeds.
     */
    void ApplyQuantumChannel(const Types::qubits_vector &targets, const QuantumChannel &channel) override
    {
        if (targets.size() != channel.GetNumberOfQubits())
            throw std::invalid_argument("The number of channel targets does not match its Kraus operators");
        if (targets.empty() || targets.size() > 2 || (targets.size() == 2 && targets[0] == targets[1]))
            throw std::invalid_argument("Quantum-channel target qubits must be one or two distinct qubits");
        for (const Types::qubit_t target : targets)
            if (target >= nrQubits)
                throw std::invalid_argument("Quantum-channel qubit is out of range");
        if (!mpsSimulator)
            throw std::runtime_error("QCSim MPS state is not initialized");
        const auto &factors = channel.GetFactors();

        DontNotify();
        try
        {
            for (const auto &factor : factors)
            {
                const Types::qubit_t first = targets[factor.qubits[0]];
                if (factor.kind == QuantumChannel::FactorKind::kPauli)
                {
                    const size_t index = DrawChannelBranch(factor.probabilities, ChannelUniform());
                    for (size_t k = 0; k < factor.qubits.size(); ++k)
                    {
                        const Types::qubit_t qubit = targets[factor.qubits[k]];
                        switch ((index >> (2 * k)) & 3)
                        {
                        case 1:
                            ApplyX(qubit);
                            break;
                        case 2:
                            ApplyY(qubit);
                            break;
                        case 3:
                            ApplyZ(qubit);
                            break;
                        default:
                            break;
                        }
                    }
                }
                else if (factor.kind == QuantumChannel::FactorKind::kUnitaryMixture)
                {
                    // The branch is drawn whatever it is. A drawn unitary that is the identity on a
                    // target is not applied there: a two-qubit gate on sites apart routes them
                    // together, which can truncate under a bond limit, also for the identity.
                    const auto &unitary = factor.operators[DrawChannelBranch(factor.probabilities, ChannelUniform())];
                    if (factor.qubits.size() == 1)
                    {
                        // The literal identity is not applied; a phase is kept, as the amplitudes show it.
                        if (!QuantumChannel::IsMultipleOfIdentity(unitary) || unitary(0, 0) != 1.)
                            ApplyGenericOneQubitGate(first, Eigen::Matrix2cd(unitary));
                    }
                    else
                    {
                        Eigen::Matrix2cd local;
                        switch (QuantumChannel::LocalPartOfTwoQubitUnitary(unitary, local))
                        {
                        case QuantumChannel::LocalPart::kNone:
                            // A phase other than one is applied, on one qubit: it shows in the amplitudes and needs no routing.
                            if (unitary(0, 0) != 1.)
                                ApplyGenericOneQubitGate(first, Eigen::Matrix2cd(unitary(0, 0) * Eigen::Matrix2cd::Identity()));
                            break;
                        case QuantumChannel::LocalPart::kFirst:
                            ApplyGenericOneQubitGate(first, local);
                            break;
                        case QuantumChannel::LocalPart::kSecond:
                            ApplyGenericOneQubitGate(targets[factor.qubits[1]], local);
                            break;
                        case QuantumChannel::LocalPart::kBoth:
                            ApplyGenericTwoQubitGate(first, targets[factor.qubits[1]], Eigen::Matrix4cd(unitary));
                            break;
                        }
                    }
                }
                else
                {
                    double random = ChannelUniform();
                    QuantumChannel::ThermalMixture mixture;
                    if (factor.qubits.size() == 2)
                    {
                        const Types::qubit_t second = targets[factor.qubits[1]];
                        QuantumChannel::KrausOperators local;
                        size_t position = 0;
                        if (QuantumChannel::LocalOperators(factor.operators, position, local))
                        {
                            // Operators that are the identity on one of the two sites: applied on the other alone,
                            // with the same draw. Bringing the sites together for them could truncate the chain
                            // under a bond limit, and changed qubits the operators do not act on.
                            mpsSimulator->ApplyKrausOperator(local, random, static_cast<Eigen::Index>(position == 0 ? first : second));
                            InvalidateDummyHistory();
                        }
                        else
                        {
                            // A selected Kraus operator can project both sites. Its bond growth
                            // cannot be inferred from the unitary gate model.
                            InvalidateDummyHistory();
                            mpsSimulator->ApplyKrausOperator(factor.operators, random, static_cast<Eigen::Index>(first), static_cast<Eigen::Index>(second));
                            NoteTwoQubitNonUnitaryTouch(first, second);
                            InvalidateDummyHistory();
                        }
                    }
                    else if (factor.kind != QuantumChannel::FactorKind::kThermal || !QuantumChannel::MixtureOf(factor.thermal, mixture))
                    {
                        mpsSimulator->ApplyKrausOperator(factor.operators, random, static_cast<Eigen::Index>(first));
                        InvalidateDummyHistory();
                    }
                    else if (random >= mixture.identity + mixture.phaseFlip)
                    {
                        // Only the reset reads the state: its outcome takes what is left of the draw.
                        random = std::min((random - mixture.identity - mixture.phaseFlip) / mixture.reset, std::nextafter(1.0, 0.0));
                        mpsSimulator->ApplyKrausOperator(QuantumChannel::ResetOperators(factor.thermal.excitedStatePopulation), random,
                                                         static_cast<Eigen::Index>(first));
                        RecordDisentangledQubits({first});
                    }
                    else if (random >= mixture.identity)
                        ApplyZ(first);
                }
            }
        }
        catch (...)
        {
            InvalidateDummyHistory();
            Notify();
            throw;
        }
        Notify();
        NotifyObservers(targets);
    }

    static size_t DrawChannelBranch(const std::vector<double> &probabilities, double random)
    {
        size_t chosen = 0;
        double accumulated = 0.;
        for (size_t index = 0; index < probabilities.size(); ++index)
        {
            if (probabilities[index] <= 0.)
                continue;
            chosen = index; // also the fallback if rounding leaves the draw above the last sum
            accumulated += probabilities[index];
            if (random < accumulated)
                break;
        }
        return chosen;
    }

    void MoveAtBeginningOfChain(const Types::qubits_vector &qubits) override
    {
        if (!mpsSimulator)
            return IState::MoveAtBeginningOfChain(qubits);
        const auto selected = MPOValidation::Qubits(qubits, nrQubits);
        const std::set<Eigen::Index> targets(selected.begin(), selected.end());
        mpsSimulator->MoveAtBeginningOfChain(targets);
        InvalidateDummyHistory();
    }

    std::vector<std::complex<double>> GetStateVector() override
    {
        if (!mpsSimulator)
            return IState::GetStateVector();
        if (!nrQubits)
            return {};
        const auto count = TensorQueries::DenseSize(nrQubits);
        const auto values = mpsSimulator.Read().getRegisterStorage();
        if (static_cast<size_t>(values.size()) != count)
            throw std::runtime_error("QCSim statevector query returned an invalid size");
        return {values.data(), values.data() + values.size()};
    }

    std::complex<double> ExpectationValueOperators(const Types::qubits_vector &qubits, const std::vector<Eigen::MatrixXcd> &matrices) override
    {
        if (!mpsSimulator)
            return IState::ExpectationValueOperators(qubits, matrices);
        TensorQueries::Operators(qubits, matrices, nrQubits);
        std::vector<QC::Gates::AppliedGate<>> gates;
        gates.reserve(qubits.size());
        for (size_t i = 0; i < qubits.size(); ++i)
            gates.emplace_back(matrices[i], qubits[i]);
        return mpsSimulator.Inspect().ExpectationValue(gates);
    }

    void Trim() override
    {
        InvalidateDummyHistory();
        if (mpsSimulator)
            mpsSimulator->Trim();
        else
            throw std::runtime_error("Trim is only available for QCSim MPS and MPO");
    }

    void ReCanonicalize() override
    {
        InvalidateDummyHistory();
        if (mpsSimulator)
            mpsSimulator->ReCanonicalize();
        else
            throw std::runtime_error("Canonicalization is only available for QCSim MPS and MPO");
    }

    double Probability(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        auto bits = BasisStateBits(outcome);
        return mpsSimulator.Read().getBasisStateProbability(bits);
    }

    double ProbabilityBits(const std::vector<bool> &bits) override
    {
        if (!mpsSimulator || bits.size() != nrQubits)
            throw std::invalid_argument("The basis bitstring must match the initialized MPS register");
        auto label = bits;
        return mpsSimulator.Read().getBasisStateProbability(label);
    }

    std::complex<double> Amplitude(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        std::vector<bool> bits = BasisStateBits(outcome);
        return mpsSimulator.Read().getBasisStateAmplitude(bits);
    }

    std::complex<double> ProjectOnZero() override
    {
        return mpsSimulator.Read().ProjectOnZero();
    }

    // The chain stays normalized, at any width: unitary gates, measurements, channels and truncation keep its norm,
    // and a generic gate whose matrix moves it is applied so that it is restored (ApplyKeepingNorm).
    bool HasBatchApi() const override
    {
        return mpsSimulator && mpsSimulator.get()->getStageIndependentGates();
    }

    void ApplyUnitaryBatch(const std::vector<Operation> &batch) override
    {
        mpsSimulator->ApplyGates(BatchGates(batch));
        for (const auto &op : batch)
            normDeviation += NormDeviation(op.matrix);
        if (normDeviation > kNormDeviationTolerance)
        {
            mpsSimulator->RepairGauge();
            normDeviation = 0.;
        }
    }

    bool SetPairHint(int first, int second) override
    {
        return mpsSimulator && mpsSimulator.Read().SetPairRoutingLookahead(first, second);
    }

    TensorStatistics GetTensorStatistics() const override
    {
        if (!mpsSimulator)
            throw std::runtime_error("Tensor statistics require an initialized simulator");
        auto result = statistics;
        result.squaredNorm = mpsSimulator.get()->SquaredNorm();
        result.cacheUsageBytes = mpsSimulator.get()->GetEnvironmentCacheUsageBytes();
        return result;
    }

    std::vector<double> MarginalProbabilities(const Types::qubits_vector &qubits) override
    {
        RequireMarginalQubits(qubits);
        if (qubits.size() == 1)
        {
            const auto site = static_cast<Eigen::Index>(qubits.front());
            return {mpsSimulator.Read().GetProbability(site, true), mpsSimulator.Read().GetProbability(site, false)};
        }
        return IState::MarginalProbabilities(qubits);
    }

    double TotalProbability() override
    {
        RequireQubits(GetNumberOfQubits());
        return 1.;
    }

    std::vector<double> AllProbabilities() override
    {
        RequireQubits(GetNumberOfQubits()); // a register without qubits has no state to list
        // QCSim lists the statevector up to 31 qubits, returns nothing at 32 and throws its own error above: refused
        // here first, as every reader too wide to list (std::length_error).
        if (nrQubits >= sizeof(size_t) * 4)
            throw std::length_error("QCSim lists a matrix product state of at most " + std::to_string(sizeof(size_t) * 4 - 1) + " qubits, not " +
                                    std::to_string(nrQubits));
        const Eigen::VectorXcd probs = mpsSimulator.Read().getRegisterStorage().cwiseAbs2();
        if (static_cast<size_t>(probs.size()) != ListableBasisStateCount(nrQubits))
            throw std::length_error("The basis states of a matrix product state of " + std::to_string(nrQubits) + " qubits cannot all be listed");
        std::vector<double> result(static_cast<size_t>(probs.size()));
        for (Eigen::Index i = 0; i < probs.size(); ++i)
            result[static_cast<size_t>(i)] = probs[i].real();
        return result;
    }

    std::unordered_map<Types::qubit_t, Types::qubit_t> SampleCounts(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (qubits.size() > std::numeric_limits<Types::qubit_t>::digits)
            std::cerr << "Warning: SampleCounts drops bits above the packed outcome width; use SampleCountsMany for wide results" << std::endl;
        return SampleMPSCounts<false>(qubits, shots);
    }

    std::unordered_map<std::vector<bool>, Types::qubit_t> SampleCountsMany(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        return SampleMPSCounts<true>(qubits, shots);
    }

    std::vector<double> ExpectationValues(const std::vector<std::string> &paulis) override
    {
        std::vector<double> result(paulis.size(), 1.);
        std::vector<std::string> selected;
        std::vector<size_t> indices;
        const size_t n = GetNumberOfQubits();
        for (size_t i = 0; i < paulis.size(); ++i)
        {
            if (paulis[i].empty())
                continue;
            std::string pauli = paulis[i];
            if (!RestrictPauliToRegister(pauli, n))
            {
                result[i] = 0.;
                continue;
            }
            pauli.resize(n, 'I');
            for (char &p : pauli)
                p = static_cast<char>(toupper(static_cast<unsigned char>(p)));
            indices.push_back(i);
            selected.push_back(std::move(pauli));
        }
        if (selected.empty())
            return result;
        const auto values = TensorExpectationBatch(mpsSimulator.Inspect(), selected);
        for (size_t i = 0; i < indices.size(); ++i)
            result[indices[i]] = values[i].real();
        return result;
    }

    double ExpectationValue(const std::string &pauliStringOrig) override
    {
        if (pauliStringOrig.empty())
            return 1.0;
        std::string pauliString = pauliStringOrig;
        if (!RestrictPauliToRegister(pauliString, GetNumberOfQubits()))
            return 0.0;
        std::vector<QC::Gates::AppliedGate<Eigen::MatrixXcd>> pauliStringVec;
        pauliStringVec.reserve(pauliString.size());
        for (size_t q = 0; q < pauliString.size(); ++q)
        {
            switch (toupper(pauliString[q]))
            {
            case 'X': {
                QC::Gates::AppliedGate<Eigen::MatrixXcd> ag(xgate.getRawOperatorMatrix(), static_cast<Types::qubit_t>(q));
                pauliStringVec.emplace_back(std::move(ag));
            }
            break;
            case 'Y': {
                QC::Gates::AppliedGate<Eigen::MatrixXcd> ag(ygate.getRawOperatorMatrix(), static_cast<Types::qubit_t>(q));
                pauliStringVec.emplace_back(std::move(ag));
            }
            break;
            case 'Z': {
                QC::Gates::AppliedGate<Eigen::MatrixXcd> ag(zgate.getRawOperatorMatrix(), static_cast<Types::qubit_t>(q));
                pauliStringVec.emplace_back(std::move(ag));
            }
            break;
            case 'I':
                [[fallthrough]];
            default:
                break;
            }
        }
        if (pauliStringVec.empty())
            return 1.0;
        return mpsSimulator.Inspect().ExpectationValue(pauliStringVec).real();
    }

    SimulationType GetSimulationType() const override
    {
        return SimulationType::kMatrixProductState;
    }

    void SaveState() override
    {
        mpsSimulator.Inspect().SaveState();
        SaveDummyState();
        savedNormDeviation = normDeviation;
        normSaved = true;
    }

    void RestoreState() override
    {
        if (normSaved)
        {
            mpsSimulator->RestoreState();
            normDeviation = savedNormDeviation;
        }
        RestoreDummyState();
    }

    void SetMultithreading(bool multithreading = true) override
    {
        enableMultithreading = multithreading;
        if (mpsSimulator)
            mpsSimulator.Read().SetMultithreading(multithreading);
    }

    Types::qubit_t MeasureNoCollapse() override
    {
        if (GetNumberOfQubits() > sizeof(Types::qubit_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the Types::qubit_t type, the outcome will be "
                         "undefined"
                      << std::endl;
        {
            const auto measured = mpsSimulator.Inspect().MeasureNoCollapse();
            Types::qubit_t result = 0;
            Types::qubit_t mask = 1;
            for (Types::qubit_t q = 0; q < measured.size(); ++q)
            {
                if (measured.at(q))
                    result |= mask;
                mask <<= 1;
            }
            return result;
        }
    }

    std::vector<bool> MeasureNoCollapseMany() override
    {
        const auto measured = mpsSimulator.Inspect().MeasureNoCollapse();
        std::vector<bool> res(nrQubits);
        for (size_t i = 0; i < nrQubits; ++i)
            res[i] = measured.at(i);
        return res;
    }

    void ApplyGenericOneQubitGate(Types::qubit_t qubit, const Eigen::Matrix2cd &gate) override
    {
        ApplyKeepingNorm(QC::Gates::AppliedGate<>(gate, qubit), gate, MapCheck::LocalProduct);
        NotifyObservers({qubit});
    }

    void ApplyGenericTwoQubitGate(Types::qubit_t qubit0, Types::qubit_t qubit1, const Eigen::Matrix4cd &gate) override
    {
        const QC::Gates::AppliedGate<> op(gate, qubit0, qubit1);
        const auto action = PairMatrixAction(op.getRawOperatorMatrix());
        if (action == MapCheck::ScaledSwap && gate(0, 0) == 1.)
            return ApplySwap(qubit0, qubit1);
        ApplyKeepingNorm(op, gate, action);
        // A spectator must not re-seed history discarded by a local projection.
        if (action == MapCheck::LocalProduct)
            ValidateDummyHistoryMap();
        else
            RecordTwoQubitMatrix(qubit0, qubit1, gate, action);
        NotifyObservers({qubit0, qubit1});
    }

    // Applies a generic gate so that the chain stays normalized and its reads valid (see IState::NormDeviation).
    // A matrix that is not unitary leaves the Schmidt values of the chain stale, not only a weight. QCSim applies
    // one as the one operator of a channel: weighed on the state, normalized, with the environments of the chain
    // kept from there on, at the cost of a gate and without a sweep over the chain; one that leaves nothing of the
    // state is refused with the chain as it was. A matrix it takes for unitary can still move the norm by less than
    // it tells from rounding, and many of them by their sum: the deviations add up, and once they pass the tolerance
    // the chain is rebuilt from its tensors, which normalizes it.
    template <class Matrix> void ApplyKeepingNorm(const QC::Gates::AppliedGate<> &agate, const Matrix &gate, MapCheck action)
    {
        if (!agate.isUnitary()) // tested once: the gate keeps what it found for QCSim
        {
            try
            {
                mpsSimulator->ApplyGate(agate);
            }
            catch (const std::domain_error &)
            {
                throw std::runtime_error("The matrix of the generic gate leaves no state: a matrix product state cannot hold a state of zero norm");
            }
            if (action == MapCheck::LocalProduct)
                RecordLocalFilter(agate);
            else if (action == MapCheck::None)
                InvalidateDummyHistory();
            return;
        }
        mpsSimulator->ApplyGate(agate);
        normDeviation += NormDeviation(gate);
        if (normDeviation <= kNormDeviationTolerance)
            return;
        normDeviation = 0.;
        if (nrQubits > 1)
        {
            InvalidateDummyHistory();
            return mpsSimulator->RepairGauge();
        }
        // One site has no bond to rebuild: it is scaled by its own weight, that of its two basis states.
        const double weight = mpsSimulator.Read().getBasisStateProbability(size_t{0}) + mpsSimulator.Read().getBasisStateProbability(size_t{1});
        if (weight > 0. && std::isfinite(weight))
            mpsSimulator->ApplyGate(QC::Gates::AppliedGate<>(Eigen::Matrix2cd(Eigen::Matrix2cd::Identity() / std::sqrt(weight)), 0));
    }

    void ApplyP(Types::qubit_t qubit, double lambda) override
    {
        pgate.SetPhaseShift(lambda);
        mpsSimulator->ApplyGate(pgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyX(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(xgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyY(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(ygate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyZ(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(zgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyH(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(h, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyS(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(sgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySDG(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(sdggate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyT(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(tgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyTDG(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(tdggate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySx(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(sxgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySxDAG(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(sxdaggate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyK(Types::qubit_t qubit) override
    {
        mpsSimulator->ApplyGate(k, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyRx(Types::qubit_t qubit, double theta) override
    {
        rxgate.SetTheta(theta);
        mpsSimulator->ApplyGate(rxgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyRy(Types::qubit_t qubit, double theta) override
    {
        rygate.SetTheta(theta);
        mpsSimulator->ApplyGate(rygate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyRz(Types::qubit_t qubit, double theta) override
    {
        rzgate.SetTheta(theta);
        mpsSimulator->ApplyGate(rzgate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) override
    {
        ugate.SetParams(theta, phi, lambda, gamma);
        mpsSimulator->ApplyGate(ugate, static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(cygate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(czgate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) override
    {
        cpgate.SetPhaseShift(lambda);
        mpsSimulator->ApplyGate(cpgate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(lambda / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        crxgate.SetTheta(theta);
        mpsSimulator->ApplyGate(crxgate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        crygate.SetTheta(theta);
        mpsSimulator->ApplyGate(crygate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        crzgate.SetTheta(theta);
        mpsSimulator->ApplyGate(crzgate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(ch, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(std::sqrt(2.)));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        mpsSimulator->ApplyGate(csxdag, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(std::sqrt(2.)));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        mpsSimulator->ApplyGate(swapgate, static_cast<unsigned int>(qubit1), static_cast<unsigned int>(qubit0));
        RecordExecutedTwoQubitGate(qubit0, qubit1, true, 4.);
        NotifyObservers({qubit1, qubit0});
    }

    void ApplyCCX(Types::qubit_t qubit0, Types::qubit_t qubit1, Types::qubit_t qubit2) override
    {
        {
            DecompositionScope scope(*this);
            const size_t q1 = qubit0;
            const size_t q2 = qubit1;
            const size_t q3 = qubit2;
            mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(q3), static_cast<unsigned int>(q2));
            RecordExecutedTwoQubitGate(qubit1, qubit2, false, 2.);
            NotifyObservers({qubit1, qubit2});
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            mpsSimulator->ApplyGate(csxdag, static_cast<unsigned int>(q3), static_cast<unsigned int>(q2));
            RecordExecutedTwoQubitGate(qubit1, qubit2, false, 2.);
            NotifyObservers({qubit1, qubit2});
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(q3), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(qubit0, qubit2, false, 2.);
            NotifyObservers({qubit0, qubit2});
        }
        NotifyObservers({qubit2, qubit1, qubit0});
    }

    void ApplyCSwap(Types::qubit_t ctrl_qubit, Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        {
            DecompositionScope scope(*this);
            const size_t q1 = ctrl_qubit;
            const size_t q2 = qubit0;
            const size_t q3 = qubit1;
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q3));
            RecordExecutedTwoQubitGate(qubit1, qubit0, false, 2.);
            NotifyObservers({qubit1, qubit0});
            mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(q3), static_cast<unsigned int>(q2));
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit0, false, 2.);
            NotifyObservers({ctrl_qubit, qubit0});
            pgate.SetPhaseShift(M_PI);
            mpsSimulator->ApplyGate(pgate, static_cast<unsigned int>(q3));
            NotifyObservers({qubit1});
            pgate.SetPhaseShift(-M_PI_2);
            mpsSimulator->ApplyGate(pgate, static_cast<unsigned int>(q2));
            NotifyObservers({qubit0});
            mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(q3), static_cast<unsigned int>(q2));
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit0, false, 2.);
            NotifyObservers({ctrl_qubit, qubit0});
            pgate.SetPhaseShift(M_PI);
            mpsSimulator->ApplyGate(pgate, static_cast<unsigned int>(q3));
            NotifyObservers({qubit1});
            mpsSimulator->ApplyGate(csx, static_cast<unsigned int>(q3), static_cast<unsigned int>(q1));
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit1, false, 2.);
            NotifyObservers({ctrl_qubit, qubit1});
            mpsSimulator->ApplyGate(cxgate, static_cast<unsigned int>(q2), static_cast<unsigned int>(q3));
            RecordExecutedTwoQubitGate(qubit1, qubit0, false, 2.);
            NotifyObservers({qubit1, qubit0});
        }
        NotifyObservers({qubit1, qubit0, ctrl_qubit});
    }

    void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) override
    {
        cugate.SetParams(theta, phi, lambda, gamma);
        mpsSimulator->ApplyGate(cugate, static_cast<unsigned int>(tgt_qubit), static_cast<unsigned int>(ctrl_qubit));
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.) * std::cos((phi + lambda) / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    std::unique_ptr<ISimulator> Clone() override
    {
        return CloneForExecution(NextCloneSeed());
    }

    std::unique_ptr<ISimulator> CloneForExecution(uint64_t seed) override
    {
        auto cloned = std::make_unique<QCSimMPSSimulator>();
        cloned->nrQubits = nrQubits;
        cloned->normDeviation = normDeviation;
        cloned->savedNormDeviation = savedNormDeviation;
        cloned->normSaved = normSaved;
        cloned->enableMultithreading = enableMultithreading;
        cloned->lookaheadDepth = lookaheadDepth;
        cloned->automaticRoutingDepth = automaticRoutingDepth;
        cloned->lookaheadDepthWithHeuristic = lookaheadDepthWithHeuristic;
        cloned->useOptimalMeetingPosition = useOptimalMeetingPosition;
        cloned->upcomingGates = upcomingGates;
        cloned->upcomingGateIndex = upcomingGateIndex;
        cloned->boundedRoutingOperations = boundedRoutingOperations;
        cloned->boundedRoutingOperationsQubits = boundedRoutingOperationsQubits;
        cloned->growthFactorGate = growthFactorGate;
        cloned->growthFactorSwap = growthFactorSwap;
        if (mpsSimulator)
        {
            cloned->statistics = statistics;
            cloned->mpsSimulator = mpsSimulator.Read().Clone();
            cloned->gateCounterObserver = std::make_shared<GateCounterObserver>(cloned->upcomingGateIndex);
            cloned->RegisterObserver(cloned->gateCounterObserver);
            cloned->curMaxBondDim = curMaxBondDim;
            cloned->mpsSimulator.Read().SetMeetingPositionCallback(cloned->meetingPositionCallback);
            InstallBondSummary(*cloned->mpsSimulator, cloned->bondDimensionCallback);
        }
        for (const auto &[key, value] : configuration.GetConfigMap())
            cloned->Configure(key.c_str(), value.c_str());
        cloned->upcomingHasDisentangle = upcomingHasDisentangle;
        cloned->RefreshRoutingSettings();
        CopyRoutingHistoryTo(*cloned);
        if (configuration.IsSet("seed"))
            cloned->SetSeed(seed);
        else
            cloned->SeedForExecution(seed);
        cloned->RefreshRoutingCallback();
        return cloned;
    }

    bool CanSampleSingleQubitMarginal() const override
    {
        return mpsSimulator && UseProbabilitySampling();
    }

  protected:
    // A successful rank-one filter leaves its target in a product state, just
    // like a measurement. An invertible filter preserves the Schmidt ranks.
    void RecordLocalFilter(const QC::Gates::AppliedGate<> &op)
    {
        Types::qubit_t target = op.getQubit1();
        Eigen::Matrix2cd filter;
        if (op.getQubitsNumber() == 1)
            filter = op.getRawOperatorMatrix();
        else
        {
            const auto part = QuantumChannel::LocalPartOfTwoQubitUnitary(op.getRawOperatorMatrix(), filter);
            if (part == QuantumChannel::LocalPart::kSecond)
                target = op.getQubit2();
            else if (part != QuantumChannel::LocalPart::kFirst)
                return; // A scalar identity or a scaled product of two unitaries.
        }
        // Scaling each column changes both determinant terms by the same
        // factor and keeps products of very large or small coefficients in range.
        for (int j = 0; j < 2; ++j)
        {
            const auto column = filter.col(j);
            const double scale = std::max(column.real().cwiseAbs().maxCoeff(), column.imag().cwiseAbs().maxCoeff());
            if (scale > 0.)
            {
                filter(0, j) /= scale;
                filter(1, j) /= scale;
            }
        }
        // As in QCSim's ProjectionLike, allow for rounding only where the
        // products cancel. Even a tiny w in diag(1, w) is a resolved direction.
        const auto ad = filter(0, 0) * filter(1, 1), bc = filter(0, 1) * filter(1, 0);
        constexpr double rounding = 64. * std::numeric_limits<double>::epsilon();
        if (std::abs(ad - bc) <= rounding * (std::abs(ad) + std::abs(bc)))
            RecordDisentangledQubits({target});
    }

    template <bool Many> Utils::Sampling::Counts<Many> SampleMPSCounts(const Types::qubits_vector &qubits, size_t shots)
    {
        Utils::Sampling::Counts<Many> result;
        if (qubits.empty() || !shots)
            return result;
        for (auto q : qubits)
            if (q >= nrQubits)
                throw std::invalid_argument("Qubit index out of bounds");
        if (!mpsSimulator || mpsSimulator.Read().getNrQubits() != nrQubits)
            throw std::runtime_error("The MPS register is not initialized at its allocated width");
        if (UseProbabilitySampling())
        {
            if (TrySingleQubitCounts<Many>(qubits, shots, result))
            {
                mpsSimulator.ForgetWork();
                return result;
            }
            if (TrySparseMarginalCounts<Many>(qubits, shots, result))
            {
                NotifyObservers(qubits);
                return result;
            }
            if (nrQubits > 1 && std::all_of(qubits.begin(), qubits.end(), [&](auto q) { return q == qubits.front(); }))
            {
                // The single-site sampler draws from Maestro's existing stream.
                const double prob0 = mpsSimulator->GetProbability(qubits.front());
                size_t zeros = 0;
                for (size_t shot = 0; shot < shots; ++shot)
                    zeros += uniformZeroOne(rng) < prob0;
                StoreSingleQubitCounts<Many>(qubits.size(), shots, zeros, result);
            }
            else
            {
                // The sampler follows the current logical-to-physical map. Moving a
                // subset to the front would split bonds and could truncate a read.
                result = NativeTensorCounts<Many>(mpsSimulator.Read(), qubits, shots);
            }
        }
        else
        {
            // An explicit collapse sampler measures a temporary state per shot.
            // Calling QCSim directly leaves Maestro's live routing history untouched.
            const std::set<Eigen::Index> selected(qubits.begin(), qubits.end());
            const auto savedState = mpsSimulator->getState();
            try
            {
                for (size_t shot = 0; shot < shots; ++shot)
                {
                    const auto measured = mpsSimulator->MeasureQubits(selected);
                    mpsSimulator->setState(savedState);
                    ++result[Utils::Sampling::Outcome<Many>(qubits.size(), [&](size_t i) { return measured.at(static_cast<Eigen::Index>(qubits[i])); })];
                }
            }
            catch (...)
            {
                mpsSimulator->setState(savedState);
                throw;
            }
        }
        mpsSimulator.ForgetWork();
        NotifyObservers(qubits);
        return result;
    }

    // The bits of a basis state, qubit q as element q. QCSim's size_t overloads take the index as a size_t, which
    // on a 32-bit build cuts a 64-bit index (2^32 on 33 qubits read as 0); the bits never cut it.
    std::vector<bool> BasisStateBits(Types::qubit_t outcome) const
    {
        std::vector<bool> bits(nrQubits, false);
        for (size_t q = 0; q < nrQubits && q < static_cast<size_t>(std::numeric_limits<Types::qubit_t>::digits); ++q)
            bits[q] = ((outcome >> q) & 1) != 0;
        return bits;
    }

    bool UseProbabilitySampling() const
    {
        return !configuration.IsSet("mps_sample_measure_algorithm") || configuration.GetConfiguration("mps_sample_measure_algorithm") == "mps_probabilities";
    }

    // The site's marginal uses its left bond only, O(chi^2), exactly as the
    // native one-qubit sampler, which then draws every shot separately.
    template <bool Many> bool TrySingleQubitCounts(const Types::qubits_vector &qubits, size_t shots, Utils::Sampling::Counts<Many> &result)
    {
        return SingleQubitCounts<Many>(qubits, shots, result, [&](Types::qubit_t q) { return std::optional<double>(mpsSimulator->GetProbability(q)); });
    }

    using SparseSites = boost::container::static_vector<Types::qubit_t, 8>;

    double ProjectorMass(const SparseSites &sites, size_t length, size_t row, std::vector<QC::Gates::AppliedGate<>> &projectors)
    {
        projectors.clear();
        for (size_t i = 0; i < length; ++i)
            projectors.emplace_back((row & Types::BitAt(i)) ? projectOne.getRawOperatorMatrix() : projectZero.getRawOperatorMatrix(), sites[i]);
        const auto weight = mpsSimulator.Read().ExpectationValue(projectors);
        return std::abs(weight.imag()) <= kNormDeviationTolerance ? weight.real() : std::numeric_limits<double>::quiet_NaN();
    }

    // Only contract prefixes actually visited. Cache their Born weights, so inspecting or reseeding the
    // simulator may discard the table without changing which random draws or probabilities a shot uses.
    template <bool Many>
    bool DrawSparsePrefixes(const SparseSites &sites, const std::vector<uint8_t> &positions, size_t shots, Utils::Sampling::Counts<Many> &result)
    {
        auto &chain = mpsSimulator.Read();
        auto &weights = mpsSimulator.Prefixes(sites);
        auto nextRng = rng; // Fall back without advancing the stream if a contraction is invalid.
        std::vector<QC::Gates::AppliedGate<>> projectors;
        for (size_t shot = 0; shot < shots; ++shot)
        {
            size_t row = 0, node = 1;
            for (size_t i = 0; i < sites.size(); ++i)
            {
                double &zero = weights[2 * node], &one = weights[2 * node + 1];
                if (zero < 0.)
                {
                    projectors.reserve(sites.size());
                    double p0, p1;
                    if (i == 0)
                    {
                        p0 = chain.GetProbability(sites[i], true);
                        p1 = chain.GetProbability(sites[i], false);
                    }
                    else
                    {
                        p0 = ProjectorMass(sites, i + 1, row, projectors);
                        // Contract a small complement directly to preserve rare outcomes.
                        p1 = p0 <= .5 * weights[node] ? weights[node] - p0 : ProjectorMass(sites, i + 1, row | Types::BitAt(i), projectors);
                    }
                    const double mass = p0 + p1;
                    if (!std::isfinite(mass) || mass <= 0. || p0 < -mass * kNormDeviationTolerance || p1 < -mass * kNormDeviationTolerance ||
                        std::abs(mass - weights[node]) > kNormDeviationTolerance * weights[node])
                    {
                        result.clear();
                        return false;
                    }
                    zero = std::max(0., p0);
                    one = std::max(0., p1);
                }
                const double draw = Utils::RandomStream::Uniform(nextRng), mass = zero + one;
                const bool bit = one < zero ? draw < one / mass : draw >= zero / mass;
                if (bit)
                    row |= Types::BitAt(i);
                node = 2 * node + bit;
            }
            ++result[Utils::Sampling::Outcome<Many>(positions.size(), [&](size_t i) { return (row & Types::BitAt(positions[i])) != 0; })];
        }
        rng = nextRng;
        return true;
    }

    // QCSim reuses common prefixes of the Z strings. Their inverse parity transform gives the joint
    // Born probabilities. Contract rare rows directly: subtracting near-equal moments can lose their weight.
    bool SparseProbabilities(const SparseSites &sites, bool useParity, std::vector<double> &probabilities)
    {
        std::vector<QC::Gates::AppliedGate<>> projectors;
        projectors.reserve(sites.size());
        if (useParity)
        {
            auto &chain = mpsSimulator.Read();
            // QCSim returns one for an all-I string. Contract an actual identity to check the norm.
            projectors.emplace_back(Eigen::Matrix2cd::Identity(), sites.front());
            const auto norm = chain.ExpectationValue(projectors);
            if (!(std::abs(norm - 1.) <= kNormDeviationTolerance))
                return false;
            probabilities[0] = norm.real();
            std::vector<std::string> paulis;
            paulis.reserve(probabilities.size() - 1);
            for (size_t mask = 1; mask < probabilities.size(); ++mask)
            {
                auto &pauli = paulis.emplace_back(nrQubits, 'I');
                for (size_t bit = 0; bit < sites.size(); ++bit)
                    if (mask & Types::BitAt(bit))
                        pauli[sites[bit]] = 'Z';
            }
            const auto moments = chain.ExpectationValues(paulis);
            for (size_t i = 0; i < moments.size(); ++i)
            {
                if (!(std::abs(moments[i].imag()) <= kNormDeviationTolerance && std::abs(moments[i].real()) <= 1. + kNormDeviationTolerance))
                    return false;
                probabilities[i + 1] = moments[i].real();
            }
            Utils::Sampling::InverseParityTransform(probabilities);
        }
        double total = 0.;
        for (size_t row = 0; row < probabilities.size(); ++row)
        {
            double weight = probabilities[row] / static_cast<double>(probabilities.size());
            if (!useParity || weight <= std::sqrt(std::numeric_limits<double>::epsilon()))
                weight = ProjectorMass(sites, sites.size(), row, projectors);
            if (!std::isfinite(weight) || weight < -kNormDeviationTolerance)
                return false;
            probabilities[row] = std::max(0., weight);
            total += probabilities[row];
        }
        return std::abs(total - 1.) <= kNormDeviationTolerance;
    }

    // A dispersed subset or a small subset late in the physical chain can visit many unmeasured sites on
    // every native shot. Contract the marginal without moving or splitting a bond.
    template <bool Many> bool TrySparseMarginalCounts(const Types::qubits_vector &qubits, size_t shots, Utils::Sampling::Counts<Many> &result)
    {
        if (nrQubits < 16)
            return false;
        SparseSites sites, physical;
        auto &chain = mpsSimulator.Read();
        const auto &map = chain.getQubitsMap();
        for (const auto q : qubits)
            if (std::find(sites.begin(), sites.end(), q) == sites.end())
            {
                if (sites.size() == sites.capacity())
                    return false;
                sites.push_back(q);
                physical.push_back(map[q]);
            }
        std::sort(physical.begin(), physical.end());
        const size_t last = physical.back(), cachedPrefix = static_cast<size_t>(std::ilogb(static_cast<double>(shots)));
        if (sites.size() < 2 || last + 1 <= std::max(cachedPrefix, sites.size() * 2) || !AllowMultinomialCounts())
            return false;
        const size_t outcomes = size_t{1} << sites.size();
        const double interval = static_cast<double>(last - physical.front() + 1), bond = static_cast<double>(chain.getMaxBondDimension());
        const bool compactTail = static_cast<double>(physical.front()) >= 4 * interval && bond * interval <= last + 1;
        const bool multinomial = Utils::Sampling::PreferMultinomialRows(shots, outcomes);
        const double nativeWork = static_cast<double>(shots) * (last + 1 - cachedPrefix);
        // A full marginal is shared by every ordering of its selected sites. Output positions are
        // mapped back to the caller below. Keep the existing conditional draw order for compact tails.
        if (!compactTail || multinomial)
            std::sort(sites.begin(), sites.end());
        const double readWork = mpsSimulator.PreviousWork(sites) + nativeWork;
        // A fresh table must clearly beat the native pass: a density environment contracts both ket
        // and bra for each local branch. Repeated reads can amortize it against work already done.
        const double preparationBudget = readWork - .5 * nativeWork;
        // Beyond the j-th selected site, all nonempty prefixes on the first j sites can share the
        // contraction through the next gap. A projector carries a matrix, a native shot a vector.
        double parityVisits = static_cast<double>(outcomes - 1);
        for (size_t j = 1; j < physical.size(); ++j)
            parityVisits += static_cast<double>((size_t{1} << j) - 1) * (physical[j] - physical[j - 1]);
        const double stringsBytes = 3. * outcomes * nrQubits;
        const double parityWork = parityVisits * bond + stringsBytes / (sizeof(std::complex<double>) * bond * bond);
        const double projectorWork = static_cast<double>(outcomes) * interval * bond;
        auto sampleNative = [&] {
            result = NativeTensorCounts<Many>(chain, qubits, shots);
            // Credit only successful draws. Inspections can evict weights without changing this sampling
            // history; reseeding or mutating the register starts the comparison afresh.
            mpsSimulator.RecordWork(sites, readWork);
            return true;
        };
        if (!compactTail && std::min(parityWork, projectorWork) > preparationBudget)
            return sampleNative();
        if (compactTail && multinomial && projectorWork > readWork)
            return sampleNative();
        auto options = SamplingOptions();
        const double bondMatrixBytes = sizeof(Eigen::MatrixXcd) + sizeof(std::complex<double>) * bond * bond;
        // Reserve lookup positions, one temporary output key and both retained tables before handing
        // the remaining budget to the draw plan. A wide key packs its bits into machine words.
        const size_t bits = Many ? qubits.size() : std::min<size_t>(qubits.size(), std::numeric_limits<Types::qubit_t>::digits);
        const size_t keyBytes = Many ? bits / 8 + sizeof(size_t) + sizeof(std::vector<bool>) : sizeof(Types::qubit_t);
        const size_t tableBytes = (size_t{3} << sites.capacity()) * sizeof(double);
        if (bits > options.memoryBytes || keyBytes + tableBytes + 4096 > options.memoryBytes - bits)
            return false;
        options.memoryBytes -= bits + keyBytes + tableBytes;
        // The batch also holds three copies of the Pauli labels and an environment at each shared prefix.
        const double workspace = 6 * bondMatrixBytes + interval * sizeof(Eigen::Matrix2cd) + outcomes * sizeof(double);
        if (workspace > options.memoryBytes)
            return false;
        const double prefixBytes = interval * bondMatrixBytes;
        const bool useParity = !compactTail && parityWork <= projectorWork && prefixBytes <= QC::TensorNetworks::ObservableCacheBytes &&
                               workspace + prefixBytes + stringsBytes + outcomes * (6 * sizeof(std::string) + 12 * sizeof(size_t)) <= options.memoryBytes;
        if (!compactTail && !useParity && projectorWork > preparationBudget)
            return sampleNative();
        std::vector<uint8_t> positions(bits);
        for (size_t i = 0; i < bits; ++i)
            positions[i] = static_cast<uint8_t>(std::find(sites.begin(), sites.end(), qubits[i]) - sites.begin());
        if (compactTail && !multinomial)
        {
            if (!DrawSparsePrefixes<Many>(sites, positions, shots, result))
                return false;
            mpsSimulator.RecordWork(sites, readWork);
            return true;
        }

        auto &probabilities = mpsSimulator.Marginal(sites, useParity);
        if (probabilities.empty())
        {
            std::vector<double> computed(outcomes);
            if (!SparseProbabilities(sites, useParity, computed))
                return false;
            probabilities = std::move(computed);
        }
        options.family = multinomial ? Utils::Sampling::Family::Multinomial : Utils::Sampling::Family::Cdf;
        const Utils::Sampling::Prepared plan(
            outcomes, shots, [&](size_t row) { return probabilities[row]; }, options);
        result = Utils::Sampling::Count<Many>(
            plan, shots, bits, [&](size_t row, size_t bit) { return (row & Types::BitAt(positions[bit])) != 0; },
            [&] { return Utils::RandomStream::Uniform(rng); });
        mpsSimulator.RecordWork(sites, readWork);
        return true;
    }

    std::vector<double> CurrentBondDimensions() const override
    {
        if (!mpsSimulator)
            return {};
        const auto dims = mpsSimulator.get()->getBondDimensions();
        return {dims.begin(), dims.end()};
    }

    std::vector<long long> CurrentRoutingMap() const override
    {
        if (mpsSimulator)
            return ReadRoutingMap(mpsSimulator.get());
        return {};
    }

    void RefreshRoutingCallback() override
    {
        RefreshBoundedRouting();
        const bool active = IsRoutingLookaheadEnabled() && !upcomingGates.empty();
        if (mpsSimulator)
            mpsSimulator.Read().SetMeetingPositionCallback(active ? meetingPositionCallback : nullptr);
    }

    inline static const QC::Operators::ZeroProjection<> projectZero;
    inline static const QC::Operators::OneProjection<> projectOne;

    // A gate, restore, relabel or reseed starts a new sampling history, even if it later throws.
    // Read-only queries retain that history, whether or not they rebuild the native representation.
    // Only the most recent subset owns a table (at most 512 prefix and 256 joint weights).
    class SampledMPS
    {
        using Chain = QC::TensorNetworks::MPSSimulator;
        std::unique_ptr<Chain> chain;
        SparseSites measured, previous;
        double previousWork = 0.;
        std::vector<double> weights, marginal;
        bool parityMarginal = false;

        void Select(const SparseSites &sites)
        {
            if (measured != sites)
            {
                weights.clear();
                marginal.clear();
                measured = sites;
            }
        }

      public:
        void operator=(std::unique_ptr<Chain> replacement)
        {
            previous.clear();
            measured.clear();
            chain = std::move(replacement);
        }

        explicit operator bool() const
        {
            return static_cast<bool>(chain);
        }

        const Chain *get() const
        {
            return chain.get();
        }

        Chain *get()
        {
            previous.clear();
            measured.clear();
            return chain.get();
        }

        Chain *operator->()
        {
            return get();
        }

        Chain &operator*()
        {
            return *get();
        }

        // Observations and execution settings that leave the tensors and their map untouched.
        Chain &Read()
        {
            return *chain;
        }

        // QCSim may rebuild environments or the canonical form for these observations. Drop weights
        // conservatively while preserving the number of earlier samples used for dispatch.
        Chain &Inspect()
        {
            measured.clear();
            return *chain;
        }

        double PreviousWork(const SparseSites &sites) const
        {
            return previous == sites ? previousWork : 0.;
        }

        void RecordWork(const SparseSites &sites, double work)
        {
            previous = sites;
            previousWork = work;
        }

        void ForgetWork()
        {
            previous.clear();
        }

        std::vector<double> &Prefixes(const SparseSites &sites)
        {
            Select(sites);
            if (weights.empty())
            {
                weights.assign(size_t{2} << sites.size(), -1.);
                weights[1] = 1.;
            }
            return weights;
        }

        std::vector<double> &Marginal(const SparseSites &sites, bool useParity)
        {
            Select(sites);
            if (parityMarginal != useParity)
            {
                marginal.clear();
                parityMarginal = useParity;
            }
            return marginal;
        }
    } mpsSimulator;

    double normDeviation = 0.;      // how far the generic gates QCSim took for unitary may have moved its norm since it was last rebuilt
    double savedNormDeviation = 0.; // its value at SaveState
    bool normSaved = false;         // whether the chain holds a save
};
} // namespace Simulators::Private
#endif
