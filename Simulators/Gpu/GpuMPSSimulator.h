#pragma once
#if defined(INCLUDED_BY_FACTORY) && defined(__linux__)
#include "../Core/Factory.h"
#include "GpuTensorChainSimulator.h"

namespace Simulators::Private
{
// matrix_product_state backend. Owns exactly one native Gpu implementation.
class GpuMPSSimulator : public GpuTensorChainSimulator, public ILocalFusionPairPolicy
{
  public:
    GpuMPSSimulator() : GpuTensorChainSimulator(false)
    {
        configuration.SetConfiguration("method", "matrix_product_state");
        configuration.SetConfiguration("matrix_product_state_max_bond_dimension", "128");
        configuration.SetConfiguration("matrix_product_operator_max_bond_dimension", "128");
    }

    const char *MethodName() const override
    {
        return "matrix_product_state";
    }

    bool ShouldReleaseLocalFusionPair(Types::qubit_t first, Types::qubit_t second) const override
    {
        // The native GPU MPS router can place distant pairs more cheaply later.
        // Release early when the operands are adjacent or need just one swap.
        constexpr long long maxRoutingSwaps = 1;
        const auto map = CurrentRoutingMap();
        if (map.size() != nrQubits || first >= map.size() || second >= map.size())
            return false;
        const auto [left, right] = std::minmax(map[first], map[second]);
        return left >= 0 && right > left && static_cast<size_t>(right) < map.size() && right - left <= 1 + maxRoutingSwaps;
    }

    void Initialize() override
    {
        statistics = {};
        ResetLiveSiteRanks();
        normDeviation = 0.;
        normSaved = false; // the chain is replaced, and its save with it
        RefreshRoutingSettings();
        InvalidateDummyHistory();
        ClearSavedRoutingState();
        if (nrQubits)
        {
            auto initializationLock = GpuLibrary::GetInstance()->LockInitialization();
            const int gpuDevice = configuration.IsSet("gpu_device") ? Configuration::ParseGpuDevice(configuration.GetConfiguration("gpu_device"))
                                                                    : SimulatorsFactory::ResolveGpuDevice();
            configuration.SetConfiguration("gpu_device", std::to_string(gpuDevice));
            if (!SimulatorsFactory::GetGpuLibrary(gpuDevice))
                throw std::runtime_error("GpuState::Initialize: Unable to initialize GPU device " + std::to_string(gpuDevice));
            SetSwapGatesRelabelQubits(GpuLibrary::GetInstance()->MPSSwapRelabels());
            {
                mps = SimulatorsFactory::CreateGpuLibMPSSim(gpuDevice);
                if (mps)
                {
                    mps->SetCallbackContext(static_cast<GpuTensorChainSimulator *>(this));
                    curMaxBondDim = 1;
                    mps->InstallBondSummary(&GpuTensorChainSimulator::BondSummaryCallback, &GpuTensorChainSimulator::BondDimCallback);
                    for (const auto &[key, value] : configuration.GetConfigMap())
                        if (key != "method")
                            Configure(key.c_str(), value.c_str());
                    const bool res = mps->Create(nrQubits);
                    if (!res)
                        throw std::runtime_error("GpuState::Initialize: Failed to create "
                                                 "and initialize the MPS state.");
                }
                else
                    throw std::runtime_error("GpuState::Initialize: Failed to create the MPS state.");
                if (!useOptimalMeetingPosition)
                    mps->SetUseOptimalMeetingPosition(false);
            }
            if (GetGpuDevice() != gpuDevice)
                throw std::runtime_error("GpuState::Initialize: GPU plugin did not confirm the requested "
                                         "device; update the GPU library");
        }
    }

    void InitializeToBasisState(size_t num_qubits, Types::qubit_t basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        const bool created = mps->CreateWithBasisState(nrQubits, static_cast<unsigned long long>(basisState));
        if (!created)
            throw std::runtime_error("GpuState::InitializeToBasisState: Failed to initialize the "
                                     "state.");
    }

    void InitializeToBasisState(size_t num_qubits, const std::vector<bool> &basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        bool created = true;
        {
            std::vector<unsigned char> stateBits(num_qubits, 0);
            for (size_t q = 0; q < num_qubits && q < basisState.size(); ++q)
                stateBits[q] = basisState[q] ? 1 : 0;
            created = mps->CreateWithBasisStateBits(nrQubits, stateBits);
        }
        if (!created)
            throw std::runtime_error("GpuState::InitializeToBasisState: Failed to initialize the "
                                     "state.");
    }

    void Reset() override
    {
        normDeviation = 0.;
        if (mps)
        {
            mps->Reset();
            curMaxBondDim = 1;
        }
        upcomingGateIndex = 0;
        ResetLiveSiteRanks();
        ResetDummySimulator();
    }

    void SetInitialQubitsMap(const std::vector<long long int> &initialMap) override
    {
        if (mps)
        {
            RelabelMap(initialMap, [&] { RequireGateSuccess(mps->SetInitialQubitsMap(initialMap), "initial qubit map"); });
        }
    }

    void SetUseOptimalMeetingPosition(bool enable) override
    {
        useOptimalMeetingPosition = enable;
        RefreshRoutingSettings();
        if (mps)
            mps->SetUseOptimalMeetingPosition(enable);
        RefreshRoutingCallback();
    }

    void Configure(const char *key, const char *value) override
    {
        if (!key || !value)
            return;
        if (std::string("gpu_device") == key)
        {
            const int device = Configuration::ParseGpuDevice(value);
            if ((mps) && device != Configuration::ParseGpuDevice(configuration.GetConfiguration(key)))
                throw std::invalid_argument("gpu_device cannot change after initialization; clear the "
                                            "simulator first");
            configuration.SetConfiguration(key, std::to_string(device));
            return;
        }
        const auto svdGroup = Configuration::GpuSvdSettingGroup(key);
        if (!svdGroup.empty())
        {
            const bool enabled = Configuration::ParseGpuSvdFlag(value);
            const bool gesvd = svdGroup == key;
            const char algorithm = std::string(key).back();
            const auto apply = [algorithm, enabled](auto &backend) {
                if (!backend)
                    return true;
                if (algorithm == 'j')
                    return backend->SetGesvdJ(enabled);
                if (algorithm == 'p')
                    return backend->SetGesvdP(enabled);
                return backend->SetGesvdR(enabled);
            };
            const auto applyGesvd = [enabled](auto &backend) {
                if (!enabled || !backend)
                    return true;
                return backend->SetGesvdJ(false) && backend->SetGesvdP(false) && backend->SetGesvdR(false);
            };
            bool applied = true;
            if (svdGroup == "matrix_product_state_use_gesvd")
                applied = gesvd ? applyGesvd(mps) : apply(mps);
            if (!applied)
                throw std::runtime_error(std::string("GPU library cannot apply ") + key + "; an updated GPU plugin may be required");
            configuration.SetConfiguration(key, value);
            if (mps)
                ConfigureSplits(mps->Extensions(), true);
            return;
        }
        if (std::string("method") == key)
        {
            ValidateMethod(value);
            configuration.SetConfiguration(key, value);
            return;
        }
        if (std::string(key) == "precision" || std::string(key) == "use_double_precision")
        {
            // Precision is immutable after native storage is allocated.
            // Replayed settings take effect after Clear and Initialize.
            const bool useDouble = Configuration::ParsePrecision(key, value);
            if ((mps && mps->IsCreated()))
                return;
            if ((mps && !mps->SetDataType(useDouble)))
                throw std::runtime_error("GPU precision configuration failed");
            configuration.SetConfiguration(key, value);
            return;
        }
        if (!configuration.WasApplied(key, value))
            configuration.SetConfiguration(key, value);
        if (mps)
        {
            const auto api = mps->Extensions();
            const std::string_view setting(key);
            if (setting == "tensor_pair_routing")
            {
                const int mode = RoutingConfig::PairMode(value);
                RequireGateSuccess(api.Call(&GpuApi::MPSSetPairRoutingMode, mode), key);
                nativePairHints = mode == 2 && api.Has(&GpuApi::MPSSetPairRoutingLookahead);
            }
            else if (setting == "tensor_track_peak_bond")
            {
                trackPeakBond = RoutingConfig::ParseFlag(value);
                mps->InstallBondSummary(trackPeakBond ? &GpuTensorChainSimulator::BondSummaryCallback : nullptr,
                                         trackPeakBond ? &GpuTensorChainSimulator::BondDimCallback : nullptr);
            }
            else if (setting == "jacobi_svd_limit" || setting == "mps_use_gram_split")
                ConfigureSplits(api, true);
            else if (setting == "keep_nonzero_singular_values")
                RequireGateSuccess(api.Call(&GpuApi::MPSSetKeepNonzeroSingularValues, RoutingConfig::ParseFlag(value)), key);
            else if (setting == "tensor_cut_statistics")
            {
                const bool enabled = RoutingConfig::ParseFlag(value);
                RequireGateSuccess(api.Call(&GpuApi::MPSSetCutObserver, &statistics, enabled ? &CutCallback : nullptr), key);
                statistics.observingCuts = enabled;
            }
            else if (setting == "mps_environment_cache_bytes")
                RequireGateSuccess(api.Call(&GpuApi::MPSSetEnvironmentCacheBytes, std::stoull(value)), key);
            else if (setting == "mps_prefix_sampling")
                RequireGateSuccess(api.Call(&GpuApi::MPSSetUsePrefixSampling, RoutingConfig::ParseFlag(value)), key);
            else if (setting == "mps_shot_major_sampling")
                RequireGateSuccess(api.Call(&GpuApi::MPSSetShotMajorSampling, RoutingConfig::ParseFlag(value)), key);
        }
        RefreshRoutingSettings();
        if (std::string("seed") == key)
        {
            const uint64_t seed = std::stoull(value);
            SeedAuxiliaryRng(seed);
            nextSeedStream = 0;
            if (mps)
                mps->SetSeed(seed);
            return;
        }
        if (std::string("matrix_product_state_truncation_threshold") == key || std::string("matrix_product_operator_truncation_threshold") == key)
        {
            const double singularValueThreshold = std::stod(value);
            if (singularValueThreshold >= 0.)
            {
                if (mps)
                    mps->SetCutoff(singularValueThreshold);
            }
        }
        else if (std::string("matrix_product_state_truncation_mode") == key || std::string("matrix_product_operator_truncation_mode") == key)
        {
            int truncationMode = -1;
            if (std::string("relative_max") == value)
                truncationMode = 0;
            else if (std::string("discarded_weight") == value)
                truncationMode = 1;
            if (truncationMode >= 0)
            {
                if (mps)
                    mps->SetTruncationMode(truncationMode);
            }
        }
        else if (std::string("matrix_product_state_max_bond_dimension") == key || std::string("matrix_product_operator_max_bond_dimension") == key)
        {
            const long long int chi = std::stoi(value);
            if (chi > 0)
            {
                const std::string bondDimension(value);
                for (const char *alias : {"matrix_product_state_max_bond_dimension", "matrix_product_operator_max_bond_dimension"})
                    if (!configuration.WasApplied(alias, bondDimension))
                        configuration.SetConfiguration(alias, bondDimension);
                RefreshRoutingSettings();
                if (mps)
                    mps->SetMaxExtent(chi);
                if (dummySim)
                    dummySim->SetMaxBondDimension(EffectiveLookaheadMaxBondDimension(dummySim->getNrQubits(), chi));
            }
        }
    }

    std::string GetConfiguration(const char *key) const override
    {
        if (!key)
            return {};
        if (std::string(key) == "precision" || std::string(key) == "use_double_precision")
        {
            const bool useDouble = mps ? mps->IsDoublePrecision() : configuration.GetConfiguration("precision") == "double";
            return std::string(key) == "precision" ? (useDouble ? "double" : "single") : (useDouble ? "1" : "0");
        }
        if (!key)
            return {};
        const auto svdGroup = Configuration::GpuSvdSettingGroup(key);
        if (!svdGroup.empty())
        {
            if (svdGroup == key)
            {
                const auto readGesvd = [](const auto &backend) { return !backend->GetGesvdJ() && !backend->GetGesvdP() && !backend->GetGesvdR(); };
                if (svdGroup == "matrix_product_state_use_gesvd" && mps)
                    return readGesvd(mps) ? "true" : "false";
            }
            const char algorithm = std::string(key).back();
            const auto read = [algorithm](const auto &backend) {
                if (algorithm == 'j')
                    return backend->GetGesvdJ();
                if (algorithm == 'p')
                    return backend->GetGesvdP();
                return backend->GetGesvdR();
            };
            if (svdGroup == "matrix_product_state_use_gesvd" && mps)
                return read(mps) ? "true" : "false";
        }
        if (std::string("method") == key)
            return MethodName();
        return configuration.GetConfiguration(key);
    }

    size_t AllocateQubits(size_t num_qubits) override
    {
        if (mps)
            return 0;
        const size_t oldNrQubits = nrQubits;
        nrQubits += num_qubits;
        return oldNrQubits;
    }

    void Clear() override
    {
        normDeviation = 0.;
        normSaved = false; // the chain is replaced, and its save with it
        mps = nullptr;
        nrQubits = 0;
        ClearDummySimulator();
        upcomingGateIndex = 0;
        upcomingGates.clear();
    }

    size_t Measure(const Types::qubits_vector &qubits) override
    {
        if (qubits.size() > std::numeric_limits<size_t>::digits)
            throw std::invalid_argument("Use MeasureMany for wide measurements");
        const auto bits = MeasureMany(qubits);
        size_t result = 0;
        for (size_t i = 0; i < bits.size(); ++i)
            result |= size_t(bits[i]) << i;
        return result;
    }

    std::vector<bool> CollapseSites(const Types::qubits_vector &qubits)
    {
        return Collapse<unsigned int>(qubits, [&](auto &sites, auto &bits) {
            if (sites.size() == 1 && mps->Extensions().Has(&GpuApi::MPSMeasureChecked))
                return bool(mps->Extensions().Call(&GpuApi::MPSMeasureChecked, sites.front(), bits.data()));
            return mps->MeasureQubits(sites.size(), sites.data(), bits.data());
        });
    }

    std::vector<bool> MeasureMany(const Types::qubits_vector &qubits) override
    {
        auto bits = CollapseSites(qubits);
        RecordDisentangledQubits(qubits);
        NotifyObservers(qubits);
        return bits;
    }

    void ApplyReset(const Types::qubits_vector &qubits) override
    {
        const auto bits = CollapseSites(qubits);
        std::unordered_set<Types::qubit_t> flipped;
        for (size_t i = 0; i < qubits.size(); ++i)
            if (bits[i] && flipped.insert(qubits[i]).second)
                RequireGateSuccess(mps->ApplyX(static_cast<unsigned int>(qubits[i])), "X");
        RecordDisentangledQubits(qubits);
        NotifyObservers(qubits);
    }

    std::complex<double> ExpectationValueOperators(const Types::qubits_vector &qubits, const std::vector<Eigen::MatrixXcd> &matrices) override
    {
        if (!mps)
            return IState::ExpectationValueOperators(qubits, matrices);
        TensorQueries::Operators(qubits, matrices, nrQubits);
        std::vector<int> targets;
        std::vector<double> raw;
        targets.reserve(qubits.size());
        raw.reserve(8 * matrices.size());
        for (size_t i = 0; i < qubits.size(); ++i)
        {
            targets.push_back(TensorQueries::Count(qubits[i]));
            for (Eigen::Index e = 0; e < 4; ++e)
            {
                raw.push_back(matrices[i].data()[e].real());
                raw.push_back(matrices[i].data()[e].imag());
            }
        }
        return mps->ExpectationValueOperators(targets, raw);
    }

    void MoveAtBeginningOfChain(const Types::qubits_vector &qubits) override
    {
        if (!mps)
            return IState::MoveAtBeginningOfChain(qubits);
        const auto selected = MPOValidation::Qubits(qubits, nrQubits);
        if (selected.empty())
            return;
        mps->MoveAtBeginningOfChain(selected);
        InvalidateDummyHistory();
    }

    std::vector<std::complex<double>> GetStateVector() override
    {
        if (!mps)
            return IState::GetStateVector();
        return mps->GetStateVector();
    }

    void Trim() override
    {
        InvalidateDummyHistory();
        if (mps)
        {
            if (!mps->Trim())
                throw std::runtime_error("GPU MPS trim failed");
        }
        else
            throw std::runtime_error("Trim is only available for GPU MPS and MPO");
    }

    void ReCanonicalize() override
    {
        InvalidateDummyHistory();
        if (mps)
        {
            if (!mps->ReCanonicalize())
                throw std::runtime_error("GPU MPS canonicalization failed");
        }
        else
            throw std::runtime_error("Canonicalization is only available for GPU MPS and MPO");
    }

    std::complex<double> Amplitude(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        double real = 0.0;
        double imag = 0.0;
        {
            std::vector<long int> fixedValues(nrQubits);
            for (size_t i = 0; i < nrQubits; ++i)
                fixedValues[i] = i < std::numeric_limits<Types::qubit_t>::digits ? (outcome >> i) & 1 : 0;
            {
                if (!mps->Amplitude(nrQubits, fixedValues.data(), &real, &imag) || !std::isfinite(real) || !std::isfinite(imag))
                    throw std::runtime_error("GPU MPS amplitude query failed");
            }
        }
        return std::complex<double>(real, imag);
    }

    std::complex<double> ProjectOnZero() override
    {
        return mps->ProjectOnZero();
    }

    // The chain stays normalized, at any width: unitary gates, measurements, channels and truncation keep its norm,
    // and a generic gate whose matrix moves it is applied so that it is restored (ApplyKeepingNorm).
    bool HasBatchApi() const override
    {
        return mps && mps->Extensions().Has(&GpuApi::MPSApplyUnitaries);
    }

    void ApplyUnitaryBatch(const std::vector<Operation> &batch) override
    {
        SubmitUnitaries(mps->Extensions(), batch);
        for (const auto &op : batch)
            normDeviation += NormDeviation(op.matrix);
        if (normDeviation > kNormDeviationTolerance)
        {
            RequireGateSuccess(Renormalize(*mps), "batch gauge repair");
            normDeviation = 0.;
        }
    }

    bool SetPairHint(int first, int second) override
    {
        return mps && mps->Extensions().Call(&GpuApi::MPSSetPairRoutingLookahead, first, second);
    }

    TensorStatistics GetTensorStatistics() const override
    {
        if (!mps)
            throw std::runtime_error("Tensor statistics require an initialized simulator");
        auto result = statistics;
        const auto api = mps->Extensions();
        if (GpuLibrary::GetInstance()->GetFunction("MPSGetLastSvdAlgo"))
            result.lastSvdAlgorithm = mps->GetLastSvdAlgo();
        if (api.Has(&GpuApi::MPSSquaredNorm))
            result.squaredNorm = api.Call(&GpuApi::MPSSquaredNorm);
        return result;
    }

    bool SamplesQuantumChannels() const override
    {
        return mps ? mps->Extensions().Has(&GpuApi::MPSApplyKrausTrajectory)
                     : GpuLibrary::GetInstance()->Optional().MPSApplyKrausTrajectory != nullptr;
    }

    void ApplyQuantumChannel(const Types::qubits_vector &targets, const QuantumChannel &channel) override
    {
        if (!mps)
            throw std::runtime_error("GPU channels require an initialized simulator");
        InvalidateDummyHistory();
        try
        {
            NotificationGuard guard(*this);
            ApplyTrajectory(mps->Extensions(), &GpuApi::MPSApplyKrausTrajectory, targets, channel);
        }
        catch (...)
        {
            InvalidateDummyHistory();
            throw;
        }
        InvalidateDummyHistory();
        NotifyObservers(targets);
    }

    std::vector<double> MarginalProbabilities(const Types::qubits_vector &qubits) override
    {
        RequireMarginalQubits(qubits);
        if (qubits.size() == 1 && mps->Extensions().Has(&GpuApi::MPSQubitDensityMatrix))
        {
            double density[8];
            RequireGateSuccess(mps->Extensions().Call(&GpuApi::MPSQubitDensityMatrix, qubits.front(), density), "local density");
            return {density[0], density[6]};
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
        if (mps)
            return mps->AllProbabilities();
        if (nrQubits >= std::numeric_limits<size_t>::digits)
            throw std::length_error("Full probability enumeration exceeds the basis-index API; query "
                                    "selected bit vectors");
        const size_t numStates = size_t{1} << nrQubits;
        std::vector<double> result(numStates);
        {
            for (Types::qubit_t i = 0; i < (Types::qubit_t)numStates; ++i)
            {
                const auto val = Amplitude(i);
                result[i] = std::norm(std::complex<double>(val.real(), val.imag()));
            }
        }
        return result;
    }

    std::unordered_map<Types::qubit_t, Types::qubit_t> SampleCounts(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (mps)
        {
            if (qubits.size() > sizeof(Types::qubit_t) * 8)
                throw std::invalid_argument("Use SampleCountsMany for more than 64 measured qubits");
            std::unordered_map<Types::qubit_t, Types::qubit_t> result;
            for (const auto &entry : SampleCountsMany(qubits, shots))
            {
                Types::qubit_t value = 0;
                for (size_t i = 0; i < entry.first.size(); ++i)
                    if (entry.first[i])
                        value |= Types::qubit_t{1} << i;
                result[value] += entry.second;
            }
            return result;
        }
        if (qubits.empty() || shots == 0)
            return {};
        if (qubits.size() > sizeof(Types::qubit_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the Types::qubit_t type, the outcome will be "
                         "undefined"
                      << std::endl;
        std::unordered_map<Types::qubit_t, Types::qubit_t> result;
        DontNotify();
        Notify();
        NotifyObservers(qubits);
        return result;
    }

    std::unordered_map<std::vector<bool>, Types::qubit_t> SampleCountsMany(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (mps)
        {
            std::vector<unsigned int> selected;
            for (auto q : qubits)
            {
                if (q >= nrQubits || q > static_cast<size_t>(std::numeric_limits<int>::max()))
                    throw std::out_of_range("GPU tensor sampled qubit is out of range");
                selected.push_back(static_cast<unsigned int>(q));
            }
            if (qubits.empty() || shots == 0)
                return {};
            const bool ordered = mps->Extensions().Has(&GpuApi::MPSSampleOrdered);
            if (!ordered)
            {
                std::sort(selected.begin(), selected.end());
                selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
            }
            auto counts = mps->SampleHistogram(shots, std::move(selected));
            // Current plugins sample without moving sites. Check the map for
            // plugins that implement selected sampling by reordering the chain.
            ValidateDummyHistoryMap();
            std::unordered_map<std::vector<bool>, Types::qubit_t> result;
            if (ordered)
            {
                result.reserve(counts.size());
                while (!counts.empty())
                {
                    auto node = counts.extract(counts.begin());
                    result.emplace(std::move(node.key()), node.mapped());
                }
                NotifyObservers(qubits);
                return result;
            }
            const auto positions = SampleBitPositions(qubits);
            for (const auto &entry : counts)
            {
                std::vector<bool> bits(qubits.size());
                for (size_t i = 0; i < bits.size(); ++i)
                    bits[i] = entry.first[positions[i]];
                result[std::move(bits)] += entry.second;
            }
            NotifyObservers(qubits);
            return result;
        }
        if (qubits.empty() || shots == 0)
            return {};
        std::unordered_map<std::vector<bool>, Types::qubit_t> result;
        DontNotify();
        Notify();
        NotifyObservers(qubits);
        return result;
    }

    double ExpectationValue(const std::string &pauliString) override
    {
        ValidatePauliString(pauliString);
        double result = 0.0;
        result = mps->ExpectationValue(pauliString);
        return result;
    }

    std::vector<double> ExpectationValues(const std::vector<std::string> &paulis) override
    {
        ValidatePauliStrings(paulis);
        if (!mps)
            return IState::ExpectationValues(paulis);
        std::vector<double> result(paulis.size(), 0.);
        std::vector<std::string> selected;
        std::vector<size_t> indices;
        for (size_t i = 0; i < paulis.size(); ++i)
        {
            if (paulis[i].empty())
            {
                result[i] = 1.;
                continue;
            }
            if (paulis[i].size() > nrQubits)
                continue;
            auto pauli = paulis[i];
            for (char &p : pauli)
                p = static_cast<char>(std::toupper(static_cast<unsigned char>(p)));
            if (pauli.find_first_not_of("IXYZ") != std::string::npos)
                continue;
            indices.push_back(i);
            selected.push_back(std::move(pauli));
        }
        if (selected.empty())
            return result;
        const auto values = mps->ExpectationValues(selected);
        for (size_t i = 0; i < indices.size(); ++i)
            result[indices[i]] = values[i];
        return result;
    }

    int GetGpuDevice() const override
    {
        if (mps)
            return mps->GetGpuDevice();
        return -1;
    }

    SimulationType GetSimulationType() const override
    {
        return SimulationType::kMatrixProductState;
    }

    void SaveState() override
    {
        if (!mps->SaveState())
            throw std::runtime_error("GPU MPS state save failed");
        SaveDummyState();
        savedNormDeviation = normDeviation;
        normSaved = true;
    }

    void RestoreState() override
    {
        if (!mps->RestoreState())
            throw std::runtime_error("GPU MPS state restore failed");
        RestoreDummyState();
        if (normSaved) // a restore with nothing saved leaves the state as it is
            normDeviation = savedNormDeviation;
    }

    void ApplyGenericOneQubitGate(Types::qubit_t qubit, const Eigen::Matrix2cd &gate) override
    {
        const Eigen::Matrix2cd inputFirst = gate.transpose();
        ApplyKeepingNorm(
            gate, {static_cast<int>(qubit)},
            [&](GpuLibMPSSim &chain) {
                return chain.ApplyOneQubitMatrix(static_cast<unsigned int>(qubit), reinterpret_cast<const double *>(inputFirst.data()));
            },
            "GpuSimulator::ApplyGenericOneQubitGate: Failed to apply the generic one-qubit gate on the matrix product state simulator.",
            [&](GpuLibMPSSim &trial) { return LeavesWeight(trial, static_cast<unsigned int>(qubit), gate); });
        NotifyObservers({qubit});
    }

    void ApplyGenericTwoQubitGate(Types::qubit_t qubit0, Types::qubit_t qubit1, const Eigen::Matrix4cd &gate) override
    {
        const Eigen::Matrix4cd inputFirst = gate.transpose();
        const auto apply2 = [&](GpuLibMPSSim &chain) {
            return chain.ApplyTwoQubitMatrix(static_cast<unsigned int>(qubit0), static_cast<unsigned int>(qubit1),
                                             reinterpret_cast<const double *>(inputFirst.data()));
        };
        ApplyKeepingNorm(gate, {static_cast<int>(qubit0), static_cast<int>(qubit1)}, apply2,
                         "GpuSimulator::ApplyGenericTwoQubitGate: Failed to apply the generic two-qubit gate on the matrix product state simulator.",
                         [&](GpuLibMPSSim &trial) { return apply2(trial) && Renormalize(trial); });
        RecordGpuTwoQubitMatrix(qubit0, qubit1, gate);
        NotifyObservers({qubit0, qubit1});
    }

    // Only legacy plugins need a clone to check singular filters and a
    // canonicalization sweep afterwards. Accumulate rounding drift separately.
    template <class Matrix, class Apply, class Leaves> void ApplyKeepingNorm(const Matrix &gate, std::initializer_list<int> sites,
                                                                                  const Apply &apply, const char *failure, const Leaves &leaves)
    {
        static constexpr char noState[] = "The matrix of the generic gate leaves no state: a matrix product state cannot hold a state of zero norm";
        const double deviation = NormDeviation(gate);
        const auto api = mps->Extensions();
        if (api.Has(&GpuApi::MPSApplyOperatorAndNormalize) && !(deviation <= kNormDeviationTolerance))
        {
            // Column major, unlike the legacy gate entry points. The plugin
            // checks the selected branch and commits it atomically.
            if (!api.Call(&GpuApi::MPSApplyOperatorAndNormalize, static_cast<int>(sites.size()), sites.begin(),
                          reinterpret_cast<const double *>(gate.data())))
                throw std::runtime_error(noState);
            InvalidateDummyHistory();
            normDeviation = 0.;
            return;
        }
        // Rebuilding the form needs a library that exports it; an older one does not. That is found out here, before
        // the chain changes: such a library refuses a matrix that is not unitary, and applies the others as it
        // always did, their rounding left where it falls.
        const bool canRebuild = nrQubits == 1 || api.Has(&GpuApi::MPSRepairGauge) || mps->CanReCanonicalize();
        if (!canRebuild)
        {
            if (deviation > kNormDeviationTolerance)
                throw std::runtime_error("This GPU library cannot renormalize a matrix product state after a matrix that is not unitary: a library "
                                         "that exports MPSReCanonicalize is needed");
            if (!apply(*mps))
                throw std::runtime_error(failure);
            return;
        }
        if (deviation > kNormDeviationTolerance && CouldLeaveNothing(gate))
        {
            const auto trial = mps->Clone();
            // The copy takes the callbacks of the chain with it; they would report its bonds and its routing as
            // this simulator's.
            trial->ClearCallbacks();
            if (!leaves(*trial))
                throw std::runtime_error(noState);
        }
        if (!apply(*mps))
            throw std::runtime_error(failure);
        normDeviation += deviation;
        if (normDeviation <= kNormDeviationTolerance)
            return;
        normDeviation = 0.;
        InvalidateDummyHistory();
        if (!Renormalize(*mps))
            throw std::runtime_error(noState);
    }

    // Whether a one-qubit matrix M leaves a weight on a chain, read on a copy of it. The weight <psi|M^dagger M|psi>
    // is taken as a sum of positive terms, which keeps a small one as exact as a large one: M = U S V^dagger and
    // w = s_0^2 p_0 + s_1^2 p_1, with p the probabilities of the qubit once it is turned by V^dagger, each read as
    // the probability of zero (of one, after an X). One within the rounding of amplitudes that cancel,
    // (64 epsilon)^2 of what the matrix could leave, with epsilon the rounding of the precision the chain is kept
    // in, counts as none, as on QCSim and Aer: the library itself only tells an exact zero, and normalized what
    // rounding had left of a state (|+> projected onto |-> came back as a state).
    bool LeavesWeight(GpuLibMPSSim &trial, unsigned int qubit, const Eigen::Matrix2cd &gate) const
    {
        // The singular values of M itself: see CouldLeaveNothing.
        const Eigen::JacobiSVD<Eigen::Matrix2cd> decomposition(gate, Eigen::ComputeFullV);
        const double largest = decomposition.singularValues()(0) * decomposition.singularValues()(0);
        const double smallest = decomposition.singularValues()(1) * decomposition.singularValues()(1);
        if (!(largest > 0.) || !std::isfinite(largest))
            return false;
        const Eigen::Matrix2cd turn = decomposition.matrixV().adjoint().transpose(); // the library takes it input first
        Eigen::Matrix2cd flip;
        flip << 0., 1., 1., 0.;
        if (!trial.ApplyOneQubitMatrix(qubit, reinterpret_cast<const double *>(turn.data())))
            return false;
        const double zero = trial.Probability0(qubit); // along the direction the matrix keeps most of
        if (!trial.ApplyOneQubitMatrix(qubit, reinterpret_cast<const double *>(flip.data())))
            return false;
        const double one = trial.Probability0(qubit);
        const double weight = largest * zero + smallest * one;
        const double rounding =
            64. * (trial.IsDoublePrecision() ? std::numeric_limits<double>::epsilon() : static_cast<double>(std::numeric_limits<float>::epsilon()));
        return std::isfinite(weight) && weight > rounding * rounding * largest;
    }

    // Whether a matrix has a direction it all but removes: its smallest singular value is below a millionth of its
    // largest, so that what it leaves of a state can be nothing, or too little to normalize.
    template <class Matrix> static bool CouldLeaveNothing(const Matrix &gate)
    {
        // The singular values of the matrix itself, not the eigenvalues of M^dagger M, which are their squares: one
        // below 1e-8 of the largest is lost there in the rounding of the product, and what came out for it was
        // noise of either sign (a projection onto a state orthogonal to the chain's was weighed by it and applied).
        const Eigen::JacobiSVD<Matrix> decomposition(gate);
        const auto &values = decomposition.singularValues(); // in decreasing order
        return !(values(values.size() - 1) > 1e-6 * values(0));
    }

    // Rebuilds the canonical form of a chain, which normalizes it; false when nothing is left to normalize. One
    // site has no bond to rebuild: it is scaled by its own weight, that of its two basis states.
    bool Renormalize(GpuLibMPSSim &chain) const
    {
        if (chain.Extensions().Has(&GpuApi::MPSRepairGauge))
            return chain.Extensions().Call(&GpuApi::MPSRepairGauge);
        if (nrQubits > 1)
            return chain.ReCanonicalize();
        const std::vector<double> both = chain.AllProbabilities();
        const double weight = both.at(0) + both.at(1);
        if (!(weight > 0.) || !std::isfinite(weight))
            return false;
        const Eigen::Matrix2cd scale = Eigen::Matrix2cd::Identity() / std::sqrt(weight);
        return chain.ApplyOneQubitMatrix(0, reinterpret_cast<const double *>(scale.data()));
    }

    void ApplyP(Types::qubit_t qubit, double lambda) override
    {
        RequireGateSuccess(mps->ApplyP(qubit, lambda), "P");
        NotifyObservers({qubit});
    }

    void ApplyX(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyX(qubit), "X");
        NotifyObservers({qubit});
    }

    void ApplyY(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyY(qubit), "Y");
        NotifyObservers({qubit});
    }

    void ApplyZ(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyZ(qubit), "Z");
        NotifyObservers({qubit});
    }

    void ApplyH(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyH(qubit), "H");
        NotifyObservers({qubit});
    }

    void ApplyS(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyS(qubit), "S");
        NotifyObservers({qubit});
    }

    void ApplySDG(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplySDG(qubit), "SDG");
        NotifyObservers({qubit});
    }

    void ApplyT(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyT(qubit), "T");
        NotifyObservers({qubit});
    }

    void ApplyTDG(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyTDG(qubit), "TDG");
        NotifyObservers({qubit});
    }

    void ApplySx(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplySX(qubit), "SX");
        NotifyObservers({qubit});
    }

    void ApplySxDAG(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplySXDG(qubit), "SXDG");
        NotifyObservers({qubit});
    }

    void ApplyK(Types::qubit_t qubit) override
    {
        RequireGateSuccess(mps->ApplyK(qubit), "K");
        NotifyObservers({qubit});
    }

    void ApplyRx(Types::qubit_t qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyRx(qubit, theta), "Rx");
        NotifyObservers({qubit});
    }

    void ApplyRy(Types::qubit_t qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyRy(qubit, theta), "Ry");
        NotifyObservers({qubit});
    }

    void ApplyRz(Types::qubit_t qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyRz(qubit, theta), "Rz");
        NotifyObservers({qubit});
    }

    void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) override
    {
        RequireGateSuccess(mps->ApplyU(qubit, theta, phi, lambda, gamma), "U");
        NotifyObservers({qubit});
    }

    void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCX(ctrl_qubit, tgt_qubit), "CX");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCY(ctrl_qubit, tgt_qubit), "CY");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCZ(ctrl_qubit, tgt_qubit), "CZ");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) override
    {
        RequireGateSuccess(mps->ApplyCP(ctrl_qubit, tgt_qubit, lambda), "CP");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(lambda / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyCRx(ctrl_qubit, tgt_qubit, theta), "CRx");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyCRy(ctrl_qubit, tgt_qubit, theta), "CRy");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        RequireGateSuccess(mps->ApplyCRz(ctrl_qubit, tgt_qubit, theta), "CRz");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCH(ctrl_qubit, tgt_qubit), "CH");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, 2.);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCSX(ctrl_qubit, tgt_qubit), "CSX");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(std::sqrt(2.)));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        RequireGateSuccess(mps->ApplyCSXDG(ctrl_qubit, tgt_qubit), "CSXDG");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(std::sqrt(2.)));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        if (!mps || !mps->ApplySwap(qubit0, qubit1))
            throw std::runtime_error("GpuSimulator::ApplySwap: Failed to apply SWAP on the matrix product state simulator.");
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
            RequireGateSuccess(mps->ApplyCSX(static_cast<unsigned int>(q2), static_cast<unsigned int>(q3)), "CSX");
            RecordExecutedTwoQubitGate(qubit1, qubit2, false, 2.);
            NotifyObservers({qubit1, qubit2});
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            RequireGateSuccess(mps->ApplyCSXDG(static_cast<unsigned int>(q2), static_cast<unsigned int>(q3)), "CSXDG");
            RecordExecutedTwoQubitGate(qubit1, qubit2, false, 2.);
            NotifyObservers({qubit1, qubit2});
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            RequireGateSuccess(mps->ApplyCSX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q3)), "CSX");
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
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q3), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(qubit1, qubit0, false, 2.);
            NotifyObservers({qubit1, qubit0});
            RequireGateSuccess(mps->ApplyCSX(static_cast<unsigned int>(q2), static_cast<unsigned int>(q3)), "CSX");
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit0, false, 2.);
            NotifyObservers({ctrl_qubit, qubit0});
            RequireGateSuccess(mps->ApplyP(static_cast<unsigned int>(q3), M_PI), "P");
            NotifyObservers({qubit1});
            RequireGateSuccess(mps->ApplyP(static_cast<unsigned int>(q2), -M_PI_2), "P");
            NotifyObservers({qubit0});
            RequireGateSuccess(mps->ApplyCSX(static_cast<unsigned int>(q2), static_cast<unsigned int>(q3)), "CSX");
            RecordExecutedTwoQubitGate(qubit0, qubit1, false, 2.);
            NotifyObservers({qubit0, qubit1});
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit0, false, 2.);
            NotifyObservers({ctrl_qubit, qubit0});
            RequireGateSuccess(mps->ApplyP(static_cast<unsigned int>(q3), M_PI), "P");
            NotifyObservers({qubit1});
            RequireGateSuccess(mps->ApplyCSX(static_cast<unsigned int>(q1), static_cast<unsigned int>(q3)), "CSX");
            RecordExecutedTwoQubitGate(ctrl_qubit, qubit1, false, 2.);
            NotifyObservers({ctrl_qubit, qubit1});
            RequireGateSuccess(mps->ApplyCX(static_cast<unsigned int>(q3), static_cast<unsigned int>(q2)), "CX");
            RecordExecutedTwoQubitGate(qubit1, qubit0, false, 2.);
            NotifyObservers({qubit1, qubit0});
        }
        NotifyObservers({qubit1, qubit0, ctrl_qubit});
    }

    void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) override
    {
        RequireGateSuccess(mps->ApplyCU(ctrl_qubit, tgt_qubit, theta, phi, lambda, gamma), "CU");
        RecordExecutedTwoQubitGate(ctrl_qubit, tgt_qubit, false, ControlledSchmidtRank(2. * std::abs(std::cos(theta / 2.) * std::cos((phi + lambda) / 2.))));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    std::unique_ptr<ISimulator> Clone() override
    {
        auto cloned = std::make_unique<GpuMPSSimulator>();
        cloned->swapGatesRelabelQubits = swapGatesRelabelQubits;
        cloned->normDeviation = normDeviation;
        cloned->savedNormDeviation = savedNormDeviation;
        cloned->normSaved = normSaved;
        cloned->nrQubits = nrQubits;
        cloned->lookaheadDepth = lookaheadDepth;
        cloned->lookaheadDepthWithHeuristic = lookaheadDepthWithHeuristic;
        cloned->useOptimalMeetingPosition = useOptimalMeetingPosition;
        cloned->upcomingGates = upcomingGates;
        cloned->upcomingGateIndex = upcomingGateIndex;
        cloned->growthFactorGate = growthFactorGate;
        cloned->growthFactorSwap = growthFactorSwap;
        cloned->configuration = configuration;
        cloned->nativePairHints = nativePairHints;
        cloned->trackPeakBond = trackPeakBond;
        if (mps)
        {
            cloned->mps = mps->Clone();
            cloned->gateCounterObserver = std::make_shared<GateCounterObserver>(cloned->upcomingGateIndex);
            cloned->RegisterObserver(cloned->gateCounterObserver);
            cloned->curMaxBondDim = curMaxBondDim;
            cloned->mps->SetCallbackContext(static_cast<GpuTensorChainSimulator *>(cloned.get()));
            cloned->statistics = statistics;
            if (statistics.observingCuts)
                RequireGateSuccess(cloned->mps->Extensions().Call(&GpuApi::MPSSetCutObserver, &cloned->statistics, &CutCallback), "clone cut observer");
        }
        cloned->RefreshRoutingSettings();
        CopyRoutingHistoryTo(*cloned);
        cloned->RefreshRoutingCallback();
        if (configuration.IsSet("seed"))
            cloned->SetSeed(DeriveSeed(std::stoull(configuration.GetConfiguration("seed")), nextSeedStream++));
        return cloned;
    }

  protected:
    std::vector<double> CurrentBondDimensions() const override
    {
        if (!mps)
            return {};
        const auto dims = mps->GetBondDimensions(nrQubits);
        return {dims.begin(), dims.end()};
    }

    std::vector<long long> CurrentRoutingMap() const override
    {
        if (mps)
            return mps->GetQubitsMap();
        return {};
    }

    void RefreshRoutingCallback() override
    {
        const bool active = IsRoutingLookaheadEnabled() && !upcomingGates.empty();
        if (mps)
            mps->SetMeetingPositionCallback(active ? GetMeetingPositionCallback() : nullptr);
    }

    std::unique_ptr<GpuLibMPSSim> mps;
    double normDeviation = 0.;      // how far the generic gates may have moved its norm since the chain was last rebuilt
    double savedNormDeviation = 0.; // its value at SaveState
    bool normSaved = false;         // whether the chain holds a save
};
} // namespace Simulators::Private
#endif
