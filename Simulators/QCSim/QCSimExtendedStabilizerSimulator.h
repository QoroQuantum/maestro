#pragma once
#if defined(INCLUDED_BY_FACTORY)
#include "ImmediateQCSimSimulator.h"
#include "QCSimExtendedStabilizer.h"
#define _USE_MATH_DEFINES
#include <math.h>

#include <cmath>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace Simulators::Private
{
// extended_stabilizer backend. Owns exactly one native QCSim implementation.
class QCSimExtendedStabilizerSimulator : public ImmediateQCSimSimulator
{
  public:
    QCSimExtendedStabilizerSimulator()
    {
        configuration.SetConfiguration("method", "extended_stabilizer");
    }

    const char *MethodName() const override
    {
        return "extended_stabilizer";
    }

    void Initialize() override
    {
        if (nrQubits != 0)
        {
            InvalidateReadout();
            checkpointComponents = 0;
            InitializeSamplingSeed();
            {
                extendedStabilizer = std::make_unique<Simulators::QCSimExtendedStabilizer>(nrQubits);
            }
            SeedBackend(extendedStabilizer.get(), samplingSeed);
            SetMultithreading(enableMultithreading);
            for (const auto &[key, value] : configuration.GetConfigMap())
                if (key != "method")
                    Configure(key.c_str(), value.c_str());
        }
    }

    void Reset() override
    {
        if (extendedStabilizer)
            MutableState().Reset(nrQubits);
        checkpointComponents = 0;
        upcomingGateIndex = 0;
    }

    void Configure(const char *key, const char *value) override
    {
        if (std::string("method") == key)
        {
            ValidateMethod(value);
            configuration.SetConfiguration(key, value);
            return;
        }
        // A pruning setting is checked before it is stored, so a rejected
        // value never reaches the configuration that Initialize and Clone replay.
        const bool pruning = ExtendedStabilizerConfig::IsPruningKey(key);
        if (pruning)
            ExtendedStabilizerConfig::Validate(key, value ? value : "");
        if (!configuration.WasApplied(key, value))
            configuration.SetConfiguration(key, value);
        if (std::string("seed") == key)
        {
            SeedForExecution(std::stoull(value));
            return;
        }
        if (std::string(key) == "pauli_propagator_workers")
        {
            const auto workers = configuration.GetConfigurationAsUnsigned(key);
            if (workers > 1024)
                throw std::invalid_argument("pauli_propagator_workers exceeds 1024");
        }
        // Initialize replays every setting once the state exists, so a policy
        // set before allocation applies from the first gate.
        if (pruning)
        {
            pruningPolicy = ApproximationPolicy();
            ApplyPruningPolicy();
        }
    }

    // The pruning the configuration asks for (extended_stabilizer_amplitude_tolerance,
    // extended_stabilizer_max_components): exact unless a positive tolerance or
    // a component cap is set. A tolerance of zero drops nothing, so without a
    // cap it is the exact simulation; QCSim refuses an approximate policy that
    // has neither.
    QC::ExtendedStabilizerApproximationPolicy ApproximationPolicy() const
    {
        using namespace ExtendedStabilizerConfig;
        const double tolerance = configuration.IsSet(kAmplitudeTolerance) ? ParseAmplitudeTolerance(configuration.GetConfiguration(kAmplitudeTolerance)) : 0.0;
        const size_t cap = configuration.IsSet(kMaxComponents) ? static_cast<size_t>(ParseMaxComponents(configuration.GetConfiguration(kMaxComponents))) : 0;
        if (tolerance == 0.0 && cap == 0)
            return QC::ExtendedStabilizerApproximationPolicy::Exact();
        return QC::ExtendedStabilizerApproximationPolicy::Approximate(tolerance == 0.0 ? 0.0 : tolerance, cap);
    }

    void SeedForExecution(uint64_t seed) override
    {
        SeedAuxiliaryRng(seed);
        SeedSampling(seed);
        if (extendedStabilizer)
            SeedBackend(extendedStabilizer.get(), seed);
    }

    size_t AllocateQubits(size_t num_qubits) override
    {
        if (extendedStabilizer)
            return 0;
        const size_t oldNrQubits = nrQubits;
        nrQubits += num_qubits;
        return oldNrQubits;
    }

    void Clear() override
    {
        InvalidateReadout();
        checkpointComponents = 0;
        extendedStabilizer = nullptr;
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
            for (size_t qubit : qubits)
            {
                if (MutableState().Measure(qubit))
                    res |= mask;
                mask <<= 1;
            }
        }
        Notify();
        NotifyObservers(qubits);
        return res;
    }

    std::vector<bool> MeasureMany(const Types::qubits_vector &qubits) override
    {
        std::vector<bool> res(qubits.size(), false);
        DontNotify();
        {
            for (size_t q = 0; q < qubits.size(); ++q)
                if (MutableState().Measure(qubits[q]))
                    res[q] = true;
        }
        Notify();
        NotifyObservers(qubits);
        return res;
    }

    void ApplyReset(const Types::qubits_vector &qubits) override
    {
        DontNotify();
        {
            for (size_t qubit : qubits)
                if (MutableState().Measure(qubit))
                    MutableState().ApplyX(qubit);
        }
        Notify();
        NotifyObservers(qubits);
    }

    double Probability(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        return ExtendedStabilizerBasisProbability(outcome);
    }

    std::complex<double> Amplitude(Types::qubit_t outcome) override
    {
        throw std::runtime_error("QCSimState::Amplitude: Amplitudes are not exposed by the extended "
                                 "stabilizer simulator.");
    }

    // The state cannot be left unnormalized here (it takes no generic gate), so its total probability is 1 at any width.
    double TotalProbability() override
    {
        RequireQubits(GetNumberOfQubits());
        return 1.;
    }

    std::vector<double> AllProbabilities() override
    {
        RequireQubits(GetNumberOfQubits()); // a register without qubits has no state to list
        const size_t nrBasisStates = CheckedBasisStateCountForQueries();
        std::vector<double> result(nrBasisStates);
        for (size_t i = 0; i < nrBasisStates; ++i)
            result[i] = ExtendedStabilizerBasisProbability(i);
        return result;
    }

    std::unordered_map<Types::qubit_t, Types::qubit_t> SampleCounts(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (qubits.empty() || shots == 0)
            return {};
        if (qubits.size() > sizeof(size_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the size_t type, the outcome will be undefined"
                      << std::endl;
        std::unordered_map<Types::qubit_t, Types::qubit_t> result;
        if (TryMarginalCounts<false>(qubits, shots, result))
        {
            NotifyObservers(qubits);
            return result;
        }
        DontNotify();
        {
            const std::vector<size_t> selected(qubits.begin(), qubits.end());
            auto sampler = extendedStabilizer->CloneWithSeed(rng());
            for (const auto &item : sampler->SampleCounts(selected, shots))
                result[item.first] += item.second;
        }
        Notify();
        NotifyObservers(qubits);
        return result;
    }

    std::unordered_map<std::vector<bool>, Types::qubit_t> SampleCountsMany(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (qubits.empty() || shots == 0)
            return {};
        std::unordered_map<std::vector<bool>, Types::qubit_t> result;
        if (TryMarginalCounts<true>(qubits, shots, result))
        {
            NotifyObservers(qubits);
            return result;
        }
        DontNotify();
        {
            const std::vector<size_t> selected(qubits.begin(), qubits.end());
            auto sampler = extendedStabilizer->CloneWithSeed(rng());
            for (const auto &item : sampler->SampleCountsMany(selected, shots))
                result[item.first] += item.second;
        }
        Notify();
        NotifyObservers(qubits);
        return result;
    }

    double ExpectationValue(const std::string &pauliStringOrig) override
    {
        if (pauliStringOrig.empty())
            return 1.0;
        std::string pauliString = pauliStringOrig;
        if (!RestrictPauliToRegister(pauliString, GetNumberOfQubits()))
            return 0.0;
        return extendedStabilizer->ExpectationValue(pauliString);
    }

    SimulationType GetSimulationType() const override
    {
        return SimulationType::kExtendedStabilizer;
    }

    void SaveState() override
    {
        extendedStabilizer->SaveState();
        checkpointComponents = extendedStabilizer->GetFrames().front().GetFrameSize();
    }

    // QCSim saves its policy with the state and restores it. The configuration
    // decides the policy here, so one set since SaveState is put back.
    void RestoreState() override
    {
        MutableState().RestoreState();
        ApplyPruningPolicy();
    }

    void SetMultithreading(bool multithreading = true) override
    {
        enableMultithreading = multithreading;
        if (extendedStabilizer)
            MutableState().SetMultithreading(multithreading);
    }

    Types::qubit_t MeasureNoCollapse() override
    {
        if (GetNumberOfQubits() > sizeof(Types::qubit_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the Types::qubit_t type, the outcome will be "
                         "undefined"
                      << std::endl;
        if (nrQubits > std::min(std::numeric_limits<size_t>::digits, std::numeric_limits<Types::qubit_t>::digits))
        {
            const auto bits = MeasureNoCollapseMany();
            return Utils::Sampling::Outcome<false>(bits.size(), [&](size_t q) { return bits[q]; });
        }
        return SampleFullRegister<false>();
    }

    std::vector<bool> MeasureNoCollapseMany() override
    {
        return SampleFullRegister<true>();
    }

    void ApplyP(Types::qubit_t qubit, double lambda) override
    {
        MutableState().ApplyP(qubit, lambda);
        NotifyObservers({qubit});
    }

    void ApplyX(Types::qubit_t qubit) override
    {
        MutableState().ApplyX(qubit);
        NotifyObservers({qubit});
    }

    void ApplyY(Types::qubit_t qubit) override
    {
        MutableState().ApplyY(qubit);
        NotifyObservers({qubit});
    }

    void ApplyZ(Types::qubit_t qubit) override
    {
        MutableState().ApplyZ(qubit);
        NotifyObservers({qubit});
    }

    void ApplyH(Types::qubit_t qubit) override
    {
        MutableState().ApplyH(qubit);
        NotifyObservers({qubit});
    }

    void ApplyS(Types::qubit_t qubit) override
    {
        MutableState().ApplyS(qubit);
        NotifyObservers({qubit});
    }

    void ApplySDG(Types::qubit_t qubit) override
    {
        MutableState().ApplySDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplyT(Types::qubit_t qubit) override
    {
        MutableState().ApplyT(qubit);
        NotifyObservers({qubit});
    }

    void ApplyTDG(Types::qubit_t qubit) override
    {
        MutableState().ApplyTDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplySx(Types::qubit_t qubit) override
    {
        MutableState().ApplySX(qubit);
        NotifyObservers({qubit});
    }

    void ApplySxDAG(Types::qubit_t qubit) override
    {
        MutableState().ApplySXDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplyK(Types::qubit_t qubit) override
    {
        MutableState().ApplyK(qubit);
        NotifyObservers({qubit});
    }

    void ApplyRx(Types::qubit_t qubit, double theta) override
    {
        MutableState().ApplyRX(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyRy(Types::qubit_t qubit, double theta) override
    {
        MutableState().ApplyRY(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyRz(Types::qubit_t qubit, double theta) override
    {
        MutableState().ApplyRZ(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) override
    {
        MutableState().ApplyU(qubit, theta, phi, lambda, gamma);
        NotifyObservers({qubit});
    }

    void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCX(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCY(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCZ(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) override
    {
        MutableState().ApplyCP(ctrl_qubit, tgt_qubit, lambda);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        MutableState().ApplyCRX(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        MutableState().ApplyCRY(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        MutableState().ApplyCRZ(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCH(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCSX(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        MutableState().ApplyCSXDAG(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        MutableState().ApplySWAP(qubit0, qubit1);
        NotifyObservers({qubit1, qubit0});
    }

    void ApplyCCX(Types::qubit_t qubit0, Types::qubit_t qubit1, Types::qubit_t qubit2) override
    {
        MutableState().ApplyCCX(qubit0, qubit1, qubit2);
        NotifyObservers({qubit2, qubit1, qubit0});
    }

    void ApplyCSwap(Types::qubit_t ctrl_qubit, Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        MutableState().ApplyCSwap(ctrl_qubit, qubit0, qubit1);
        NotifyObservers({qubit1, qubit0, ctrl_qubit});
    }

    void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) override
    {
        MutableState().ApplyCU(ctrl_qubit, tgt_qubit, theta, phi, lambda, gamma);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    std::unique_ptr<ISimulator> Clone() override
    {
        return CloneForExecution(NextCloneSeed());
    }

    std::unique_ptr<ISimulator> CloneForExecution(uint64_t seed) override
    {
        auto cloned = std::make_unique<QCSimExtendedStabilizerSimulator>();
        cloned->nrQubits = nrQubits;
        cloned->enableMultithreading = enableMultithreading;
        cloned->upcomingGates = upcomingGates;
        cloned->upcomingGateIndex = upcomingGateIndex;
        // The settings first, the state after them: the copied state carries
        // its pruning policy, so replaying the settings onto it would only
        // prune it again, once per setting. The seeding below reaches it.
        for (const auto &[key, value] : configuration.GetConfigMap())
            cloned->Configure(key.c_str(), value.c_str());
        if (extendedStabilizer)
        {
            cloned->extendedStabilizer = extendedStabilizer->Clone();
            cloned->checkpointComponents = checkpointComponents;
            cloned->ApplyPruningPolicy();
        }
        if (configuration.IsSet("seed"))
            cloned->SetSeed(seed);
        else
            cloned->SeedForExecution(seed);
        return cloned;
    }

  protected:
    void InvalidateReadout()
    {
        readoutWorkspace.reset();
        affineReadout.reset();
    }

    Simulators::QCSimExtendedStabilizer &MutableState()
    {
        InvalidateReadout();
        return *extendedStabilizer;
    }

    bool UsePreparedFullReadout() const
    {
        // A single draw on a small register costs less than preparing the measurement images.
        if (nrQubits < 40)
            return false;
        // A diagonal image needs no tableau update. If every nonzero X mask is the same (e.g. GHZ),
        // just one sequential measurement makes all the remaining images diagonal. Probe adjacent
        // pairs in four parts of the register to limit the cost on large states.
        const auto &basis = extendedStabilizer->GetFrames().front().cliffordBasis;
        size_t first = nrQubits;
        for (size_t group = 0; group < 4; ++group)
            for (size_t offset = 0; offset < 2; ++offset)
            {
                const size_t q = (nrQubits / 4) * group + offset;
                const auto image = basis.ImageZ(q);
                const auto *begin = image.X.words, *end = begin + image.Words();
                if (std::none_of(begin, end, [](auto word) { return word != 0; }))
                    continue;
                if (first != nrQubits && !std::equal(begin, end, basis.ImageZ(first).X.words))
                    return true;
                first = q;
            }
        return false;
    }

    // A single component is uniform on its affine support. The selected-output construction
    // consumes a fair draw for each independent bit in sequential measurement order.
    template <bool Many> typename Utils::Sampling::Counts<Many>::key_type SampleSingleWordAffine(uint64_t seed)
    {
        if (!affineReadout)
        {
            std::vector<size_t> qubits(nrQubits);
            std::iota(qubits.begin(), qubits.end(), size_t{0});
            const auto &frame = extendedStabilizer->GetFrames().front();
            auto distribution = std::make_unique<QC::Clifford::detail::BasisDistribution>();
            distribution->BuildFromInverse(frame.cliffordBasis.ZImages(), qubits, frame.signs.LabelWords(0));
            affineReadout = std::move(distribution);
        }
        std::mt19937_64 engine(seed);
        std::uniform_real_distribution<double> uniform;
        auto coin = [&](auto &generator) { return uniform(generator) < 0.5; };
        std::vector<QC::ExtendedFrame::Word> bits(1);
        affineReadout->SampleInto(bits, engine, coin);
        return Utils::Sampling::Outcome<Many>(nrQubits, [&](size_t q) { return (bits.front() >> q) & 1; });
    }

    template <bool Many> typename Utils::Sampling::Counts<Many>::key_type SampleFullRegister()
    {
        if (nrQubits == 0)
            return {};
        if (!extendedStabilizer || extendedStabilizer->GetNrQubits() != nrQubits)
            throw std::runtime_error("The extended-stabilizer register is not initialized at its allocated width");
        // Each read draws one seed from the sampling stream and preserves the live state and its checkpoint.
        const auto seed = rng();
        if (nrQubits <= std::numeric_limits<QC::ExtendedFrame::Word>::digits && SingleBasisComponent())
            return SampleSingleWordAffine<Many>(seed);

        const auto measure = [&](auto &sampler) { return Utils::Sampling::Outcome<Many>(nrQubits, [&](size_t q) { return sampler.Measure(q); }); };
        if (readoutWorkspace)
        {
            readoutWorkspace->RestoreState();
            readoutWorkspace->SetSeed(seed);
            return measure(*readoutWorkspace);
        }

        auto sampler = extendedStabilizer->CloneWithSeed(seed);
        if (!UsePreparedFullReadout())
        {
            // Reuse the native frame buffers on repeated small reads. Both the live and saved frames
            // influence the capacity of a clone, even after its private checkpoint is overwritten.
            if (nrQubits <= 256 && checkpointComponents <= 256 && extendedStabilizer->GetFrames().front().GetFrameSize() <= 256)
            {
                sampler->SaveState();
                readoutWorkspace = std::move(sampler);
                return measure(*readoutWorkspace);
            }
            return measure(*sampler);
        }

        std::vector<size_t> qubits(nrQubits);
        std::iota(qubits.begin(), qubits.end(), size_t{0});
        if constexpr (Many)
            return sampler->SampleCountsMany(qubits, 1).begin()->first;
        else
            return sampler->SampleCounts(qubits, 1).begin()->first;
    }

    // Gives the state the policy of the configuration, unless it has it.
    void ApplyPruningPolicy()
    {
        if (!extendedStabilizer)
            return;
        const auto &current = extendedStabilizer->GetApproximationPolicy();
        if (current.mode != pruningPolicy.mode || current.amplitudeTolerance != pruningPolicy.amplitudeTolerance ||
            current.maxComponents != pruningPolicy.maxComponents)
            MutableState().SetApproximationPolicy(pruningPolicy);
    }

    template <bool Many> bool TryMarginalCounts(const Types::qubits_vector &qubits, size_t shots, Utils::Sampling::Counts<Many> &counts)
    {
        using namespace Utils::Sampling;
        if (!PreferExtendedMarginalCounts(shots, 1) || !AllowMultinomialCounts())
            return false;
        ValidateQubits(qubits, nrQubits, Many);
        // A Z parity on a subset is a Fourier coefficient of the joint
        // distribution of those measured bits. Only the measured width enters
        // the transform. Keep both the number of frame queries and scratch bounded.
        // The output mapping is indexed by register qubit, so repeating a
        // qubit in the request allocates nothing per requested bit.
        std::vector<size_t> selected;
        std::vector<uint8_t> position(nrQubits, 0);
        for (const auto q : qubits)
            if (std::find(selected.begin(), selected.end(), q) == selected.end())
            {
                if (selected.size() == maxExtendedMarginalBits)
                    return false;
                position[q] = static_cast<uint8_t>(selected.size());
                selected.push_back(q);
            }
        // Each native frame shot may restore and collapse a private frame.
        // The measured crossover is earlier than for an existing alias table.
        if (!PreferExtendedMarginalCounts(shots, selected.size()))
            return false;
        // Pruning after a non-diagonal measurement can change the conditional
        // state for the next measured bit. Preserve that sequential behavior.
        // A single stabilizer component is measured without pruning.
        if (selected.size() > 1 && extendedStabilizer->GetApproximationPolicy().mode != QC::ExtendedStabilizerApproximationMode::Exact &&
            !SingleBasisComponent())
            return false;

        const auto weights = FrameMarginalWeights(selected);
        // FrameMarginalWeights already zeroes rounding residue. A materially
        // negative or nonfinite mass falls back before consuming RNG.
        if (std::any_of(weights.begin(), weights.end(), [](double p) { return !(p >= 0. && std::isfinite(p)); }))
            return false;
        auto options = SamplingOptions();
        options.family = Family::Multinomial;
        auto probability = [&weights](size_t row) { return weights[row]; };
        Prepared plan(weights.size(), shots, probability, options);
        counts = Count<Many>(
            plan, shots, qubits.size(), [&](size_t row, size_t bit) { return (row >> position[qubits[bit]]) & 1; },
            [&] { return Utils::RandomStream::Uniform(rng); });
        return true;
    }

    // One Clifford-basis component: an ordinary stabilizer state U|b>.
    bool SingleBasisComponent() const
    {
        const auto &frames = extendedStabilizer->GetFrames();
        return frames.size() == 1 && frames.front().GetFrameSize() == 1;
    }

    // Unnormalized joint weights of the selected bits, indexed by bit position.
    std::vector<double> FrameMarginalWeights(const std::vector<size_t> &selected) const
    {
        const size_t outcomes = size_t{1} << selected.size();
        if (SingleBasisComponent())
        {
            // One Clifford-basis component is uniform on an affine space.
            // QCSim enumerates its selected support directly in Gray-code order.
            std::vector<double> weights(outcomes, 0.);
            const auto &frame = extendedStabilizer->GetFrames().front();
            QC::Clifford::detail::BasisDistribution affine;
            affine.BuildFromInverse(frame.cliffordBasis.ZImages(), selected, frame.signs.LabelWords(0));
            affine.FillProbabilities(weights);
            return weights;
        }
        if (auto weights = DiagonalFrameWeights(selected))
            return std::move(*weights);
        auto weights = FrameParityMoments(selected);
        const double norm = weights[0];
        InverseParityTransform(weights);
        ClearRoundingResidue(weights, norm);
        return weights;
    }

    // When no selected qubit's Z image has an X part, every component U|b> has
    // a definite outcome: bit j is the image's sign xor parity(z_j & b). The
    // labels are distinct, as QCSim's own diagonal measurement assumes, so the
    // joint weights are sums of |amplitude|^2 by outcome. Positive sums keep
    // a tiny probability accurate; differences of parity moments over many
    // components would round it away. Costs one pass over the components.
    std::optional<std::vector<double>> DiagonalFrameWeights(const std::vector<size_t> &selected) const
    {
        const auto &frame = extendedStabilizer->GetFrames().front();
        using Image = std::decay_t<decltype(frame.cliffordBasis.ImageZ(0))>;
        std::vector<Image> images;
        images.reserve(selected.size());
        for (const auto q : selected)
        {
            images.push_back(frame.cliffordBasis.ImageZ(q));
            if (images.back().HasX())
                return std::nullopt;
        }
        std::vector<double> weights(size_t{1} << selected.size(), 0.);
        for (size_t component = 0; component < frame.GetFrameSize(); ++component)
        {
            const auto *label = frame.signs.LabelWords(component);
            size_t outcome = 0;
            for (size_t bit = 0; bit < images.size(); ++bit)
            {
                const auto &image = images[bit];
                std::decay_t<decltype(*label)> parity = 0;
                for (size_t word = 0; word < image.Words(); ++word)
                    parity ^= image.Z.words[word] & label[word];
                if (bool(image.PhaseSign) != ((QC::Clifford::detail::Popcount(parity) & 1U) != 0))
                    outcome |= size_t{1} << bit;
            }
            weights[outcome] += std::norm(frame.amplitudes[component]);
        }
        return weights;
    }

    // An outcome of zero probability can come out of the transform as a few
    // ulps below zero. The tolerance is 1e-12 in probability units; larger
    // negative weights are kept so that the caller falls back.
    static void ClearRoundingResidue(std::vector<double> &weights, double norm)
    {
        const double tolerance = 1e-12 * norm * static_cast<double>(weights.size());
        for (double &weight : weights)
            if (weight < 0. && weight >= -tolerance)
                weight = 0.;
    }

    // <psi|Z_S|psi> for every subset S of the selected bits (bit b of the index
    // selects selected[b]). The empty subset holds the squared norm, which the
    // native measurement also divides by, rather than assuming exactly one.
    std::vector<double> FrameParityMoments(const std::vector<size_t> &selected) const
    {
        const size_t outcomes = size_t{1} << selected.size();
        std::vector<double> moments(outcomes, 0.);
        for (const auto &amplitude : extendedStabilizer->GetFrames().front().amplitudes)
            moments[0] += std::norm(amplitude);
        std::string parity(*std::max_element(selected.begin(), selected.end()) + 1, 'I');
        for (size_t mask = 1; mask < outcomes; ++mask)
        {
            for (size_t bit = 0; bit < selected.size(); ++bit)
                parity[selected[bit]] = (mask >> bit) & 1 ? 'Z' : 'I';
            moments[mask] = extendedStabilizer->ExpectationValue(parity);
        }
        return moments;
    }

    // Inverse Walsh-Hadamard transform. The shared normalization factor
    // 1/outcomes cancels in the count sampler.
    static void InverseParityTransform(std::vector<double> &weights)
    {
        const size_t outcomes = weights.size();
        for (size_t stride = 1; stride < outcomes; stride *= 2)
            for (size_t block = 0; block < outcomes; block += 2 * stride)
                for (size_t i = block; i < block + stride; ++i)
                {
                    const double a = weights[i], b = weights[i + stride];
                    weights[i] = a + b;
                    weights[i + stride] = a - b;
                }
    }

    double ExtendedStabilizerBasisProbability(Types::qubit_t outcome) const
    {
        const size_t nrBasisStates = CheckedBasisStateCountForQueries();
        if (outcome >= nrBasisStates)
            return 0.0;
        double probability = 0.0;
        std::string pauliString(nrQubits, 'I');
        for (size_t mask = 0; mask < nrBasisStates; ++mask)
        {
            double sign = 1.0;
            size_t parityBits = mask & static_cast<size_t>(outcome);
            while (parityBits != 0)
            {
                sign = -sign;
                parityBits &= parityBits - 1;
            }
            for (size_t qubit = 0; qubit < nrQubits; ++qubit)
                pauliString[qubit] = ((mask >> qubit) & 1ULL) == 0 ? 'I' : 'Z';
            probability += sign * extendedStabilizer->ExpectationValue(pauliString);
        }
        probability /= static_cast<double>(nrBasisStates);
        return std::max(0.0, std::min(1.0, probability));
    }

    std::unique_ptr<Simulators::QCSimExtendedStabilizer> extendedStabilizer;
    std::unique_ptr<Simulators::QCSimExtendedStabilizer> readoutWorkspace;
    std::unique_ptr<QC::Clifford::detail::BasisDistribution> affineReadout;
    size_t checkpointComponents = 0;
    // The policy of the configuration, kept so that RestoreState compares it
    // without parsing. Configure is the only writer of the two settings.
    // Exact until one of them is set.
    QC::ExtendedStabilizerApproximationPolicy pruningPolicy = QC::ExtendedStabilizerApproximationPolicy::Exact();
};
} // namespace Simulators::Private
#endif
