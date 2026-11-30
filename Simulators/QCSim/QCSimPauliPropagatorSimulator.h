#pragma once
#if defined(INCLUDED_BY_FACTORY)
#include "ImmediateQCSimSimulator.h"
#include "QcsimPauliPropagator.h"
#define _USE_MATH_DEFINES
#include <math.h>

namespace Simulators::Private
{
// pauli_propagator backend. Owns exactly one native QCSim implementation.
class QCSimPauliPropagatorSimulator : public ImmediateQCSimSimulator
{
  public:
    QCSimPauliPropagatorSimulator()
    {
        configuration.SetConfiguration("method", "pauli_propagator");
    }

    const char *MethodName() const override
    {
        return "pauli_propagator";
    }

    void Initialize() override
    {
        if (nrQubits != 0)
        {
            {
                pp = std::make_unique<Simulators::QcsimPauliPropagator>();
                pp->SetNrQubits(static_cast<int>(nrQubits));
            }
            SetMultithreading(enableMultithreading);
            for (const auto &[key, value] : configuration.GetConfigMap())
                if (key != "method")
                    Configure(key.c_str(), value.c_str());
        }
    }

    void Reset() override
    {
        if (pp)
            pp->ClearOperations();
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
        if (!configuration.WasApplied(key, value))
            configuration.SetConfiguration(key, value);
        if (std::string("seed") == key)
        {
            const uint64_t seed = std::stoull(value);
            SeedAuxiliaryRng(seed);
            nextSeedStream = 0;
            rng.seed(seed);
            if (pp)
                SeedBackend(pp.get(), seed);
            return;
        }
        if (std::string(key) == "pauli_propagator_workers")
        {
            const auto workers = configuration.GetConfigurationAsUnsigned(key);
            if (workers > 1024)
                throw std::invalid_argument("pauli_propagator_workers exceeds 1024");
            pauliWorkerCount = static_cast<size_t>(workers);
            if (pp && enableMultithreading)
                pp->EnableParallel(pauliWorkerCount);
        }
        if (pp)
        {
            if (std::string(key) == "pauli_propagator_sampling_cache_nodes")
            {
                pp->SetSamplingCacheMaxNodes(configuration.GetConfigurationAsUnsigned(key));
            }
            else if (std::string(key) == "pauli_propagator_coefficient_threshold")
            {
                pp->SetCoefficientThreshold(configuration.GetConfigurationAsDouble(key));
            }
            else if (std::string(key) == "pauli_propagator_pauli_weight_threshold")
            {
                pp->SetPauliWeightThreshold(configuration.GetConfigurationAsUnsigned(key));
            }
            else if (std::string(key) == "pauli_propagator_steps_between_trims")
            {
                pp->SetStepsBetweenTrims(configuration.GetConfigurationAsInt(key));
            }
            else if (std::string(key) == "pauli_propagator_num_gates_between_deduplications")
            {
                pp->SetStepsBetweenDeduplication(configuration.GetConfigurationAsInt(key));
            }
        }
    }

    size_t AllocateQubits(size_t num_qubits) override
    {
        const size_t oldNrQubits = nrQubits;
        nrQubits += num_qubits;
        if (pp)
            pp->SetNrQubits(static_cast<int>(nrQubits));
        return oldNrQubits;
    }

    void Clear() override
    {
        pp = nullptr;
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
        size_t mask = 1ULL;
        DontNotify();
        {
            std::vector<int> qubitsInt;
            qubitsInt.reserve(qubits.size());
            for (const auto q : qubits)
                qubitsInt.push_back(static_cast<int>(q));
            const auto res = pp->Measure(qubitsInt);
            Types::qubit_t result = 0;
            for (size_t i = 0; i < res.size(); ++i)
            {
                if (res[i])
                    result |= mask;
                mask <<= 1;
            }
            Notify();
            NotifyObservers(qubits);
            return result;
        }
    }

    std::vector<bool> MeasureMany(const Types::qubits_vector &qubits) override
    {
        std::vector<bool> res(qubits.size(), false);
        DontNotify();
        {
            std::vector<int> qubitsInt(qubits.begin(), qubits.end());
            res = pp->Measure(qubitsInt);
        }
        Notify();
        NotifyObservers(qubits);
        return res;
    }

    // An unrecorded reset is a channel. Its adjoint acts on the propagated
    // observable deterministically: no outcome is drawn and no projector is
    // inserted, so the recorded circuit keeps describing the whole ensemble.
    void ApplyReset(const Types::qubits_vector &qubits) override
    {
        // All or nothing: a target outside the register leaves no reset behind.
        for (const auto qubit : qubits)
            if (qubit >= nrQubits)
                throw std::out_of_range("Pauli qubit outside register");
        for (const auto qubit : qubits)
            pp->ApplyReset(static_cast<int>(qubit));
        NotifyObservers(qubits);
    }

    // The propagator applies the adjoint (Heisenberg) channel to the
    // observable, so one recorded circuit gives the exact noisy ensemble
    // average. There is no density matrix to read back: mixed-state queries
    // remain with density_matrix and matrix_product_operator.
    bool SupportsQuantumChannels() const override
    {
        return true;
    }

    void ApplyQuantumChannel(const Types::qubits_vector &targets, const QuantumChannel &channel) override
    {
        if (targets.size() != channel.GetNumberOfQubits())
            throw std::invalid_argument("The number of channel targets does not match its Kraus operators");
        if (targets.empty() || targets.size() > 2)
            throw std::invalid_argument("QCSim supports only one- and two-qubit local channels");
        for (const auto target : targets)
            if (target >= nrQubits)
                throw std::invalid_argument("Quantum-channel qubit is out of range");
        if (targets.size() == 2 && targets[0] == targets[1])
            throw std::invalid_argument("Quantum-channel target qubits must be distinct");
        if (!pp)
            throw std::runtime_error("QCSim Pauli propagator is not initialized");
        // Pauli() channels carry their probabilities, in the index order the
        // propagator takes: digit i selects I, X, Y, Z on targets[i]. Any other
        // channel is compiled from its Kraus operators; one that turns out to
        // be diagonal (phase damping) still never branches.
        const auto &probabilities = channel.GetPauliProbabilities();
        const int first = static_cast<int>(targets[0]);
        if (targets.size() == 1)
        {
            if (probabilities.size() == 4)
                pp->ApplyPauliChannel(first, probabilities[1], probabilities[2], probabilities[3]);
            else
                pp->ApplyKrausChannel(channel.GetKrausOperators(), first);
        }
        else
        {
            const int second = static_cast<int>(targets[1]);
            if (probabilities.size() == 16)
            {
                std::array<double, 16> values;
                std::copy(probabilities.begin(), probabilities.end(), values.begin());
                pp->ApplyTwoQubitPauliChannel(first, second, values);
            }
            else
                pp->ApplyKrausChannel(channel.GetKrausOperators(), first, second);
        }
        NotifyObservers(targets);
    }

    double Probability(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        return pp->Probability(outcome);
    }

    // The state cannot be left unnormalized here (it takes no generic gate), so its total probability is 1 at any width.
    double TotalProbability() override
    {
        RequireQubits(GetNumberOfQubits());
        return 1.;
    }

    std::vector<double> AllProbabilities() override
    {
        RequireQubits(GetNumberOfQubits());                                        // a register without qubits has no state to list
        const size_t nrBasisStates = ListableBasisStateCount(GetNumberOfQubits()); // 1 << 64 listed one value
        std::vector<double> result(nrBasisStates);
        for (size_t i = 0; i < nrBasisStates; ++i)
            result[i] = pp->Probability(i);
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
        DontNotify();
        {
            std::vector<int> qubitsInt(qubits.begin(), qubits.end());
            if (qubits.size() > 64)
                throw std::invalid_argument("Use SampleCountsMany for more than 64 measured qubits");
            const auto counts = pp->SampleCounts(qubitsInt, shots);
            for (const auto &[bits, count] : counts)
            {
                size_t meas = 0;
                for (size_t i = 0; i < bits.size(); ++i)
                    if (bits[i])
                        meas |= Types::BitAt(i);
                result[meas] += count;
            }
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
        DontNotify();
        {
            std::vector<int> qubitsInt(qubits.begin(), qubits.end());
            const auto counts = pp->SampleCounts(qubitsInt, shots);
            for (const auto &[bits, count] : counts)
                result[bits] += count;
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
        return pp->ExpectationValue(pauliString);
    }

    std::vector<double> ExpectationValues(const std::vector<std::string> &paulis) override
    {
        std::vector<std::string> selected;
        std::vector<size_t> indices;
        std::vector<double> values(paulis.size(), 1.);
        selected.reserve(paulis.size());
        indices.reserve(paulis.size());
        for (size_t i = 0; i < paulis.size(); ++i)
        {
            if (paulis[i].empty())
                continue;
            auto word = paulis[i];
            if (!RestrictPauliToRegister(word, GetNumberOfQubits()))
            {
                values[i] = 0.;
                continue;
            }
            if (!word.empty())
            {
                selected.push_back(std::move(word));
                indices.push_back(i);
            }
        }
        if (!selected.empty())
        {
            auto batch = pp->ExpectationValues(selected);
            if (selected.size() == paulis.size())
                return batch;
            for (size_t i = 0; i < indices.size(); ++i)
                values[indices[i]] = batch[i];
        }
        return values;
    }

    SimulationType GetSimulationType() const override
    {
        return SimulationType::kPauliPropagator;
    }

    void SaveState() override
    {
        pp->SaveState();
    }

    void RestoreState() override
    {
        pp->RestoreState();
    }

    void SetMultithreading(bool multithreading = true) override
    {
        enableMultithreading = multithreading;
        if (pp)
        {
            if (multithreading)
                pp->EnableParallel(pauliWorkerCount);
            else
                pp->DisableParallel();
        }
    }

    Types::qubit_t MeasureNoCollapse() override
    {
        if (GetNumberOfQubits() > sizeof(Types::qubit_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the Types::qubit_t type, the outcome will be "
                         "undefined"
                      << std::endl;
        {
            std::vector<int> qubitsInt(GetNumberOfQubits());
            std::iota(qubitsInt.begin(), qubitsInt.end(), 0);
            const auto res = pp->Sample(qubitsInt);
            Types::qubit_t result = 0;
            for (size_t i = 0; i < res.size(); ++i)
            {
                if (res[i])
                    result |= Types::BitAt(i);
            }
            return result;
        }
    }

    std::vector<bool> MeasureNoCollapseMany() override
    {
        std::vector<int> qubitsInt(GetNumberOfQubits());
        std::iota(qubitsInt.begin(), qubitsInt.end(), 0);
        return pp->Sample(qubitsInt);
    }

    void ApplyP(Types::qubit_t qubit, double lambda) override
    {
        pp->ApplyP(static_cast<unsigned int>(qubit), lambda);
        NotifyObservers({qubit});
    }

    void ApplyX(Types::qubit_t qubit) override
    {
        pp->ApplyX(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyY(Types::qubit_t qubit) override
    {
        pp->ApplyY(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyZ(Types::qubit_t qubit) override
    {
        pp->ApplyZ(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyH(Types::qubit_t qubit) override
    {
        pp->ApplyH(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyS(Types::qubit_t qubit) override
    {
        pp->ApplyS(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySDG(Types::qubit_t qubit) override
    {
        pp->ApplySDG(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyT(Types::qubit_t qubit) override
    {
        pp->ApplyT(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyTDG(Types::qubit_t qubit) override
    {
        pp->ApplyTDG(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySx(Types::qubit_t qubit) override
    {
        pp->ApplySX(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplySxDAG(Types::qubit_t qubit) override
    {
        pp->ApplySXDG(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyK(Types::qubit_t qubit) override
    {
        pp->ApplyK(static_cast<unsigned int>(qubit));
        NotifyObservers({qubit});
    }

    void ApplyRx(Types::qubit_t qubit, double theta) override
    {
        pp->ApplyRX(static_cast<unsigned int>(qubit), theta);
        NotifyObservers({qubit});
    }

    void ApplyRy(Types::qubit_t qubit, double theta) override
    {
        pp->ApplyRY(static_cast<unsigned int>(qubit), theta);
        NotifyObservers({qubit});
    }

    void ApplyRz(Types::qubit_t qubit, double theta) override
    {
        pp->ApplyRZ(static_cast<unsigned int>(qubit), theta);
        NotifyObservers({qubit});
    }

    void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) override
    {
        pp->ApplyU(static_cast<unsigned int>(qubit), theta, phi, lambda, gamma);
        NotifyObservers({qubit});
    }

    void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCX(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCY(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCZ(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) override
    {
        pp->ApplyCP(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit), lambda);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        pp->ApplyCRX(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit), theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        pp->ApplyCRY(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit), theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        pp->ApplyCRZ(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit), theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCH(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCSX(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        pp->ApplyCSXDAG(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit));
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        pp->ApplySWAP(static_cast<unsigned int>(qubit0), static_cast<unsigned int>(qubit1));
        NotifyObservers({qubit1, qubit0});
    }

    void ApplyCCX(Types::qubit_t qubit0, Types::qubit_t qubit1, Types::qubit_t qubit2) override
    {
        pp->ApplyCCX(static_cast<unsigned int>(qubit0), static_cast<unsigned int>(qubit1), static_cast<unsigned int>(qubit2));
        NotifyObservers({qubit2, qubit1, qubit0});
    }

    void ApplyCSwap(Types::qubit_t ctrl_qubit, Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        pp->ApplyCSwap(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(qubit0), static_cast<unsigned int>(qubit1));
        NotifyObservers({qubit1, qubit0, ctrl_qubit});
    }

    void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) override
    {
        pp->ApplyCU(static_cast<unsigned int>(ctrl_qubit), static_cast<unsigned int>(tgt_qubit), theta, phi, lambda, gamma);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    std::unique_ptr<ISimulator> Clone() override
    {
        auto cloned = std::make_unique<QCSimPauliPropagatorSimulator>();
        cloned->nrQubits = nrQubits;
        cloned->enableMultithreading = enableMultithreading;
        cloned->pauliWorkerCount = pauliWorkerCount;
        cloned->upcomingGates = upcomingGates;
        cloned->upcomingGateIndex = upcomingGateIndex;
        if (pp)
            cloned->pp = pp->Clone();
        for (const auto &[key, value] : configuration.GetConfigMap())
            cloned->Configure(key.c_str(), value.c_str());
        if (configuration.IsSet("seed"))
            cloned->SetSeed(DeriveSeed(std::stoull(configuration.GetConfiguration("seed")), nextSeedStream++));
        return cloned;
    }

  protected:
    std::unique_ptr<QcsimPauliPropagator> pp;

    size_t pauliWorkerCount = 0;
};
} // namespace Simulators::Private
#endif
