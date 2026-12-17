#pragma once
#if defined(INCLUDED_BY_FACTORY) && defined(__linux__)
#include "../Core/Factory.h"
#include "GpuDenseSimulator.h"

namespace Simulators::Private
{
// density_matrix backend. Owns exactly one native Gpu implementation.
class GpuDensityMatrixSimulator : public GpuDenseSimulator
{
  public:
    GpuDensityMatrixSimulator()
    {
        configuration.SetConfiguration("method", "density_matrix");
    }

    GpuExtensionView DenseApi() const override
    {
        if (!densityMatrix)
            throw std::runtime_error("GPU dense simulator is uninitialized");
        return densityMatrix->Extensions();
    }

    const char *MethodName() const override
    {
        return "density_matrix";
    }

    void Initialize() override
    {
        if (nrQubits)
        {
            auto initializationLock = GpuLibrary::GetInstance()->LockInitialization();
            const int gpuDevice = configuration.IsSet("gpu_device") ? Configuration::ParseGpuDevice(configuration.GetConfiguration("gpu_device"))
                                                                    : SimulatorsFactory::ResolveGpuDevice();
            configuration.SetConfiguration("gpu_device", std::to_string(gpuDevice));
            if (!SimulatorsFactory::GetGpuLibrary(gpuDevice))
                throw std::runtime_error("GpuState::Initialize: Unable to initialize GPU device " + std::to_string(gpuDevice));
            {
                densityMatrix = SimulatorsFactory::CreateGpuDensityMatrix(gpuDevice);
                if (!densityMatrix)
                    throw std::runtime_error("GpuState::Initialize: Failed to create the density matrix "
                                             "state.");
                for (const auto &[key, value] : configuration.GetConfigMap())
                    if (key != "method")
                        Configure(key.c_str(), value.c_str());
                if (!densityMatrix->Create(nrQubits))
                    throw std::runtime_error("GpuState::Initialize: Failed to initialize the density matrix "
                                             "state.");
            }
            if (GetGpuDevice() != gpuDevice)
                throw std::runtime_error("GpuState::Initialize: GPU plugin did not confirm the requested "
                                         "device; update the GPU library");
        }
    }

    void InitializeState(size_t num_qubits, std::vector<std::complex<double>> &amplitudes) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        const bool created = densityMatrix->CreateWithState(nrQubits, reinterpret_cast<const double *>(amplitudes.data()));
        if (!created)
            throw std::runtime_error("GpuState::InitializeState: Failed to initialize the state.");
    }

#ifndef NO_QISKIT_AER
    void InitializeState(size_t num_qubits, AER::Vector<std::complex<double>> &amplitudes) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        const bool created = densityMatrix->CreateWithState(nrQubits, reinterpret_cast<const double *>(amplitudes.data()));
        if (!created)
            throw std::runtime_error("GpuState::InitializeState: Failed to initialize the state.");
    }

#endif

    void InitializeState(size_t num_qubits, Eigen::VectorXcd &amplitudes) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        const bool created = densityMatrix->CreateWithState(nrQubits, reinterpret_cast<const double *>(amplitudes.data()));
        if (!created)
            throw std::runtime_error("GpuState::InitializeState: Failed to initialize the state.");
    }

    void InitializeToBasisState(size_t num_qubits, Types::qubit_t basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        const bool created = densityMatrix->CreateWithBasisState(nrQubits, static_cast<unsigned long long>(basisState));
        if (!created)
            throw std::runtime_error("GpuState::InitializeToBasisState: Failed to initialize the "
                                     "state.");
    }

    void InitializeToMixtureOfBasisStates(size_t num_qubits, const std::vector<std::pair<Types::qubit_t, double>> &mixture) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        nrQubits = num_qubits;
        Initialize();
        std::vector<std::pair<unsigned long long, double>> converted;
        converted.reserve(mixture.size());
        for (const auto &[basisState, weight] : mixture)
            converted.emplace_back(static_cast<unsigned long long>(basisState), weight);
        const bool created = densityMatrix->CreateWithMixtureOfBasisStates(nrQubits, converted);
        if (!created)
            throw std::runtime_error("GpuState::InitializeToMixtureOfBasisStates: Failed to initialize "
                                     "the state.");
    }

    void Reset() override
    {
        if (densityMatrix)
            densityMatrix->Reset();
        upcomingGateIndex = 0;
    }

    void Configure(const char *key, const char *value) override
    {
        if (!key || !value)
            return;
        if (std::string_view(key) == "gpu_tile_qubits")
        {
            configuration.SetConfiguration(key, value);
            if (densityMatrix)
                RequireGateSuccess(DenseApi().Call(&GpuApi::DMSetTileQubits, std::stoi(value)), "tile size");
            return;
        }
        if (std::string("gpu_device") == key)
        {
            const int device = Configuration::ParseGpuDevice(value);
            if ((densityMatrix) && device != Configuration::ParseGpuDevice(configuration.GetConfiguration(key)))
                throw std::invalid_argument("gpu_device cannot change after initialization; clear the "
                                            "simulator first");
            configuration.SetConfiguration(key, std::to_string(device));
            return;
        }
        const auto svdGroup = Configuration::GpuSvdSettingGroup(key);
        if (!svdGroup.empty())
        {
            Configuration::ParseGpuSvdFlag(value);
            configuration.SetConfiguration(key, value);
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
            if ((densityMatrix && densityMatrix->IsCreated()))
                return;
            if (densityMatrix)
                densityMatrix->SetDataType(useDouble);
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
            if (densityMatrix)
                densityMatrix->SetSeed(seed);
            return;
        }
        // Configuration can be replayed from another method. Preserve the
        // numeric validation, but tensor truncation has no native effect here.
        if (std::string("matrix_product_state_truncation_threshold") == key || std::string("matrix_product_operator_truncation_threshold") == key)
            std::stod(value);
        else if (std::string("matrix_product_state_max_bond_dimension") == key || std::string("matrix_product_operator_max_bond_dimension") == key)
            std::stoi(value);
    }

    std::string GetConfiguration(const char *key) const override
    {
        if (!key)
            return {};
        if (std::string(key) == "precision" || std::string(key) == "use_double_precision")
        {
            const bool useDouble = densityMatrix ? densityMatrix->IsDoublePrecision() : configuration.GetConfiguration("precision") == "double";
            return std::string(key) == "precision" ? (useDouble ? "double" : "single") : (useDouble ? "1" : "0");
        }
        if (!key)
            return {};
        if (std::string("method") == key)
            return MethodName();
        return configuration.GetConfiguration(key);
    }

    size_t AllocateQubits(size_t num_qubits) override
    {
        if (densityMatrix)
            return 0;
        const size_t oldNrQubits = nrQubits;
        nrQubits += num_qubits;
        return oldNrQubits;
    }

    void Clear() override
    {
        densityMatrix = nullptr;
        nrQubits = 0;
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
        return Collapse<int>(qubits, [&](auto &sites, auto &bits) {
            return densityMatrix->MeasureQubits(sites, bits);
        });
    }

    std::vector<bool> MeasureMany(const Types::qubits_vector &qubits) override
    {
        auto bits = CollapseSites(qubits);
        NotifyObservers(qubits);
        return bits;
    }

    void ApplyReset(const Types::qubits_vector &qubits) override
    {
        DontNotify();
        {
            for (size_t qubit : qubits)
                densityMatrix->ApplyReset(qubit);
        }
        Notify();
        NotifyObservers(qubits);
    }

    bool SupportsQuantumChannels() const override
    {
        return true;
    }

    bool SupportsSuperoperators() const override
    {
        return densityMatrix && densityMatrix->Extensions().Has(&GpuApi::DMApplySuperoperator);
    }

    void ApplySuperoperator(const Types::qubits_vector &targets, const Eigen::MatrixXcd &matrix) override
    {
        const auto sites = ChannelSites(targets, targets.size());
        const Eigen::Index dimension = 1 << (2 * sites.size());
        if (matrix.rows() != dimension || matrix.cols() != dimension || !matrix.allFinite())
            throw std::invalid_argument("Invalid local superoperator");
        if (!SupportsSuperoperators())
            throw std::runtime_error("GPU superoperators require an initialized backend and an updated plugin");
        // FP32 tiles do not widen very small products as the scalar path
        // does. Leave those maps to the native single-operation kernel.
        if (collecting && (densityMatrix->IsDoublePrecision() ||
                           (matrix.cwiseAbs().maxCoeff() <= 2. && (matrix.array().abs() == 0. || matrix.array().abs() > 1.e-18).all())))
        {
            operations.push_back({targets, matrix, true});
            NotifyObservers(targets);
            return;
        }
        FlushBatch();
        RequireGateSuccess(densityMatrix->Extensions().Call(&GpuApi::DMApplySuperoperator, sites.size(), sites.data(),
                                                       reinterpret_cast<const double *>(matrix.data())), "superoperator");
        NotifyObservers(targets);
    }

    void ApplyQuantumChannel(const Types::qubits_vector &targets, const QuantumChannel &channel) override
    {
        if (!densityMatrix)
            throw std::runtime_error("GPU quantum channels require an initialized backend");
        const auto sites = ChannelSites(targets, channel.GetNumberOfQubits());
        if (SupportsSuperoperators())
            return ApplySuperoperator(targets, channel.Superoperator());
        const auto &kraus = channel.GetKrausOperators();
        const auto data = PackKraus(kraus);
        RequireGateSuccess(densityMatrix->ApplyKraus(sites, kraus.size(), data.data()), "quantum channel");
        NotifyObservers(targets);
    }

    std::complex<double> DensityMatrixTrace() const override
    {
        if (densityMatrix)
            return densityMatrix->Trace();
        throw std::runtime_error("GPU mixed-state diagnostics require density_matrix or "
                                 "matrix_product_operator");
    }

    double DensityMatrixPurity() const override
    {
        if (densityMatrix)
            return densityMatrix->Purity();
        throw std::runtime_error("GPU mixed-state diagnostics require density_matrix or "
                                 "matrix_product_operator");
    }

    std::complex<double> DensityMatrixTraceOfSquare() const override
    {
        if (densityMatrix)
        {
            const double tr = densityMatrix->Trace();
            return densityMatrix->Purity() * tr * tr;
        }
        throw std::runtime_error("GPU mixed-state diagnostics require density_matrix or "
                                 "matrix_product_operator");
    }

    std::complex<double> DensityMatrixOverlap(const IState &other) const override
    {
        const auto *rhs = dynamic_cast<const GpuDensityMatrixSimulator *>(&other);
        if (!rhs)
            throw std::invalid_argument("Density-matrix overlap requires matching GPU backends");
        if (densityMatrix && rhs->densityMatrix)
            return densityMatrix->HilbertSchmidtOverlap(*rhs->densityMatrix);
        throw std::invalid_argument("Density-matrix overlap requires two density matrices or two MPOs");
    }

    double DensityMatrixHermiticityResidual() const override
    {
        if (densityMatrix)
            return densityMatrix->IsHermitian() ? 0. : std::numeric_limits<double>::infinity();
        throw std::runtime_error("GPU mixed-state diagnostics require density_matrix or "
                                 "matrix_product_operator");
    }

    bool IsDensityMatrixHermitian(double eps = 1e-10) const override
    {
        if (densityMatrix)
            return densityMatrix->IsHermitian(eps);
        throw std::runtime_error("GPU mixed-state diagnostics require density_matrix or "
                                 "matrix_product_operator");
    }

    Eigen::MatrixXcd PartialTrace(const Types::qubits_vector &qubits) const override
    {
        std::vector<int> keep(qubits.begin(), qubits.end());
        const auto values = densityMatrix ? densityMatrix->PartialTrace(keep) : throw std::runtime_error("GPU partial trace requires a mixed-state backend");
        const Eigen::Index dim = static_cast<Eigen::Index>(size_t{1} << keep.size());
        return Eigen::Map<const Eigen::MatrixXcd>(values.data(), dim, dim);
    }

    double FidelityWithStatevector(const Eigen::VectorXcd &psi) const override
    {
        std::vector<double> raw(2 * static_cast<size_t>(psi.size()));
        for (Eigen::Index i = 0; i < psi.size(); ++i)
        {
            raw[2 * i] = psi[i].real();
            raw[2 * i + 1] = psi[i].imag();
        }
        if (densityMatrix)
            return densityMatrix->FidelityWithStatevector(raw.data());
        throw std::runtime_error("GPU mixed-state fidelity requires density_matrix or "
                                 "matrix_product_operator");
    }

    double Probability(Types::qubit_t outcome) override
    {
        RequireBasisState(outcome);
        return densityMatrix->Probability(outcome);
    }

    std::complex<double> Amplitude(Types::qubit_t outcome) override
    {
        throw std::runtime_error("GpuState::Amplitude: Amplitudes are not defined for density "
                                 "matrices.");
    }

    std::vector<double> AllProbabilities() override
    {
        RequireQubits(GetNumberOfQubits()); // a register without qubits has no state to list
        if (nrQubits >= std::numeric_limits<size_t>::digits)
            throw std::length_error("Full probability enumeration exceeds the basis-index API; query "
                                    "selected bit vectors");
        const size_t numStates = size_t{1} << nrQubits;
        std::vector<double> result(numStates);
        densityMatrix->AllProbabilities(result.data());
        return result;
    }

    std::unordered_map<Types::qubit_t, Types::qubit_t> SampleCounts(const Types::qubits_vector &qubits, size_t shots = 1000) override
    {
        if (qubits.empty() || shots == 0)
            return {};
        if (qubits.size() > sizeof(Types::qubit_t) * 8)
            std::cerr << "Warning: The number of qubits to measure is larger than the "
                         "number of bits in the Types::qubit_t type, the outcome will be "
                         "undefined"
                      << std::endl;
        std::unordered_map<Types::qubit_t, Types::qubit_t> result;
        DontNotify();
        {
            std::vector<long int> samples(shots);
            if (!densityMatrix->SampleAll(shots, samples.data()))
            {
                Notify();
                throw std::runtime_error("GpuState::SampleCounts: Density-matrix sampling failed.");
            }
            for (auto outcome : samples)
            {
                Types::qubit_t translatedOutcome = 0;
                for (size_t i = 0; i < qubits.size(); ++i)
                    if (outcome & (1ULL << qubits[i]))
                        translatedOutcome |= 1ULL << i;
                ++result[translatedOutcome];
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
            std::vector<long int> samples(shots);
            if (!densityMatrix->SampleAll(shots, samples.data()))
            {
                Notify();
                throw std::runtime_error("GpuState::SampleCountsMany: Density-matrix sampling failed.");
            }
            std::vector<bool> outcomeVec(qubits.size());
            for (auto outcome : samples)
            {
                for (size_t i = 0; i < qubits.size(); ++i)
                    outcomeVec[i] = ((outcome >> qubits[i]) & 1) != 0;
                ++result[outcomeVec];
            }
        }
        Notify();
        NotifyObservers(qubits);
        return result;
    }

    double ExpectationValue(const std::string &pauliString) override
    {
        ValidatePauliString(pauliString);
        double result = 0.0;
        result = densityMatrix->ExpectationValue(pauliString);
        return result;
    }

    int GetGpuDevice() const override
    {
        if (densityMatrix)
            return densityMatrix->GetGpuDevice();
        return -1;
    }

    SimulationType GetSimulationType() const override
    {
        return SimulationType::kDensityMatrix;
    }

    void Flush() override
    {
        const bool done = densityMatrix ? densityMatrix->Synchronize() : true;
        if (!done)
            throw std::runtime_error("GpuState::Flush: device synchronization failed");
    }

    void SaveState() override
    {
        densityMatrix->SaveState();
    }

    void RestoreState() override
    {
        densityMatrix->RestoreState();
    }

    Types::qubit_t MeasureNoCollapse() override
    {
        std::vector<long int> samples(1);
        if (!densityMatrix->SampleAll(1, samples.data()))
            throw std::runtime_error("GpuState::MeasureNoCollapse: Density-matrix sampling failed.");
        return static_cast<Types::qubit_t>(samples.front());
    }

    std::vector<bool> MeasureNoCollapseMany() override
    {
        std::vector<long int> samples(1);
        if (!densityMatrix->SampleAll(1, samples.data()))
            throw std::runtime_error("GpuState::MeasureNoCollapseMany: Density-matrix sampling failed.");
        std::vector<bool> result(nrQubits, false);
        for (size_t i = 0; i < nrQubits; ++i)
            result[i] = ((samples.front() >> i) & 1) != 0;
        return result;
    }

    template <class Matrix> void ApplyUnitary(const Types::qubits_vector &targets, const Matrix &gate)
    {
        if (!densityMatrix || !densityMatrix->Extensions().Has(&GpuApi::DMApplyUnitary) || !(NormDeviation(gate) <= kNormDeviationTolerance))
            return ApplyQuantumChannel(targets, QuantumChannel({gate}));
        const auto sites = ChannelSites(targets, targets.size());
        RequireGateSuccess(densityMatrix->Extensions().Call(&GpuApi::DMApplyUnitary, sites.size(), sites.data(),
                                                           reinterpret_cast<const double *>(gate.data())), "unitary");
        NotifyObservers(targets);
    }

    void ApplyGenericOneQubitGate(Types::qubit_t qubit, const Eigen::Matrix2cd &gate) override
    {
        ApplyUnitary({qubit}, gate);
    }

    void ApplyGenericTwoQubitGate(Types::qubit_t qubit0, Types::qubit_t qubit1, const Eigen::Matrix4cd &gate) override
    {
        ApplyUnitary({qubit0, qubit1}, gate);
    }

    void ApplyP(Types::qubit_t qubit, double lambda) override
    {
        densityMatrix->ApplyP(qubit, lambda);
        NotifyObservers({qubit});
    }

    void ApplyX(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyX(qubit);
        NotifyObservers({qubit});
    }

    void ApplyY(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyY(qubit);
        NotifyObservers({qubit});
    }

    void ApplyZ(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyZ(qubit);
        NotifyObservers({qubit});
    }

    void ApplyH(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyH(qubit);
        NotifyObservers({qubit});
    }

    void ApplyS(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyS(qubit);
        NotifyObservers({qubit});
    }

    void ApplySDG(Types::qubit_t qubit) override
    {
        densityMatrix->ApplySDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplyT(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyT(qubit);
        NotifyObservers({qubit});
    }

    void ApplyTDG(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyTDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplySx(Types::qubit_t qubit) override
    {
        densityMatrix->ApplySX(qubit);
        NotifyObservers({qubit});
    }

    void ApplySxDAG(Types::qubit_t qubit) override
    {
        densityMatrix->ApplySXDG(qubit);
        NotifyObservers({qubit});
    }

    void ApplyK(Types::qubit_t qubit) override
    {
        densityMatrix->ApplyK(qubit);
        NotifyObservers({qubit});
    }

    void ApplyRx(Types::qubit_t qubit, double theta) override
    {
        densityMatrix->ApplyRx(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyRy(Types::qubit_t qubit, double theta) override
    {
        densityMatrix->ApplyRy(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyRz(Types::qubit_t qubit, double theta) override
    {
        densityMatrix->ApplyRz(qubit, theta);
        NotifyObservers({qubit});
    }

    void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) override
    {
        densityMatrix->ApplyU(qubit, theta, phi, lambda, gamma);
        NotifyObservers({qubit});
    }

    void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCX(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCY(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCZ(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) override
    {
        densityMatrix->ApplyCP(ctrl_qubit, tgt_qubit, lambda);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        densityMatrix->ApplyCRx(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        densityMatrix->ApplyCRy(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) override
    {
        densityMatrix->ApplyCRz(ctrl_qubit, tgt_qubit, theta);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCH(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCSX(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) override
    {
        densityMatrix->ApplyCSXDG(ctrl_qubit, tgt_qubit);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        densityMatrix->ApplySwap(qubit0, qubit1);
        NotifyObservers({qubit1, qubit0});
    }

    void ApplyCCX(Types::qubit_t qubit0, Types::qubit_t qubit1, Types::qubit_t qubit2) override
    {
        densityMatrix->ApplyCCX(qubit0, qubit1, qubit2);
        NotifyObservers({qubit0, qubit1, qubit2});
    }

    void ApplyCSwap(Types::qubit_t ctrl_qubit, Types::qubit_t qubit0, Types::qubit_t qubit1) override
    {
        densityMatrix->ApplyCSwap(ctrl_qubit, qubit0, qubit1);
        NotifyObservers({qubit1, qubit0, ctrl_qubit});
    }

    void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) override
    {
        densityMatrix->ApplyCU(ctrl_qubit, tgt_qubit, theta, phi, lambda, gamma);
        NotifyObservers({tgt_qubit, ctrl_qubit});
    }

    std::unique_ptr<ISimulator> Clone() override
    {
        auto cloned = std::make_unique<GpuDensityMatrixSimulator>();
        cloned->nrQubits = nrQubits;
        cloned->upcomingGates = upcomingGates;
        cloned->upcomingGateIndex = upcomingGateIndex;
        cloned->configuration = configuration;
        if (densityMatrix)
        {
            cloned->densityMatrix = densityMatrix->Clone();
            if (!cloned->densityMatrix)
                throw std::runtime_error("GpuSimulator::Clone: Failed to clone density matrix state.");
        }
        if (configuration.IsSet("seed"))
            cloned->SetSeed(DeriveSeed(std::stoull(configuration.GetConfiguration("seed")), nextSeedStream++));
        return cloned;
    }

  protected:
    std::unique_ptr<GpuDensityMatrix> densityMatrix;
};
} // namespace Simulators::Private
#endif
