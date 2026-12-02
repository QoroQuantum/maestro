/**
 * @file Simulator.h
 * @ingroup simulators
 * @version 1.0
 *
 * @section DESCRIPTION
 *
 * The interface for a simulator.
 *
 * This interface extends the state interface allowing more operations to be
 * performed on the state, more specifically, the application of quantum gates.
 */

#pragma once

#ifndef _SIMULATOR_INTERFACE_H_
#define _SIMULATOR_INTERFACE_H_

#include "State.h"

namespace Simulators
{
enum class CliffordPhase
{
    Identity,
    S,
    Z,
    Sdg,
    Unsupported
};

// P(lambda) is Clifford at quarter turns. Outside the principal interval use
// the phase of the gate matrix: reducing a large angle modulo a rounded 2*pi
// can give a completely different phase.
inline CliffordPhase ClassifyCliffordPhase(double lambda)
{
    if (!std::isfinite(lambda))
        return CliffordPhase::Unsupported;
    constexpr double halfPi = 1.57079632679489661923;
    constexpr double tolerance = 1e-10;
    if (std::abs(lambda) > 2 * halfPi)
        lambda = std::atan2(std::sin(lambda), std::cos(lambda));
    const double magnitude = std::abs(lambda);
    if (magnitude <= tolerance)
        return CliffordPhase::Identity;
    if (std::abs(magnitude - halfPi) <= tolerance)
        return lambda > 0 ? CliffordPhase::S : CliffordPhase::Sdg;
    if (std::abs(magnitude - 2 * halfPi) <= tolerance)
        return CliffordPhase::Z;
    return CliffordPhase::Unsupported;
}

struct GateFusionStatistics
{
    uint64_t submittedGates = 0;
    uint64_t backendGates = 0;
    uint64_t fusedBlocks = 0;
    // Blocks of sampled channels applied without reading the state first, and
    // those among them that had to read it after all (see
    // FusionState::ResolveWithoutReading).
    uint64_t unreadBlocks = 0;
    uint64_t rereadBlocks = 0;
};

// Optional interfaces keep fusion-specific operations out of ISimulator's
// vtable, including for simulator implementations built against older headers.
class ICompletedFusionWindow
{
  public:
    virtual ~ICompletedFusionWindow() = default;
    virtual void FlushCompletedFusionPair(Types::qubit_t qubit) = 0;
    virtual void SetUpcomingGatesThroughFlush(const std::vector<std::shared_ptr<Circuits::IOperation<double>>> &gates) = 0;
};

class ILocalFusionPairPolicy
{
  public:
    virtual ~ILocalFusionPairPolicy() = default;
    // An unplanned local router may leave a completed pair pending when
    // moving its operands together now would be costly.
    virtual bool ShouldReleaseLocalFusionPair(Types::qubit_t first, Types::qubit_t second) const = 0;
};

/**
 * @class ISimulator
 * @brief Interface class for a quantum computing simulator.
 *
 * This is the interface that exposes the functionality of the quantum computing
 * simulators. Use them wrapped in shared pointers.
 * @sa IState
 * @sa AerSimulator
 * @sa QCSimSimulator
 */
class ISimulator : public IState, std::enable_shared_from_this<ISimulator>
{
  public:
    using Matrix8cd = Eigen::Matrix<std::complex<double>, 8, 8>;

    // Opt in to Maestro fusion; immediate implementations keep the default.
    virtual unsigned GetGateFusionMaxQubits() const
    {
        return 0;
    }

    virtual bool IsGateFusionEnabled() const
    {
        return false;
    }

    virtual GateFusionStatistics GetGateFusionStatistics() const
    {
        return {};
    }

    // Emits gates held back for fusion without waiting for the backend to
    // execute them. Flush() also waits; reads of the state flush on their own.
    virtual void FlushPendingGates()
    {
    }

    // Whether a quantum channel joins the operations held back for fusion
    // instead of ending them. The circuit executor then leaves the pending
    // operations alone around a channel operation.
    virtual bool FusesQuantumChannels() const
    {
        return false;
    }

    // Steps over a circuit operation that changes no state (a delay) without
    // emitting the operations held back for fusion. Returns false when the
    // simulator needs them emitted at that position; the caller then treats
    // the operation as any other boundary.
    virtual bool SkipIdleOperation()
    {
        return false;
    }

    virtual void ApplyGenericThreeQubitGate(Types::qubit_t, Types::qubit_t, Types::qubit_t, const Matrix8cd &)
    {
        throw std::runtime_error("Generic three-qubit gates are unsupported");
    }

    // Native CUDA device, or -1 for CPU/uninitialized simulators.
    virtual int GetGpuDevice() const
    {
        return -1;
    }

    /**
     * @brief Apply a generic one-qubit gate to the specified qubit.
     * @param qubit The qubit to apply the gate to.
     * @param gate The 2x2 matrix representing the gate.
     */
    virtual void ApplyGenericOneQubitGate(Types::qubit_t qubit, const Eigen::Matrix2cd &gate) = 0;

    /**
     * @brief Apply a generic two-qubit gate to the specified qubits.
     * @param qubit0 The first qubit to apply the gate to.
     * @param qubit1 The second qubit to apply the gate to.
     * @param gate The 4x4 matrix representing the gate.
     */
    virtual void ApplyGenericTwoQubitGate(Types::qubit_t qubit0, Types::qubit_t qubit1, const Eigen::Matrix4cd &gate) = 0;

    /**
     * @brief Applies a phase shift gate to the qubit
     *
     * Applies a specified phase shift gate to the qubit
     * @param qubit The qubit to apply the gate to.
     * @param lambda The phase shift angle.
     */
    virtual void ApplyP(Types::qubit_t qubit, double lambda) = 0;

    /**
     * @brief Applies a not gate to the qubit
     *
     * Applies a not (X) gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyX(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Y gate to the qubit
     *
     * Applies a not (Y) gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyY(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Z gate to the qubit
     *
     * Applies a not (Z) gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyZ(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Hadamard gate to the qubit
     *
     * Applies a Hadamard gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyH(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a S gate to the qubit
     *
     * Applies a S gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyS(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a S dagger gate to the qubit
     *
     * Applies a S dagger gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplySDG(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a T gate to the qubit
     *
     * Applies a T gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyT(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a T dagger gate to the qubit
     *
     * Applies a T dagger gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyTDG(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Sx gate to the qubit
     *
     * Applies a Sx gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplySx(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Sx dagger gate to the qubit
     *
     * Applies a Sx dagger gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplySxDAG(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a K gate to the qubit
     *
     * Applies a K (Hy) gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     */
    virtual void ApplyK(Types::qubit_t qubit) = 0;

    /**
     * @brief Applies a Rx gate to the qubit
     *
     * Applies an x rotation gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     * @param theta The rotation angle.
     */
    virtual void ApplyRx(Types::qubit_t qubit, double theta) = 0;

    /**
     * @brief Applies a Ry gate to the qubit
     *
     * Applies a y rotation gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     * @param theta The rotation angle.
     */
    virtual void ApplyRy(Types::qubit_t qubit, double theta) = 0;

    /**
     * @brief Applies a Rz gate to the qubit
     *
     * Applies a z rotation gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     * @param theta The rotation angle.
     */
    virtual void ApplyRz(Types::qubit_t qubit, double theta) = 0;

    /**
     * @brief Applies a U gate to the qubit
     *
     * Applies a U gate to the specified qubit
     * @param qubit The qubit to apply the gate to.
     * @param theta The first parameter.
     * @param phi The second parameter.
     * @param lambda The third parameter.
     * @param gamma The fourth parameter.
     */
    virtual void ApplyU(Types::qubit_t qubit, double theta, double phi, double lambda, double gamma) = 0;

    /**
     * @brief Applies a CX gate to the qubits
     *
     * Applies a controlled X gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCX(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a CY gate to the qubits
     *
     * Applies a controlled Y gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCY(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a CZ gate to the qubits
     *
     * Applies a controlled Z gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCZ(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a CP gate to the qubits
     *
     * Applies a controlled phase gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     * @param lambda The phase shift angle.
     */
    virtual void ApplyCP(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double lambda) = 0;

    /**
     * @brief Applies a CRx gate to the qubits
     *
     * Applies a controlled x rotation gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     * @param theta The rotation angle.
     */
    virtual void ApplyCRx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) = 0;

    /**
     * @brief Applies a CRy gate to the qubits
     *
     * Applies a controlled y rotation gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     * @param theta The rotation angle.
     */
    virtual void ApplyCRy(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) = 0;

    /**
     * @brief Applies a CRz gate to the qubits
     *
     * Applies a controlled z rotation gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     * @param theta The rotation angle.
     */
    virtual void ApplyCRz(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta) = 0;

    /**
     * @brief Applies a CH gate to the qubits
     *
     * Applies a controlled Hadamard gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCH(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a CSx gate to the qubits
     *
     * Applies a controlled squared root not gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCSx(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a CSx dagger gate to the qubits
     *
     * Applies a controlled squared root not dagger gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     */
    virtual void ApplyCSxDAG(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit) = 0;

    /**
     * @brief Applies a swap gate to the qubits
     *
     * Applies a swap gate to the specified qubits
     * @param qubit0 The first qubit
     * @param qubit1 The second qubit
     */
    virtual void ApplySwap(Types::qubit_t qubit0, Types::qubit_t qubit1) = 0;

    /**
     * @brief Applies a controlled controlled not gate to the qubits
     *
     * Applies a controlled controlled not gate to the specified qubits
     * @param qubit0 The first control qubit
     * @param qubit1 The second control qubit
     * @param qubit2 The target qubit
     */
    virtual void ApplyCCX(Types::qubit_t qubit0, Types::qubit_t qubit1, Types::qubit_t qubit2) = 0;

    /**
     * @brief Applies a controlled swap gate to the qubits
     *
     * Applies a controlled swap gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param qubit0 The first qubit
     * @param qubit1 The second qubit
     */
    virtual void ApplyCSwap(Types::qubit_t ctrl_qubit, Types::qubit_t qubit0, Types::qubit_t qubit1) = 0;

    /**
     * @brief Applies a controlled U gate to the qubits
     *
     * Applies a controlled U gate to the specified qubits
     * @param ctrl_qubit The control qubit
     * @param tgt_qubit The target qubit
     * @param theta Theta parameter for the U gate
     * @param phi Phi parameter for the U gate
     * @param lambda Lambda parameter for the U gate
     * @param gamma Gamma parameter for the U gate
     */
    virtual void ApplyCU(Types::qubit_t ctrl_qubit, Types::qubit_t tgt_qubit, double theta, double phi, double lambda, double gamma) = 0;

    /**
     * @brief Applies a nop
     *
     * Applies a nop (no operation).
     * Typically does (almost) nothing. Equivalent to an identity.
     * For qiskit aer it will send the 'nop' to the qiskit aer simulator.
     */
    virtual void ApplyNop() = 0;

    /**
     * @brief Initializes the state to a computational basis state.
     *
     * Generic fallback usable by any simulator: resets to |0...0> and applies
     * X on every set bit. Backends with a more direct primitive (density
     * matrix, matrix product operator, matrix product state, statevector)
     * override this for efficiency.
     */
    void InitializeToBasisState(size_t num_qubits, Types::qubit_t basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        AllocateQubits(num_qubits);
        Initialize();
        for (size_t q = 0; q < num_qubits; ++q)
            if ((basisState >> q) & 1ULL)
                ApplyX(static_cast<Types::qubit_t>(q));
    }

    /**
     * @brief Initializes the state to a computational basis state.
     *
     * Generic fallback, see the Types::qubit_t overload; this one is not
     * limited to 64 qubits.
     */
    void InitializeToBasisState(size_t num_qubits, const std::vector<bool> &basisState) override
    {
        if (num_qubits == 0)
            return;
        Clear();
        AllocateQubits(num_qubits);
        Initialize();
        for (size_t q = 0; q < num_qubits && q < basisState.size(); ++q)
            if (basisState[q])
                ApplyX(static_cast<Types::qubit_t>(q));
    }

    /**
     * @brief Clones the simulator.
     *
     * Clones the simulator, including the state, the configuration and the
     * internally saved state, if any. Does not copy the observers. Should be used
     * mainly internally, to optimise multiple shots execution, copying the state
     * from the simulator used for timing.
     *
     * @return A unique pointer to the cloned simulator.
     */
    virtual std::unique_ptr<ISimulator> Clone() = 0;

    // A logical execution stream is assigned before jobs enter the worker pool.
    // Backends can copy state without consuming their ordinary clone ordinal.
    virtual std::unique_ptr<ISimulator> CloneForExecution(uint64_t seed)
    {
        auto clone = Clone();
        clone->SetSeed(seed);
        return clone;
    }

    // Observe a prefix while a seeded trajectory continues. A channel-fusing
    // backend must keep its pending branch order intact or decline the read.
    virtual bool TryPrefixExpectations(const std::vector<std::string> &paulis, std::vector<double> &values)
    {
        if (FusesQuantumChannels())
            return false;
        values = ExpectationValues(paulis);
        return true;
    }

    // Reset specified qubits to |0> or |1> (per resetTargets) as a single circuit
    // operation so wrappers such as FusionState consume one boundary without
    // invalidating prepared routing plans on |1> resets.
    virtual void ApplyResetToTargets(const Types::qubits_vector &qubits, const std::vector<bool> &resetTargets)
    {
        ApplyReset(qubits);
        for (size_t qi = 0; qi < resetTargets.size() && qi < qubits.size(); ++qi)
        {
            if (resetTargets[qi])
            {
                ApplyX(qubits[qi]);
                if (SupportsMPSSwapOptimization())
                {
                    const auto counter = GetGatesCounter();
                    if (counter > 0)
                        SetGatesCounter(counter - 1);
                }
            }
        }
    }

    // Emit only the pending two-site fusion block containing this qubit.
    // A prepared circuit calls this after the last use of both operands.
    void FlushCompletedFusionPair(Types::qubit_t qubit)
    {
        if (auto *window = dynamic_cast<ICompletedFusionWindow *>(this))
            window->FlushCompletedFusionPair(qubit);
    }

    // The caller will execute this gate sequence unchanged and flush at its end.
    // Use SetUpcomingGates for a partial lookahead that can be followed by more gates.
    void SetUpcomingGatesThroughFlush(const std::vector<std::shared_ptr<Circuits::IOperation<double>>> &gates)
    {
        if (auto *window = dynamic_cast<ICompletedFusionWindow *>(this))
            window->SetUpcomingGatesThroughFlush(gates);
        else
            SetUpcomingGates(gates);
    }

    /**
     * @brief Get a shared pointer to this object.
     *
     * Returns a shared pointer to this object.
     * The object needs to be already wrapped in a shared pointer.
     * @return A shared pointer to this object.
     */
    std::shared_ptr<ISimulator> getptr()
    {
        return shared_from_this();
    }

  protected:
    void ApplyCliffordPhase(Types::qubit_t qubit, double lambda)
    {
        switch (ClassifyCliffordPhase(lambda))
        {
        case CliffordPhase::Identity:
            NotifyObservers({qubit});
            return;
        case CliffordPhase::S:
            ApplyS(qubit);
            return;
        case CliffordPhase::Z:
            ApplyZ(qubit);
            return;
        case CliffordPhase::Sdg:
            ApplySDG(qubit);
            return;
        case CliffordPhase::Unsupported:
            throw std::runtime_error("ApplyP: Invalid phase shift angle for a Clifford gate");
        }
    }
};
} // namespace Simulators

#endif // !_SIMULATOR_INTERFACE_H_
