/**
 * @file NoiseModel.h
 * @ingroup noise
 * @brief Pauli and coherent noise models for quantum circuit simulation.
 *
 * Defines a NoiseModel that maps per-qubit noise parameters and provides:
 *   - A single-layer analytical damping estimate for expectation values.
 *   - Monte Carlo Pauli noise injection for shot-based execution.
 *   - Coherent-unitary noise injection via systematic over/under-rotations.
 *
 * ## Pauli (incoherent) noise
 *
 * Pauli channel: Λ(ρ) = (1-px-py-pz)ρ + px·XρX + py·YρY + pz·ZρZ
 *
 * ## Analytical damping — scope and limitations
 *
 * compute_damping() returns ∏_q damping(P_q, q) for a Pauli string
 * P = P_0 ⊗ ... ⊗ P_{n-1}, where damping(X,q) = 1 - 2(py_q + pz_q), etc.
 *
 * This factor is EXACT only for a single Pauli layer applied immediately
 * before measurement:
 *   ⟨P⟩ = damping(P) · ⟨P⟩_ideal   iff the channel acts once, at the end.
 *
 * It is an APPROXIMATION for a circuit carrying noise after every gate:
 *   - Pauli channels do not commute through general (non-Clifford) gates, so
 *     they cannot be collected into one terminal layer.
 *   - Even in the commuting case the damping compounds with the number of
 *     noisy layers acting on each qubit (≈ damping^(gates on q)), which this
 *     single factor does not model.
 * The result is therefore an upper bound on ⟨P⟩ (noise is underestimated),
 * and the gap grows with circuit depth. Use noisy_execute / a density-matrix
 * or MPO backend when the magnitude of the noise matters.
 *
 * ## Coherent noise
 *
 * Instead of stochastic Pauli gates, coherent noise injects deterministic
 * rotation gates after every gate. For a depolarising probability p, the
 * rotation angle is ε = 2·arcsin(√p), which produces the same average gate
 * infidelity as the corresponding Pauli channel while preserving coherence.
 * "Coherent depolarizing" rotates by ε about a body diagonal (±1, ±1, ±1)/√3
 * of the Bloch sphere, so its Pauli twirl is exactly DEPOLARIZE1(p) and it
 * acts on every measurement basis. Coherent dephasing and bit flip are the
 * single-axis Z and X versions.
 *
 * The over/under-rotation sign is drawn ONCE PER QUBIT per realization and
 * then held fixed for the whole circuit, so the error is systematic and
 * accumulates coherently (the physical situation this model exists for).
 * Re-drawing the sign at every gate would instead produce a random walk whose
 * ensemble average is just the phase-flip channel with probability p, i.e.
 * nothing that set_dephasing(p) does not already provide.
 *
 * The coherent model supports per-qubit, per-axis rotation angles.
 * Convenience setters (set_coherent_depolarizing, etc.) convert from
 * error probability to angle automatically.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../Circuit/ChainOrder.h"
#include "../Circuit/Circuit.h"

namespace noise
{

/// Validate a probability-like parameter, mirroring QuantumChannel's checks.
/// The sampled (circuit-rewrite) injectors cannot detect bad input on their
/// own -- a negative or >1 probability silently skews the sampling -- while
/// the exact-channel path throws deep inside QuantumChannel. Validating in the
/// setters makes both backends reject the same inputs, at the point of error.
inline double checked_probability_(double value, const char *name)
{
    if (!std::isfinite(value) || value < 0.0 || value > 1.0)
        throw std::invalid_argument(std::string(name) + " must be finite and in [0, 1]");
    return value;
}

/// Validate that X/Y/Z error probabilities form a valid Pauli channel.
inline void checked_pauli_probabilities_(double px, double py, double pz)
{
    checked_probability_(px, "Pauli X probability");
    checked_probability_(py, "Pauli Y probability");
    checked_probability_(pz, "Pauli Z probability");
    const double total = px + py + pz;
    if (!std::isfinite(total) || total > 1.0 + 1e-12)
        throw std::invalid_argument("Pauli error probabilities must sum to at most one");
}

/// Validate a duration in seconds (finite, nonnegative).
inline double checked_duration_(double value, const char *name)
{
    if (!std::isfinite(value) || value < 0.0)
        throw std::invalid_argument(std::string(name) + " must be finite and nonnegative");
    return value;
}

/// Validate a relaxation/coherence time (positive; infinity means "no decay").
inline double checked_time_constant_(double value, const char *name)
{
    if (std::isnan(value) || value <= 0.0)
        throw std::invalid_argument(std::string(name) + " must be positive (infinity is allowed)");
    return value;
}

/// Validate a finite real parameter, such as a rotation angle.
inline double checked_finite_(double value, const char *name)
{
    if (!std::isfinite(value))
        throw std::invalid_argument(std::string(name) + " must be finite");
    return value;
}

/// Validate a qubit index. A negative key would never match a circuit qubit,
/// so the setting would be silently ignored.
inline int checked_qubit_(int q)
{
    if (q < 0)
        throw std::invalid_argument("Qubit index must be nonnegative, got " + std::to_string(q));
    return q;
}

/// Validate a distinct, nonnegative qubit pair.
inline void checked_qubit_pair_(int q1, int q2, const char *what)
{
    checked_qubit_(q1);
    checked_qubit_(q2);
    if (q1 == q2)
        throw std::invalid_argument(std::string(what) + " qubits must be distinct");
}

/// Validate the qubit count of a set_all_* setter, which would otherwise
/// silently configure nothing.
inline int checked_qubit_count_(int n)
{
    if (n <= 0)
        throw std::invalid_argument("Qubit count must be positive, got " + std::to_string(n));
    return n;
}

/// Per-qubit Pauli noise parameters.
struct QubitNoise
{
    double px = 0.0; ///< X (bit-flip) error probability
    double py = 0.0; ///< Y (bit-phase-flip) error probability
    double pz = 0.0; ///< Z (phase-flip) error probability

    /// Damping factor a single-qubit Pauli operator acquires from this channel.
    double damping_for(char pauli) const
    {
        switch (toupper(static_cast<unsigned char>(pauli)))
        {
        case 'X':
            return 1.0 - 2.0 * (py + pz);
        case 'Y':
            return 1.0 - 2.0 * (px + pz);
        case 'Z':
            return 1.0 - 2.0 * (px + py);
        case 'I':
            return 1.0;
        default:
            throw std::invalid_argument("Invalid Pauli character in damping factor.");
        }
    }

    double total() const
    {
        return px + py + pz;
    }
};

/// Per-qubit coherent noise parameters (rotation angles in radians).
struct CoherentNoise
{
    double rx = 0.0;   ///< X-axis rotation angle
    double ry = 0.0;   ///< Y-axis rotation angle
    double rz = 0.0;   ///< Z-axis rotation angle
    double diag = 0.0; ///< Rotation angle about the body diagonal (±1, ±1, ±1)/√3
};

/// A single Ornstein-Uhlenbeck (OU) fluctuator band.
struct OUBand
{
    double phi = 0.0;            ///< AR(1) coefficient phi = exp(-theta * gate_time)
    double sigma_eta = 0.0;      ///< Driving noise std dev
    double sigma_stat = 0.0;     ///< Stationary std dev sigma_stat = sigma_eta / sqrt(1 - phi^2)
    double theta = 0.0;          ///< 1 / (alpha * gate_time) for continuous OU integration
    double gate_time = 0.0;      ///< Gate duration in seconds
    bool stationary_init = true; ///< Seed from Gaussian equilibrium N(0, sigma_stat^2) at step 0
    bool inject_after_1q = true; ///< Inject after 1Q gates (default: yes)
    bool inject_after_2q = true; ///< Inject after 2Q gates (default: yes)
};

/// Per-qubit time-correlated (multi-band OU / 1/f) dephasing noise parameters.
struct CorrelatedNoise
{
    std::vector<OUBand> bands;
    bool inject_after_1q = true; ///< Inject after 1Q gates (default: yes)
    bool inject_after_2q = true; ///< Inject after 2Q gates (default: yes)

    // Backward-compatibility accessors for single-band / band 0 callers
    double phi() const
    {
        return bands.empty() ? 0.0 : bands[0].phi;
    }

    double sigma_eta() const
    {
        return bands.empty() ? 0.0 : bands[0].sigma_eta;
    }

    double sigma_stat() const
    {
        return bands.empty() ? 0.0 : bands[0].sigma_stat;
    }

    bool stationary_init() const
    {
        return bands.empty() ? true : bands[0].stationary_init;
    }
};

/// Per-qubit idle channel parameters (for delay / idle periods).
struct IdleNoise
{
    double t1 = 0.0;                 ///< T1 relaxation time in seconds
    double t2 = 0.0;                 ///< T2 dephasing time in seconds
    double excited_population = 0.0; ///< Equilibrium |1> population
    double detuning_hz = 0.0;        ///< Coherent detuning frequency in Hz
};

/// Per-qubit readout error parameters (classical post-measurement channel).
struct ReadoutError
{
    double p_meas1_prep0 = 0.0; ///< P(measure 1 | prepared 0) — false positive
    double p_meas0_prep1 = 0.0; ///< P(measure 0 | prepared 1) — false negative
};

/** A caller-supplied local Kraus channel and the targets it is attached to. */
struct ConfiguredKrausChannel
{
    Types::qubits_vector targets;
    Simulators::QuantumChannel channel;
};

/**
 * Physical T1/T2 thermal relaxation for one gate duration.
 *
 * Both the parameters and the exact channel they generate are kept, so the
 * same configuration can be realized on either backend family:
 *   - exact (density matrix / MPO): the CPTP channel, coherences decay by
 *     exactly exp(-duration/T2);
 *   - sampled (pure state / MPS): the stochastic reset+Z mixture below, which
 *     reproduces the same populations; coherence agrees for T2 <= T1,
 *     otherwise effective T2 is clamped to T1.
 *
 * Deriving both from one set of (duration, T1, T2) is what keeps the two
 * paths physically consistent. Configuring T1 and T2 separately via
 * set_t1()+set_dephasing() cannot do this: a phase-flip probability tuned so
 * that (1-gamma)(1-2p_z) = exp(-t/T2) for the sampled reset model becomes
 * sqrt(1-gamma)(1-2p_z) on the exact amplitude-damping path, which
 * under-dephases by exp(t/2T1) per gate.
 */
struct ThermalRelaxation
{
    double duration = 0.0;           ///< Gate duration in seconds
    double t1 = 0.0;                 ///< T1 in seconds (may be infinite)
    double t2 = 0.0;                 ///< T2 in seconds (may be infinite)
    double excited_population = 0.0; ///< Equilibrium population of |1>

    /// Probability the qubit is reset to |0> during this gate.
    double reset_to_zero_probability() const
    {
        return decay_probability() * (1.0 - excited_population);
    }

    /// Probability the qubit is excited to |1> during this gate.
    double reset_to_one_probability() const
    {
        return decay_probability() * excited_population;
    }

    /**
     * Phase-flip probability applied to the trajectories that did not reset,
     * chosen so the total coherence multiplier is exp(-duration/T2):
     *   (1 - gamma)(1 - 2 p_z) = exp(-duration/T2).
     *
     * This has a solution only when T2 <= T1. For T1 < T2 <= 2*T1 the reset
     * mixture already destroys more coherence than physics allows and no
     * nonnegative p_z can compensate. Sampled execution clamps effective T2
     * to T1 (p_z = 0) and over-dephases (exp(-t/T1) instead of exp(-t/T2)). Aer's
     * thermal_relaxation_error has the same limitation and switches to a Kraus
     * representation there; use a density-matrix or MPO backend, where the
     * exact channel is used instead, if that regime matters.
     */
    double phase_flip_probability() const
    {
        const double survival = 1.0 - decay_probability();
        if (survival <= 0.0)
            return 0.0;
        // Approximate unsupported sampled thermal channels without changing the
        // calibrated parameters or the exact channel stored on the NoiseModel.
        const double effective_t2 = std::min(t2, t1);
        const double coherence = std::isinf(effective_t2) ? 1.0 : std::exp(-duration / effective_t2);
        const double ratio = coherence / survival;
        if (!std::isfinite(ratio) || ratio >= 1.0)
            return 0.0;
        return 0.5 * (1.0 - ratio);
    }

    /// gamma = 1 - exp(-duration/T1), the total probability of a T1 event.
    double decay_probability() const
    {
        return std::isinf(t1) ? 0.0 : -std::expm1(-duration / t1);
    }

    /**
     * True when the sampled reset+Z mixture reproduces the exact channel's
     * coherence decay exp(-duration/T2). False in the T1 < T2 <= 2*T1 window,
     * where the mixture over-dephases and a density-matrix or MPO backend is
     * required, unless the duration is zero: both are then the identity.
     */
    bool sampled_realization_is_exact() const
    {
        if (!(duration > 0.0) || !std::isfinite(t1) || !std::isfinite(t2))
            return true;
        return t2 <= t1 * (1.0 + 1e-12);
    }
};

/**
 * @class NoiseModel
 * @brief Maps qubit indices to noise parameters for realistic device
 * simulation.
 *
 * Supports seven noise categories, all combinable on the same model:
 *   1. **Pauli (incoherent)**: stochastic X/Y/Z gate injection or analytical
 *      damping. Configured via set_depolarizing(), set_dephasing(), etc.
 *   2. **Coherent**: sampled coherent over/under-rotation injection. Configured
 * via set_coherent_depolarizing(), set_coherent_rotation(), etc.
 *   3. **Correlated (time-correlated)**: non-Markovian dephasing via
 *      per-qubit AR(1) processes. Configured via set_correlated_ou(),
 *      set_correlated_ar1(), set_all_correlated_from_power(), etc.
 *   4. **T1 amplitude damping**: exact on DM/MPO, with a legacy reset
 *      approximation on pure-state circuit-rewrite paths.
 *   5. **Spectator-Z crosstalk**: parasitic Rz rotations on neighboring
 *      spectator qubits (not a genuine two-qubit ZZ interaction).
 *   6. **Readout error**: per-qubit classical bit flips attached to
 * measurements by attach_readout_error(), so downstream classical control sees
 * them.
 *   7. **Additional CPTP channels**: phase damping and T1/T2 thermal
 *      relaxation (exact or sampled), plus generalized amplitude damping,
 *      correlated phase flips and caller-supplied Kraus maps. The last three
 *      require a density-matrix/MPO path; thermal with T2 > T1 does too.
 *
 * Use inject_combined_noise() to apply all configured layers in a single pass,
 * or use the individual
 * inject_noise/inject_coherent_noise/inject_correlated_noise functions for
 * specific noise types.
 *
 * Usage:
 *   NoiseModel nm;
 *   nm.set_depolarizing(0, 0.01);              // Pauli: 1% depolarizing
 *   nm.set_coherent_depolarizing(1, 0.01);     // Coherent: same infidelity
 *   nm.set_all_correlated_ou(4, 15.0, 0.5, 100e-9); // Correlated: OU noise
 *   double d = nm.compute_damping("ZZ");       // damping for ⟨ZZ⟩
 * @ingroup noise
 */
class NoiseModel
{
  public:
    // ── Pauli (incoherent) noise setters ──

    /// Set arbitrary Pauli channel on a qubit.
    void set_qubit_noise(int q, double px, double py, double pz)
    {
        checked_qubit_(q);
        checked_pauli_probabilities_(px, py, pz);
        noise_[q] = {px, py, pz};
    }

    /// Symmetric depolarizing: px = py = pz = p/3.
    void set_depolarizing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Depolarizing probability");
        noise_[q] = {p / 3.0, p / 3.0, p / 3.0};
    }

    /// Pure dephasing (Z noise only).
    void set_dephasing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Dephasing probability");
        noise_[q] = {0, 0, p};
    }

    /// Pure bit-flip (X noise only).
    void set_bit_flip(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Bit-flip probability");
        noise_[q] = {p, 0, 0};
    }

    /// Apply uniform depolarizing noise to qubits 0..n-1.
    void set_all_depolarizing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "Depolarizing probability");
        for (int q = 0; q < n; ++q)
            set_depolarizing(q, p);
    }

    /// Apply uniform dephasing noise to qubits 0..n-1.
    void set_all_dephasing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "Dephasing probability");
        for (int q = 0; q < n; ++q)
            set_dephasing(q, p);
    }

    // ── Coherent noise setters ──
    //
    // Each setter replaces only the component it names, so different axes
    // compose: set_coherent_bit_flip then set_coherent_dephasing keeps both.

    /// Set the X, Y and Z coherent rotation angles on a qubit (radians).
    void set_coherent_rotation(int q, double rx, double ry, double rz)
    {
        checked_qubit_(q);
        checked_finite_(rx, "Coherent X rotation angle");
        checked_finite_(ry, "Coherent Y rotation angle");
        checked_finite_(rz, "Coherent Z rotation angle");
        auto &cn = coherent_[q];
        cn.rx = rx;
        cn.ry = ry;
        cn.rz = rz;
    }

    /**
     * Isotropic coherent error calibrated to DEPOLARIZE1(p).
     * Rotates by ε = 2·arcsin(√p) about a body diagonal (±1, ±1, ±1)/√3, with
     * the signs drawn once per qubit per realization. The Pauli twirl of that
     * rotation is exactly DEPOLARIZE1(p): p/3 each of X, Y and Z.
     */
    void set_coherent_depolarizing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Coherent depolarizing probability");
        coherent_[q].diag = (p > 0) ? 2.0 * std::asin(std::sqrt(p)) : 0.0;
    }

    /// Coherent dephasing: Rz rotation with angle from probability.
    void set_coherent_dephasing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Coherent dephasing probability");
        coherent_[q].rz = (p > 0) ? 2.0 * std::asin(std::sqrt(p)) : 0.0;
    }

    /// Coherent bit-flip: Rx rotation with angle from probability.
    void set_coherent_bit_flip(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "Coherent bit-flip probability");
        coherent_[q].rx = (p > 0) ? 2.0 * std::asin(std::sqrt(p)) : 0.0;
    }

    /// Apply uniform coherent depolarizing noise to qubits 0..n-1.
    void set_all_coherent_depolarizing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "Coherent depolarizing probability");
        for (int q = 0; q < n; ++q)
            set_coherent_depolarizing(q, p);
    }

    /// Apply uniform coherent dephasing to qubits 0..n-1.
    void set_all_coherent_dephasing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "Coherent dephasing probability");
        for (int q = 0; q < n; ++q)
            set_coherent_dephasing(q, p);
    }

    /**
     * Set a global isotropic coherent noise strength on qubits 0..n-1.
     * Equivalent to set_all_coherent_depolarizing.
     */
    void set_coherent_strength(int n, double p)
    {
        set_all_coherent_depolarizing(n, p);
    }

    // ── Correlated (time-correlated) noise setters ──

    static OUBand make_ou_band_(double sigma, double alpha, double gate_time, bool stationary_init = true, bool after_1q = true, bool after_2q = true)
    {
        if (!std::isfinite(sigma) || sigma < 0.0)
            throw std::invalid_argument("OU diffusion coefficient must be finite and nonnegative");
        if (!std::isfinite(alpha) || alpha <= 0.0)
            throw std::invalid_argument("OU correlation time (alpha) must be finite and positive");
        if (!std::isfinite(gate_time) || gate_time <= 0.0)
            throw std::invalid_argument("OU gate time must be finite and positive");
        double theta = 1.0 / (alpha * gate_time);
        double phi = std::exp(-theta * gate_time);
        double sigma_stat_sq = sigma * sigma / (2.0 * theta); // stationary variance
        double sigma_eta_sq = sigma_stat_sq * (1.0 - phi * phi);
        double sigma_eta = std::sqrt(std::max(sigma_eta_sq, 0.0));
        double sigma_stat = std::sqrt(std::max(sigma_stat_sq, 0.0));
        return OUBand{phi, sigma_eta, sigma_stat, theta, gate_time, stationary_init, after_1q, after_2q};
    }

    /**
     * Set single-band AR(1) correlated noise on a qubit.
     *
     * @param q Qubit index.
     * @param phi AR(1) autoregressive coefficient.
     * @param sigma_eta Driving noise standard deviation.
     * @param after_1q If true (default), inject after 1Q gates too.
     * @param after_2q If true (default), inject after 2Q gates too.
     * @param stationary_init If true (default), sample step 0 from stationary
     * distribution.
     */
    void set_correlated_ar1(int q, double phi, double sigma_eta, bool after_1q = true, bool after_2q = true, bool stationary_init = true)
    {
        checked_qubit_(q);
        // Same constraint as the JSON API: only |phi| < 1 is stationary.
        if (!std::isfinite(phi) || std::abs(phi) >= 1.0)
            throw std::invalid_argument("AR(1) coefficient phi must be finite with abs(phi) < 1");
        if (!std::isfinite(sigma_eta) || sigma_eta < 0.0)
            throw std::invalid_argument("AR(1) sigma_eta must be finite and nonnegative");
        double one_minus_phi2 = 1.0 - phi * phi;
        double sigma_stat = (one_minus_phi2 > 1e-15) ? sigma_eta / std::sqrt(one_minus_phi2) : sigma_eta;
        double theta = (phi > 0.0 && phi < 1.0) ? -std::log(phi) : 1.0;
        OUBand band{phi, sigma_eta, sigma_stat, theta, 1.0, stationary_init, after_1q, after_2q};
        correlated_[q] = CorrelatedNoise{{band}, after_1q, after_2q};
    }

    /**
     * Set correlated noise from Ornstein-Uhlenbeck parameters.
     * OU: dX = -θ·X·dt + σ·dW, discretized as AR(1).
     *   θ = 1/(α · gate_time)
     *   Ω = exp(-θ · gate_time)
     *   σ_η² = (σ²/2θ)(1 - Ω²)
     *
     * Clears any existing bands for qubit q and adds a single OUBand.
     *
     * @param q Qubit index.
     * @param sigma OU diffusion coefficient (noise strength).
     * @param alpha Correlation time in gate-time units (τ/t_g).
     * @param gate_time Gate duration in seconds.
     * @param after_1q If true (default), inject after 1Q gates too.
     * @param after_2q If true (default), inject after 2Q gates too.
     * @param stationary_init If true (default), sample step 0 from stationary
     * distribution.
     */
    void set_correlated_ou(int q, double sigma, double alpha, double gate_time, bool after_1q = true, bool after_2q = true, bool stationary_init = true)
    {
        checked_qubit_(q);
        OUBand band = make_ou_band_(sigma, alpha, gate_time, stationary_init, after_1q, after_2q);
        correlated_[q] = CorrelatedNoise{{band}, after_1q, after_2q};
    }

    /**
     * Append an OU fluctuator band to a qubit's band list, keeping the bands
     * already set on it.
     */
    void set_correlated_ou_band(int q, double sigma, double alpha, double gate_time, bool after_1q = true, bool after_2q = true, bool stationary_init = true)
    {
        checked_qubit_(q);
        OUBand band = make_ou_band_(sigma, alpha, gate_time, stationary_init, after_1q, after_2q);
        auto it = correlated_.find(q);
        if (it == correlated_.end())
        {
            correlated_[q] = CorrelatedNoise{{band}, after_1q, after_2q};
        }
        else
        {
            it->second.bands.push_back(band);
            it->second.inject_after_1q = it->second.inject_after_1q || after_1q;
            it->second.inject_after_2q = it->second.inject_after_2q || after_2q;
        }
    }

    /**
     * Batch multi-OU setter: clears existing bands and populates from a list of
     * (sigma, alpha) pairs.
     */
    void set_multi_correlated_ou(int q, const std::vector<std::pair<double, double>> &bands, double gate_time, bool after_1q = true, bool after_2q = true,
                                 bool stationary_init = true)
    {
        checked_qubit_(q);
        // An empty band list would mark the qubit as correlated yet inject
        // nothing, and would skip the gate_time check in make_ou_band_.
        if (bands.empty())
            throw std::invalid_argument("OU bands must not be empty");
        std::vector<OUBand> ou_bands;
        ou_bands.reserve(bands.size());
        for (const auto &[sigma, alpha] : bands)
        {
            ou_bands.push_back(make_ou_band_(sigma, alpha, gate_time, stationary_init, after_1q, after_2q));
        }
        correlated_[q] = CorrelatedNoise{std::move(ou_bands), after_1q, after_2q};
    }

    /**
     * Uniform multi-OU setter across qubits 0..n-1.
     */
    void set_all_multi_correlated_ou(int n, const std::vector<std::pair<double, double>> &bands, double gate_time, bool after_1q = true, bool after_2q = true,
                                     bool stationary_init = true)
    {
        if (n <= 0)
            throw std::invalid_argument("Correlated-noise qubit count must be positive");
        for (int q = 0; q < n; ++q)
        {
            set_multi_correlated_ou(q, bands, gate_time, after_1q, after_2q, stationary_init);
        }
    }

    /// Set identical single-band OU correlated noise on qubits [0, n).
    void set_all_correlated_ou(int n, double sigma, double alpha, double gate_time, bool after_1q = true, bool after_2q = true, bool stationary_init = true)
    {
        checked_qubit_count_(n);
        make_ou_band_(sigma, alpha, gate_time); // validate before configuring any qubit
        for (int q = 0; q < n; ++q)
            set_correlated_ou(q, sigma, alpha, gate_time, after_1q, after_2q, stationary_init);
    }

    /**
     * Synthesize 1/f noise spectrum by logarithmically spacing num_bands
     * fluctuator corner frequencies between f_min and f_max with equal power
     * allocation per decade.
     */
    void set_1_over_f_noise(int q, double total_power, double f_min, double f_max, int num_bands, double gate_time, bool after_1q = true, bool after_2q = true,
                            bool stationary_init = true)
    {
        if (num_bands <= 0)
            throw std::invalid_argument("Number of bands must be positive");
        if (!std::isfinite(total_power) || total_power < 0.0)
            throw std::invalid_argument("Total power must be finite and nonnegative");
        if (!std::isfinite(f_min) || f_min <= 0.0)
            throw std::invalid_argument("f_min must be finite and positive");
        if (!std::isfinite(f_max) || f_max <= f_min)
            throw std::invalid_argument("f_max must be greater than f_min");
        if (!std::isfinite(gate_time) || gate_time <= 0.0)
            throw std::invalid_argument("gate_time must be finite and positive");

        std::vector<std::pair<double, double>> bands;
        bands.reserve(num_bands);
        double power_per_band = total_power / num_bands;
        for (int b = 0; b < num_bands; ++b)
        {
            double f_b = (num_bands == 1) ? std::sqrt(f_min * f_max) : f_min * std::pow(f_max / f_min, static_cast<double>(b) / (num_bands - 1.0));
            double alpha_b = 1.0 / (2.0 * M_PI * f_b * gate_time);
            double sigma_b = std::sqrt(power_per_band / (M_PI * alpha_b * gate_time));
            bands.emplace_back(sigma_b, alpha_b);
        }
        set_multi_correlated_ou(q, bands, gate_time, after_1q, after_2q, stationary_init);
    }

    /**
     * Set correlated noise from total noise power.
     * P_tot = N·σ²·π·α·t_g  →  σ = sqrt(P_tot / (N·π·α·t_g))
     *
     * NOTE ON THE CONVENTION: P_tot here is N·∫S(ω)dω with ω in rad/s, i.e.
     * 2π times the summed stationary variance of the N AR(1) processes (each
     * process has variance σ²·α·t_g/2). If you want to specify the total
     * variance directly, use set_all_correlated_ou() with
     * σ = sqrt(2·Var_tot / (N·α·t_g)) instead.
     *
     * @param n Number of qubits (must be positive).
     * @param power Total noise power P_tot.
     * @param alpha Correlation time in gate-time units.
     * @param gate_time Gate duration.
     * @param after_1q If true (default), inject after 1Q gates too.
     */
    void set_all_correlated_from_power(int n, double power, double alpha, double gate_time, bool after_1q = true, bool after_2q = true)
    {
        if (n <= 0)
            throw std::invalid_argument("Correlated-noise qubit count must be positive");
        if (!std::isfinite(power) || power < 0.0)
            throw std::invalid_argument("Total noise power must be finite and nonnegative");
        if (!std::isfinite(alpha) || alpha <= 0.0)
            throw std::invalid_argument("OU correlation time (alpha) must be finite and positive");
        if (!std::isfinite(gate_time) || gate_time <= 0.0)
            throw std::invalid_argument("OU gate time must be finite and positive");
        double sigma = std::sqrt(power / (n * M_PI * alpha * gate_time));
        set_all_correlated_ou(n, sigma, alpha, gate_time, after_1q, after_2q);
    }

    /// Get correlated noise for a qubit (nullptr if not set).
    const CorrelatedNoise *get_correlated(int q) const
    {
        auto it = correlated_.find(q);
        return (it != correlated_.end()) ? &it->second : nullptr;
    }

    bool has_correlated() const
    {
        return !correlated_.empty();
    }

    // ── Idle noise setters ──

    /**
     * Set idle dephasing, relaxation, and detuning for delay instructions on a
     * qubit.
     *
     * @param q Qubit index.
     * @param t1 T1 relaxation time in seconds (may be infinity).
     * @param t2 T2 dephasing time in seconds (may be infinity, must satisfy T2 <=
     * 2*T1).
     * @param excited_population Equilibrium population of |1> state (default:
     * 0.0).
     * @param detuning_hz Coherent detuning frequency in Hz (default: 0.0).
     */
    void set_idle_noise(int q, double t1, double t2, double excited_population = 0.0, double detuning_hz = 0.0)
    {
        checked_qubit_(q);
        checked_time_constant_(t1, "Idle T1");
        checked_time_constant_(t2, "Idle T2");
        checked_probability_(excited_population, "Idle excited population");
        if (std::isfinite(t1) && std::isfinite(t2) && t2 > 2.0 * t1 * (1.0 + 1e-12))
            throw std::invalid_argument("T2 must satisfy T2 <= 2*T1 for idle noise");
        if (!std::isfinite(detuning_hz))
            throw std::invalid_argument("Idle detuning_hz must be finite");
        idle_noise_[q] = IdleNoise{t1, t2, excited_population, detuning_hz};
    }

    /// Get idle noise for a qubit (nullptr if not set).
    const IdleNoise *get_idle_noise(int q) const
    {
        auto it = idle_noise_.find(q);
        return (it != idle_noise_.end()) ? &it->second : nullptr;
    }

    bool has_idle_noise() const
    {
        return !idle_noise_.empty();
    }

    // ── Analytical damping ──

    /**
     * Multiplicative damping factor for a Pauli string observable from ONE
     * application of the configured Pauli channels:
     *   ⟨P⟩ = compute_damping(P) × ⟨P⟩_ideal
     *
     * Exact only when the channel acts once, immediately before measurement.
     * For a circuit with noise after every gate this underestimates the noise
     * (see the "Analytical damping" section in the file header): the factor
     * neither compounds with depth nor accounts for the fact that Pauli
     * channels do not commute through non-Clifford gates. Only the "all gates"
     * Pauli layer is included -- T1, thermal, coherent, correlated, gate-type
     * specific and two-qubit layers do not contribute to this factor at all.
     */
    double compute_damping(const std::string &pauli) const
    {
        Simulators::ValidatePauliString(pauli);
        double d = 1.0;
        for (size_t q = 0; q < pauli.size(); ++q)
        {
            auto it = noise_.find(static_cast<int>(q));
            if (it != noise_.end())
                d *= it->second.damping_for(pauli[q]);
        }
        return d;
    }

    // ── Accessors ──

    /// Get Pauli noise for a specific qubit (nullptr if none set).
    const QubitNoise *get(int q) const
    {
        auto it = noise_.find(q);
        return (it != noise_.end()) ? &it->second : nullptr;
    }

    /// Get coherent noise for a specific qubit (nullptr if none set).
    const CoherentNoise *get_coherent(int q) const
    {
        auto it = coherent_.find(q);
        return (it != coherent_.end()) ? &it->second : nullptr;
    }

    bool empty() const
    {
        return noise_.empty();
    }

    bool coherent_empty() const
    {
        return coherent_.empty();
    }

    bool has_coherent() const
    {
        return !coherent_.empty();
    }

    // ── T1 amplitude damping setters ──

    /**
     * Set per-gate T1 decay probability on a qubit (applied after ALL gates).
     *
     * On density-matrix/MPO backends this becomes the exact amplitude-damping
     * channel. On pure-state backends it becomes a Reset applied with
     * probability gamma, which reproduces the populations but damps coherences
     * by (1-gamma) instead of the correct sqrt(1-gamma) -- an error of order
     * gamma/2, i.e. FIRST order, not a small correction.
     *
     * Because of that, T1 alone is not enough to make the two backend families
     * agree on T2. Prefer set_thermal_relaxation(), which specifies T1 and T2
     * together and is consistent on both paths.
     */
    void set_t1(int q, double gamma)
    {
        checked_qubit_(q);
        checked_probability_(gamma, "T1 decay probability");
        check_t1_update_(q, gamma, false);
        t1_[q] = gamma;
    }

    /// Set uniform T1 decay probability on qubits 0..n-1.
    void set_all_t1(int n, double gamma)
    {
        checked_qubit_count_(n);
        checked_probability_(gamma, "T1 decay probability");
        for (int q = 0; q < n; ++q)
            check_t1_update_(q, gamma, false);
        for (int q = 0; q < n; ++q)
            t1_[q] = gamma;
    }

    /**
     * Set T1 from physical time constants.
     * gamma = 1 - exp(-gate_time / t1_time)
     */
    void set_t1_from_time(int q, double gate_time_s, double t1_time_s)
    {
        checked_qubit_(q);
        checked_duration_(gate_time_s, "T1 gate time");
        checked_time_constant_(t1_time_s, "T1");
        set_t1(q, std::isinf(t1_time_s) ? 0.0 : -std::expm1(-gate_time_s / t1_time_s));
    }

    /// Get T1 decay probability for a qubit (0 if not set).
    double get_t1(int q) const
    {
        auto it = t1_.find(q);
        return (it != t1_.end()) ? it->second : 0.0;
    }

    bool has_t1() const
    {
        return !t1_.empty() || !t1_2q_.empty();
    }

    // ── Dephasing / thermal relaxation (consistent on both backends) ──

    /**
     * Phase damping with coherence multiplier sqrt(1-gamma).
     *
     * Phase damping and the stochastic phase flip are THE SAME channel: both
     * leave populations alone and multiply coherences by a constant, so
     * sqrt(1-gamma) = 1 - 2p. The equivalent flip probability is stored so the
     * sampled backends can realize this channel exactly rather than reject it.
     */
    void set_phase_damping(int q, double gamma)
    {
        checked_qubit_(q);
        checked_probability_(gamma, "Phase-damping probability");
        phase_damping_.insert_or_assign(q, Simulators::QuantumChannel::PhaseDamping(gamma));
        // sqrt(1 - gamma) = 1 - 2p  =>  p = (1 - sqrt(1 - gamma)) / 2
        phase_damping_flip_probability_.insert_or_assign(q, 0.5 * (1.0 - std::sqrt(std::max(0.0, 1.0 - gamma))));
    }

    /** Pure phase damping with coherence exp(-gate_time/T_phi). */
    void set_phase_damping_from_time(int q, double gate_time_s, double t_phi_s)
    {
        checked_qubit_(q);
        checked_duration_(gate_time_s, "Phase-damping gate time");
        checked_time_constant_(t_phi_s, "T_phi");
        const double gamma = std::isinf(t_phi_s) ? 0.0 : -std::expm1(-2.0 * gate_time_s / t_phi_s);
        set_phase_damping(q, gamma);
    }

    /** Finite-temperature amplitude damping after every gate on a qubit. */
    void set_generalized_amplitude_damping(int q, double gamma, double excited_population)
    {
        checked_qubit_(q);
        generalized_amplitude_damping_.insert_or_assign(q, Simulators::QuantumChannel::GeneralizedAmplitudeDamping(gamma, excited_population));
    }

    /**
     * Hardware-style T1/T2 thermal relaxation after every gate on a qubit.
     *
     * This is the preferred way to specify decoherence: because T1 and T2 are
     * given together, both backend families can be driven from one physical
     * description and agree on the resulting coherence decay exp(-t/T2).
     * Specifying set_t1() and set_dephasing() separately cannot achieve that
     * (see the ThermalRelaxation struct docs).
     *
     * The physical constraint T2 <= 2*T1 is enforced by QuantumChannel.
     */
    void set_thermal_relaxation(int q, double gate_time_s, double t1_s, double t2_s, double excited_population = 0.0)
    {
        checked_qubit_(q);
        // Constructing the channel validates duration, T1, T2, T2 <= 2*T1 and
        // complete positivity, so an invalid configuration is rejected here
        // rather than at injection time, on either backend.
        auto channel = Simulators::QuantumChannel::ThermalRelaxation(gate_time_s, t1_s, t2_s, excited_population);
        check_t1_thermal_stack_(q, get_t1(q), get_t1_2q(q), true, true);
        thermal_relaxation_.insert_or_assign(q, std::move(channel));
        thermal_relaxation_params_.insert_or_assign(q, ThermalRelaxation{gate_time_s, t1_s, t2_s, excited_population});
    }

    /**
     * Thermal relaxation applied only after multi-qubit (two or more qubit)
     * gates. When set, those gates use this instead of the "all gates"
     * relaxation -- the usual case, since 2Q gates are longer than 1Q gates.
     */
    void set_thermal_relaxation_2q(int q, double gate_time_s, double t1_s, double t2_s, double excited_population = 0.0)
    {
        checked_qubit_(q);
        auto channel = Simulators::QuantumChannel::ThermalRelaxation(gate_time_s, t1_s, t2_s, excited_population);
        check_t1_thermal_stack_(q, get_t1(q), get_t1_2q(q), get_thermal_relaxation(q) != nullptr, true);
        thermal_relaxation_2q_.insert_or_assign(q, std::move(channel));
        thermal_relaxation_params_2q_.insert_or_assign(q, ThermalRelaxation{gate_time_s, t1_s, t2_s, excited_population});
    }

    const Simulators::QuantumChannel *get_phase_damping(int q) const
    {
        const auto it = phase_damping_.find(q);
        return it == phase_damping_.end() ? nullptr : &it->second;
    }

    /// Phase-flip probability equivalent to the configured phase damping.
    double get_phase_damping_flip_probability(int q) const
    {
        const auto it = phase_damping_flip_probability_.find(q);
        return it == phase_damping_flip_probability_.end() ? 0.0 : it->second;
    }

    const Simulators::QuantumChannel *get_generalized_amplitude_damping(int q) const
    {
        const auto it = generalized_amplitude_damping_.find(q);
        return it == generalized_amplitude_damping_.end() ? nullptr : &it->second;
    }

    const Simulators::QuantumChannel *get_thermal_relaxation(int q) const
    {
        const auto it = thermal_relaxation_.find(q);
        return it == thermal_relaxation_.end() ? nullptr : &it->second;
    }

    /// Thermal-relaxation channel for a gate type (2Q override, else all-gates).
    const Simulators::QuantumChannel *get_thermal_relaxation_for_gate(int q, bool is_2q) const
    {
        if (is_2q)
        {
            const auto it = thermal_relaxation_2q_.find(q);
            if (it != thermal_relaxation_2q_.end())
                return &it->second;
        }
        return get_thermal_relaxation(q);
    }

    /// Thermal-relaxation parameters for a gate type (2Q override, else all).
    const ThermalRelaxation *get_thermal_relaxation_params(int q, bool is_2q) const
    {
        if (is_2q)
        {
            const auto it = thermal_relaxation_params_2q_.find(q);
            if (it != thermal_relaxation_params_2q_.end())
                return &it->second;
        }
        const auto it = thermal_relaxation_params_.find(q);
        return it == thermal_relaxation_params_.end() ? nullptr : &it->second;
    }

    bool has_thermal_relaxation() const
    {
        return !thermal_relaxation_.empty() || !thermal_relaxation_2q_.empty();
    }

    // ── T1 gate-type-specific overrides ──

    /// Set T1 decay probability applied only after multi-qubit (two or more
    /// qubit) gates. When set, those gates use this gamma instead of the "all
    /// gates" value.
    void set_t1_2q(int q, double gamma)
    {
        checked_qubit_(q);
        checked_probability_(gamma, "2Q T1 decay probability");
        check_t1_update_(q, gamma, true);
        t1_2q_[q] = gamma;
    }

    /// Set T1 for 2Q gates from physical time constants.
    void set_t1_2q_from_time(int q, double gate_time_s, double t1_time_s)
    {
        checked_qubit_(q);
        checked_duration_(gate_time_s, "2Q T1 gate time");
        checked_time_constant_(t1_time_s, "T1");
        set_t1_2q(q, std::isinf(t1_time_s) ? 0.0 : -std::expm1(-gate_time_s / t1_time_s));
    }

    /// Get T1 decay probability for 2Q gates (falls back to get_t1 if not set).
    double get_t1_2q(int q) const
    {
        auto it = t1_2q_.find(q);
        if (it != t1_2q_.end())
            return it->second;
        return get_t1(q); // fallback to "all gates" T1
    }

    /// Get gate-type-aware T1: returns t1_2q if is_2q and set, else t1.
    double get_t1_for_gate(int q, bool is_2q) const
    {
        if (is_2q)
            return get_t1_2q(q);
        return get_t1(q);
    }

    // ── Crosstalk setters ──

    /**
     * Set spectator-Z crosstalk coupling between two qubits.
     * After a gate on q1, an Rz(strength) rotation is applied on q2
     * (and vice versa). Symmetric by default.
     */
    void set_crosstalk(int q1, int q2, double strength)
    {
        // A gate on a qubit never rotates itself as its own spectator, so
        // self-crosstalk would be silently ignored.
        checked_qubit_pair_(q1, q2, "Crosstalk");
        checked_finite_(strength, "Crosstalk strength");
        crosstalk_[q1][q2] = strength;
        crosstalk_[q2][q1] = strength;
    }

    /// Get crosstalk neighbor map for a qubit (nullptr if none).
    const std::unordered_map<int, double> *get_crosstalk_neighbors(int q) const
    {
        auto it = crosstalk_.find(q);
        return (it != crosstalk_.end()) ? &it->second : nullptr;
    }

    bool has_crosstalk() const
    {
        return !crosstalk_.empty();
    }

    // ── Readout error setters ──

    /**
     * Set asymmetric readout error on a qubit.
     * @param q Qubit index.
     * @param p_meas1_prep0 P(measure 1 | state was 0) — false positive.
     * @param p_meas0_prep1 P(measure 0 | state was 1) — false negative.
     */
    void set_readout_error(int q, double p_meas1_prep0, double p_meas0_prep1)
    {
        checked_qubit_(q);
        checked_probability_(p_meas1_prep0, "P(measure 1 | prepared 0)");
        checked_probability_(p_meas0_prep1, "P(measure 0 | prepared 1)");
        readout_[q] = {p_meas1_prep0, p_meas0_prep1};
    }

    /// Symmetric readout error: both directions use the same rate.
    void set_readout_error_symmetric(int q, double p_error)
    {
        checked_qubit_(q);
        checked_probability_(p_error, "Readout error probability");
        readout_[q] = {p_error, p_error};
    }

    /// Apply uniform symmetric readout error to qubits 0..n-1.
    void set_all_readout_error(int n, double p_error)
    {
        checked_qubit_count_(n);
        checked_probability_(p_error, "Readout error probability");
        for (int q = 0; q < n; ++q)
            readout_[q] = {p_error, p_error};
    }

    /// Get readout error for a qubit (nullptr if not set).
    const ReadoutError *get_readout_error(int q) const
    {
        auto it = readout_.find(q);
        return (it != readout_.end()) ? &it->second : nullptr;
    }

    bool has_readout_error() const
    {
        return !readout_.empty();
    }

    // ── Two-qubit depolarizing setters ──

    /**
     * Set two-qubit depolarizing channel applied after every two-qubit gate on
     * (q1, q2).
     * Channel: Λ(ρ) = (1-p)ρ + p/15 · Σ_{P∈{I,X,Y,Z}⊗2 \ {II}} PρP†,
     * i.e. Stim's DEPOLARIZE2(p). Contrast set_2q_gate_depolarizing, which
     * applies an independent single-qubit channel to each qubit.
     * Stored symmetrically: set_2q_depolarizing(a,b,p) ==
     * set_2q_depolarizing(b,a,p).
     */
    void set_2q_depolarizing(int q1, int q2, double p)
    {
        checked_qubit_pair_(q1, q2, "Two-qubit depolarizing");
        checked_probability_(p, "Two-qubit depolarizing probability");
        depol_2q_[q1][q2] = p;
        depol_2q_[q2][q1] = p;
    }

    /// Get two-qubit depolarizing probability for a qubit pair (0 if not set).
    double get_2q_depolarizing(int q1, int q2) const
    {
        auto it = depol_2q_.find(q1);
        if (it == depol_2q_.end())
            return 0.0;
        auto jt = it->second.find(q2);
        return (jt != it->second.end()) ? jt->second : 0.0;
    }

    bool has_2q_depolarizing(int q1, int q2) const
    {
        return get_2q_depolarizing(q1, q2) > 0.0;
    }

    bool has_any_2q_depolarizing() const
    {
        return !depol_2q_.empty();
    }

    /**
     * Correlated phase flip after a two-qubit gate on the configured pair.
     * correlation=0 gives independent phase flips; correlation=1 gives II/ZZ.
     */
    void set_correlated_phase_flip(int q1, int q2, double probability, double correlation = 1.0)
    {
        checked_qubit_pair_(q1, q2, "Correlated phase-flip");
        const auto channel = Simulators::QuantumChannel::CorrelatedPhaseFlip(probability, correlation);
        correlated_phase_flip_[q1].insert_or_assign(q2, channel);
        correlated_phase_flip_[q2].insert_or_assign(q1, channel);
    }

    const Simulators::QuantumChannel *get_correlated_phase_flip(int q1, int q2) const
    {
        const auto first = correlated_phase_flip_.find(q1);
        if (first == correlated_phase_flip_.end())
            return nullptr;
        const auto second = first->second.find(q2);
        return second == first->second.end() ? nullptr : &second->second;
    }

    /**
     * Attach an arbitrary one- or two-qubit CPTP channel after gates acting on
     * the same target set. Reconfiguring an identical ordered target list
     * replaces the previous custom channel.
     */
    void set_kraus_channel(const Types::qubits_vector &targets, const Simulators::QuantumChannel::KrausOperators &kraus_operators)
    {
        if (targets.empty() || targets.size() > 2)
            throw std::invalid_argument("NoiseModel Kraus channels support one or two targets");
        if (targets.size() == 2 && targets[0] == targets[1])
            throw std::invalid_argument("NoiseModel Kraus-channel targets must be distinct");
        Simulators::QuantumChannel channel(kraus_operators);
        if (channel.GetNumberOfQubits() != targets.size())
            throw std::invalid_argument("Kraus dimensions do not match the configured targets");
        for (ConfiguredKrausChannel &configured : kraus_channels_)
        {
            if (configured.targets == targets)
            {
                configured.channel = std::move(channel);
                return;
            }
        }
        kraus_channels_.push_back({targets, std::move(channel)});
    }

    const std::vector<ConfiguredKrausChannel> &get_kraus_channels() const
    {
        return kraus_channels_;
    }

    /**
     * True if a configured channel can only be realized on an exact
     * (density-matrix / MPO) backend.
     *
     * Phase damping and thermal relaxation are deliberately NOT in this set:
     * both have an exact or well-defined stochastic realization that the
     * sampled backends use, so they no longer force an exact backend.
     *   - phase damping IS the phase-flip channel (sqrt(1-gamma) = 1-2p);
     *   - thermal relaxation maps to the reset+Z mixture, exact for T2 <= T1
     *     (T2 > T1 is reported by requires_exact_quantum_channels() instead).
     * Generalized amplitude damping, correlated phase flips and caller-supplied
     * Kraus maps have no such realization and still require an exact backend.
     */
    bool has_additional_quantum_channels() const
    {
        return !generalized_amplitude_damping_.empty() || !correlated_phase_flip_.empty() || !kraus_channels_.empty();
    }

    /**
     * Sorted unique qubits with thermal relaxation in T1 < T2 <= 2*T1,
     * where the sampled reset+Z mixture over-dephases. Density-matrix or MPO
     * execution is required for faithful evolution in that regime.
     * Sampled execution instead approximates it with effective T2 = T1.
     */
    std::vector<int> thermal_approximation_qubits() const
    {
        std::vector<int> qubits;
        for (const auto &entry : thermal_relaxation_params_)
            if (!entry.second.sampled_realization_is_exact())
                qubits.push_back(entry.first);
        for (const auto &entry : thermal_relaxation_params_2q_)
            if (!entry.second.sampled_realization_is_exact())
                qubits.push_back(entry.first);
        for (const auto &entry : idle_noise_)
        {
            if (std::isfinite(entry.second.t1) && std::isfinite(entry.second.t2) && entry.second.t2 > entry.second.t1 * (1.0 + 1e-12))
                qubits.push_back(entry.first);
        }
        std::sort(qubits.begin(), qubits.end());
        qubits.erase(std::unique(qubits.begin(), qubits.end()), qubits.end());
        return qubits;
    }

    /**
     * True if sampled (pure-state) injection realizes configured noise as
     * resets drawn once per noise realization: legacy T1, and thermal or idle
     * relaxation with a finite T1. Shots that share a realization then share
     * the reset, which no Pauli-frame draw reproduces. Relaxation with an
     * infinite T1 never resets: it draws only the phase flip a frame draws.
     * has_sampled_resets_on() counts only relaxation a circuit can draw.
     */
    bool has_sampled_resets() const
    {
        if (has_t1())
            return true;
        for (const auto *params : {&thermal_relaxation_params_, &thermal_relaxation_params_2q_})
            for (const auto &entry : *params)
                if (entry.second.decay_probability() > 0.0)
                    return true;
        for (const auto &entry : idle_noise_)
            if (!std::isinf(entry.second.t1))
                return true;
        return false;
    }

    /**
     * has_sampled_resets() for one circuit: true if sampled injection of it
     * can draw a reset. That takes a gate on a qubit whose T1 or thermal
     * decay probability for the gate's type is nonzero, or a positive delay
     * on a qubit with a finite idle T1; noise on qubits the circuit never
     * gates or delays, and zero-probability T1, never resets.
     */
    bool has_sampled_resets_on(const Circuits::Circuit<double> &circuit) const
    {
        return any_relaxation_site_(
            circuit,
            [this](int q, bool multi) {
                const auto *params = get_thermal_relaxation_params(q, multi);
                return get_t1_for_gate(q, multi) > 0.0 || (params && params->decay_probability() > 0.0);
            },
            [this](int q, double duration) {
                const auto *idle = get_idle_noise(q);
                return idle && ThermalRelaxation{duration, idle->t1, idle->t2, idle->excited_population}.decay_probability() > 0.0;
            });
    }

    /** has_thermal_in_sampled_overdephasing_regime() for the relaxation one circuit draws. */
    bool has_thermal_in_sampled_overdephasing_regime_on(const Circuits::Circuit<double> &circuit) const
    {
        return any_relaxation_site_(
            circuit, [this](int q, bool multi) { return clamps_after_gate_(q, multi); },
            [this](int q, double duration) { return clamps_on_delay_(q, duration); });
    }

    /**
     * thermal_approximation_qubits() for the relaxation one circuit draws: the
     * qubits where sampled execution of it clamps T2 to T1, in increasing
     * order. Empty when the circuit never gates or delays such a qubit.
     */
    std::vector<int> thermal_approximation_qubits_on(const Circuits::Circuit<double> &circuit) const
    {
        std::vector<int> qubits;
        any_relaxation_site_(
            circuit,
            [&](int q, bool multi) {
                if (clamps_after_gate_(q, multi))
                    qubits.push_back(q);
                return false;
            },
            [&](int q, double duration) {
                if (clamps_on_delay_(q, duration))
                    qubits.push_back(q);
                return false;
            });
        std::sort(qubits.begin(), qubits.end());
        qubits.erase(std::unique(qubits.begin(), qubits.end()), qubits.end());
        return qubits;
    }

    /** True if any thermal layer requires the sampled T2 approximation. */
    bool has_thermal_in_sampled_overdephasing_regime() const
    {
        for (const auto &entry : thermal_relaxation_params_)
            if (!entry.second.sampled_realization_is_exact())
                return true;
        for (const auto &entry : thermal_relaxation_params_2q_)
            if (!entry.second.sampled_realization_is_exact())
                return true;
        for (const auto &entry : idle_noise_)
        {
            if (std::isfinite(entry.second.t1) && std::isfinite(entry.second.t2) && entry.second.t2 > entry.second.t1 * (1.0 + 1e-12))
            {
                return true;
            }
        }
        return false;
    }

    /**
     * True if sampled (circuit-rewrite) injection cannot faithfully realize the
     * model: exact-only Kraus maps, or thermal relaxation approximated when T2 >
     * T1.
     */
    bool requires_exact_quantum_channels() const
    {
        return has_additional_quantum_channels() || has_thermal_in_sampled_overdephasing_regime();
    }

    /**
     * True if every channel that exact injection applies is diagonal in the
     * Pauli basis: Pauli and depolarizing channels, dephasing, phase damping
     * and correlated phase flips. Such a channel only scales a propagated
     * Pauli term. Relaxation towards a state (T1, thermal or idle relaxation
     * with a finite T1, generalized amplitude damping) is not diagonal: it
     * also sends Z to the identity, which adds terms. Caller-supplied Kraus
     * maps are counted as not diagonal.
     *
     * Relaxation is judged by the channel it applies, not by its kind: a
     * zero T1 probability is the identity, and thermal or idle relaxation
     * towards equal populations (excited_population 0.5) is unital, so it
     * only scales. exact_channels_are_pauli_diagonal_on() counts only the
     * relaxation one circuit draws.
     */
    bool exact_channels_are_pauli_diagonal() const
    {
        if (!generalized_amplitude_damping_.empty() || !kraus_channels_.empty())
            return false;
        for (const auto *rates : {&t1_, &t1_2q_})
            for (const auto &entry : *rates)
                if (entry.second != 0.0)
                    return false;
        for (const auto *params : {&thermal_relaxation_params_, &thermal_relaxation_params_2q_})
            for (const auto &entry : *params)
                if (sends_z_to_identity_(entry.second))
                    return false;
        for (const auto &entry : idle_noise_)
            if (!std::isinf(entry.second.t1) && entry.second.excited_population != 0.5)
                return false;
        return true;
    }

    /**
     * exact_channels_are_pauli_diagonal() for one circuit: true if the
     * channels exact injection adds to it are all diagonal in the Pauli
     * basis. Relaxation on qubits the circuit never gates, and idle
     * relaxation without a positive delay, adds nothing.
     */
    bool exact_channels_are_pauli_diagonal_on(const Circuits::Circuit<double> &circuit) const
    {
        if (!generalized_amplitude_damping_.empty() || !kraus_channels_.empty())
            return false;
        return !any_relaxation_site_(
            circuit,
            [this](int q, bool multi) {
                const auto *params = get_thermal_relaxation_params(q, multi);
                return get_t1_for_gate(q, multi) != 0.0 || (params && sends_z_to_identity_(*params));
            },
            [this](int q, double duration) {
                const auto *idle = get_idle_noise(q);
                return idle && sends_z_to_identity_(ThermalRelaxation{duration, idle->t1, idle->t2, idle->excited_population});
            });
    }

    /**
     * True iff compute_damping() captures every layer that affects Pauli
     * expectations. Readout is ignored (it is a classical post-measurement
     * channel). Thermal, T1, gate-type Pauli, 2Q depolarizing, phase damping,
     * coherent, correlated, idle, and crosstalk layers all make this false — use
     * Monte Carlo or an exact density-matrix/MPO execution instead.
     */
    bool compute_damping_covers_model() const
    {
        return noise_1q_.empty() && noise_2q_.empty() && depol_2q_.empty() && t1_.empty() && t1_2q_.empty() && !has_thermal_relaxation() &&
               phase_damping_.empty() && coherent_.empty() && correlated_.empty() && idle_noise_.empty() && crosstalk_.empty() &&
               !has_additional_quantum_channels();
    }

    /**
     * T1 amplitude damping and T1/T2 thermal relaxation both implement T1
     * decay. Applying them on the same qubit and gate type double-counts it.
     * Called from the setters and from the injectors.
     */
    void EnsureNoT1ThermalStack() const
    {
        std::unordered_set<int> qubits;
        for (const auto &entry : t1_)
            qubits.insert(entry.first);
        for (const auto &entry : t1_2q_)
            qubits.insert(entry.first);
        for (const auto &entry : thermal_relaxation_)
            qubits.insert(entry.first);
        for (const auto &entry : thermal_relaxation_2q_)
            qubits.insert(entry.first);
        for (const int q : qubits)
            check_t1_thermal_stack_(q, get_t1(q), get_t1_2q(q), get_thermal_relaxation(q) != nullptr, get_thermal_relaxation_for_gate(q, true) != nullptr);
    }

    // ── Gate-type-specific noise setters ──

    /// Per-qubit depolarizing applied only after single-qubit gates.
    void set_1q_gate_depolarizing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "1Q-gate depolarizing probability");
        noise_1q_[q] = {p / 3.0, p / 3.0, p / 3.0};
    }

    /// Per-qubit DEPOLARIZE1(p) applied only after multi-qubit (two or more
    /// qubit) gates. For the correlated 15-Pauli DEPOLARIZE2(p) channel use
    /// set_2q_depolarizing.
    void set_2q_gate_depolarizing(int q, double p)
    {
        checked_qubit_(q);
        checked_probability_(p, "2Q-gate depolarizing probability");
        noise_2q_[q] = {p / 3.0, p / 3.0, p / 3.0};
    }

    /// Bulk: 1Q gate depolarizing on qubits 0..n-1.
    void set_all_1q_gate_depolarizing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "1Q-gate depolarizing probability");
        for (int q = 0; q < n; ++q)
            set_1q_gate_depolarizing(q, p);
    }

    /// Bulk: 2Q gate depolarizing on qubits 0..n-1.
    void set_all_2q_gate_depolarizing(int n, double p)
    {
        checked_qubit_count_(n);
        checked_probability_(p, "2Q-gate depolarizing probability");
        for (int q = 0; q < n; ++q)
            set_2q_gate_depolarizing(q, p);
    }

    /// Get 1Q-gate-specific noise for a qubit (nullptr if none set).
    const QubitNoise *get_1q_gate_noise(int q) const
    {
        auto it = noise_1q_.find(q);
        return (it != noise_1q_.end()) ? &it->second : nullptr;
    }

    /// Get 2Q-gate-specific noise for a qubit (nullptr if none set).
    const QubitNoise *get_2q_gate_noise(int q) const
    {
        auto it = noise_2q_.find(q);
        return (it != noise_2q_.end()) ? &it->second : nullptr;
    }

    bool has_1q_gate_noise() const
    {
        return !noise_1q_.empty();
    }

    bool has_2q_gate_noise() const
    {
        return !noise_2q_.empty();
    }

    /// True if any noise of any type has been configured.
    bool has_any() const
    {
        return has_non_readout_noise() || !readout_.empty();
    }

    /// True if any layer that acts on the quantum state (anything but the
    /// classical readout error) has been configured.
    bool has_non_readout_noise() const
    {
        return !coherent_.empty() || has_non_coherent_state_noise_();
    }

    /**
     * True iff inject_noise() / inject_exact_noise() apply every configured
     * layer. They do not apply coherent, correlated or crosstalk noise; those
     * need inject_combined_noise(). Readout is attached separately.
     */
    bool inject_noise_covers_model() const
    {
        return coherent_.empty() && correlated_.empty() && crosstalk_.empty();
    }

    /**
     * True iff inject_coherent_noise() applies every configured layer, i.e.
     * only coherent rotations (and readout, which is attached separately) are
     * configured.
     */
    bool inject_coherent_noise_covers_model() const
    {
        return !has_non_coherent_state_noise_();
    }

  private:
    /// True if a state-acting layer other than coherent rotations is configured.
    bool has_non_coherent_state_noise_() const
    {
        return !noise_.empty() || !correlated_.empty() || !idle_noise_.empty() || !t1_.empty() || !t1_2q_.empty() || !crosstalk_.empty() ||
               !depol_2q_.empty() || !noise_1q_.empty() || !noise_2q_.empty() || !phase_damping_.empty() || has_thermal_relaxation() ||
               has_additional_quantum_channels();
    }

    /// Validate the effective gate-specific values, before a setter commits them.
    static void check_t1_thermal_stack_(int q, double one_qubit_gamma, double two_qubit_gamma, bool one_qubit_thermal, bool two_qubit_thermal)
    {
        if (one_qubit_gamma != 0.0 && one_qubit_thermal)
            throw std::invalid_argument("set_t1 and set_thermal_relaxation both apply after 1-qubit "
                                        "gates on qubit " +
                                        std::to_string(q) + "; they would double-count T1. Use set_thermal_relaxation only.");
        if (two_qubit_gamma != 0.0 && two_qubit_thermal)
            throw std::invalid_argument("T1 and thermal relaxation both apply after 2-qubit gates on "
                                        "qubit " +
                                        std::to_string(q) +
                                        "; they would double-count T1. Use set_thermal_relaxation / "
                                        "set_thermal_relaxation_2q only.");
    }

    void check_t1_update_(int q, double gamma, bool is_2q) const
    {
        const auto override_it = t1_2q_.find(q);
        const double one_qubit_gamma = is_2q ? get_t1(q) : gamma;
        // An explicit 2Q override, including zero, takes precedence over all-gates T1.
        const double two_qubit_gamma = is_2q ? gamma : (override_it == t1_2q_.end() ? gamma : override_it->second);
        check_t1_thermal_stack_(q, one_qubit_gamma, two_qubit_gamma, get_thermal_relaxation(q) != nullptr, get_thermal_relaxation_for_gate(q, true) != nullptr);
    }

    std::unordered_map<int, QubitNoise> noise_;
    std::unordered_map<int, CoherentNoise> coherent_;
    std::unordered_map<int, double> t1_;
    std::unordered_map<int, double> t1_2q_; ///< T1 decay after 2Q gates only
    std::unordered_map<int, std::unordered_map<int, double>> crosstalk_;
    std::unordered_map<int, ReadoutError> readout_;
    std::unordered_map<int, std::unordered_map<int, double>> depol_2q_;
    std::unordered_map<int, QubitNoise> noise_1q_;        ///< after 1Q gates only
    std::unordered_map<int, QubitNoise> noise_2q_;        ///< after 2Q gates only
    std::unordered_map<int, CorrelatedNoise> correlated_; ///< time-correlated
    std::unordered_map<int, IdleNoise> idle_noise_;       ///< idle delay channel
    std::unordered_map<int, Simulators::QuantumChannel> phase_damping_;
    /// Phase-flip probability equivalent to phase_damping_ (same channel).
    std::unordered_map<int, double> phase_damping_flip_probability_;
    std::unordered_map<int, Simulators::QuantumChannel> generalized_amplitude_damping_;
    std::unordered_map<int, Simulators::QuantumChannel> thermal_relaxation_;
    std::unordered_map<int, Simulators::QuantumChannel> thermal_relaxation_2q_;
    /// Parameters behind thermal_relaxation_, kept so the sampled backends can
    /// build an equivalent reset+Z mixture instead of rejecting the model.
    std::unordered_map<int, ThermalRelaxation> thermal_relaxation_params_;
    std::unordered_map<int, ThermalRelaxation> thermal_relaxation_params_2q_;

    // Whether sampled relaxation after a gate (multi: on two or more qubits)
    // or on a delay of this duration clamps T2 to T1 on qubit q.
    bool clamps_after_gate_(int q, bool multi) const
    {
        const auto *params = get_thermal_relaxation_params(q, multi);
        return params && !params->sampled_realization_is_exact();
    }

    bool clamps_on_delay_(int q, double duration) const
    {
        const auto *idle = get_idle_noise(q);
        return idle && !ThermalRelaxation{duration, idle->t1, idle->t2, idle->excited_population}.sampled_realization_is_exact();
    }

    // Whether the exact relaxation channel maps Z to a*I + b*Z with a != 0,
    // which adds Pauli terms: a = decay_probability * (1 - 2 * excited_population).
    static bool sends_z_to_identity_(const ThermalRelaxation &relaxation)
    {
        return relaxation.decay_probability() > 0.0 && relaxation.excited_population != 0.5;
    }

    // Where sampled injection relaxes qubits, as inject_noise_impl_ walks the
    // circuit: gate(q, multi) for each qubit of a gate that takes noise
    // (multi: two or more qubits), delay(q, duration) for each qubit of a
    // positive delay. True as soon as one of them is.
    template <class OnGate, class OnDelay> static bool any_relaxation_site_(const Circuits::Circuit<double> &circuit, OnGate &&gate, OnDelay &&delay)
    {
        for (const auto &op : circuit.GetOperations())
        {
            if (op->GetType() == Circuits::OperationType::kDelay)
            {
                const auto delayed = std::dynamic_pointer_cast<Circuits::Delay<double>>(op);
                const double duration = delayed ? delayed->GetDuration() : 0.0;
                if (duration <= 1e-15)
                    continue;
                for (const auto q : op->AffectedQubits())
                    if (delay(static_cast<int>(q), duration))
                        return true;
                continue;
            }
            if (op->GetType() != Circuits::OperationType::kGate || op->IsNoiseless())
                continue;
            const auto qubits = op->AffectedQubits();
            for (const auto q : qubits)
                if (gate(static_cast<int>(q), qubits.size() >= 2))
                    return true;
        }
        return false;
    }

    std::unordered_map<int, std::unordered_map<int, Simulators::QuantumChannel>> correlated_phase_flip_;
    std::vector<ConfiguredKrausChannel> kraus_channels_;
};

/**
 * A read-only view of a NoiseModel for repeated injection into one circuit.
 *
 * The injectors query the model per gate and qubit through hash lookups. This
 * view asks the model's own accessors once for every qubit of the circuit and
 * stores their answers; std::unordered_map element pointers stay valid, so each
 * accessor returns exactly what the model returns. Other qubits (crosstalk
 * neighbors, for example) and pair accessors are forwarded to the model. The
 * model must outlive the view and must not change while it is used.
 */
class NoiseModelCache
{
  public:
    NoiseModelCache(const NoiseModel &model, size_t qubits) : model_(&model), additional_(model.has_additional_quantum_channels())
    {
        entries_.resize(qubits);
        for (size_t q = 0; q < qubits; ++q)
        {
            const int qi = static_cast<int>(q);
            auto &entry = entries_[q];
            entry.pauli = model.get(qi);
            entry.coherent = model.get_coherent(qi);
            entry.correlated = model.get_correlated(qi);
            entry.idle = model.get_idle_noise(qi);
            entry.gate1q = model.get_1q_gate_noise(qi);
            entry.gate2q = model.get_2q_gate_noise(qi);
            entry.phase_damping = model.get_phase_damping(qi);
            entry.phase_flip = model.get_phase_damping_flip_probability(qi);
            entry.generalized_amplitude_damping = model.get_generalized_amplitude_damping(qi);
            entry.crosstalk = model.get_crosstalk_neighbors(qi);
            for (const bool multi : {false, true})
            {
                entry.thermal[multi] = model.get_thermal_relaxation_for_gate(qi, multi);
                entry.thermal_params[multi] = model.get_thermal_relaxation_params(qi, multi);
                entry.t1[multi] = model.get_t1_for_gate(qi, multi);
            }
        }
    }

    NoiseModelCache(const NoiseModelCache &) = delete;
    NoiseModelCache &operator=(const NoiseModelCache &) = delete;

    const NoiseModel &model() const noexcept
    {
        return *model_;
    }

    const QubitNoise *get(int q) const
    {
        return has_(q) ? entries_[q].pauli : model_->get(q);
    }

    const CoherentNoise *get_coherent(int q) const
    {
        return has_(q) ? entries_[q].coherent : model_->get_coherent(q);
    }

    const CorrelatedNoise *get_correlated(int q) const
    {
        return has_(q) ? entries_[q].correlated : model_->get_correlated(q);
    }

    const IdleNoise *get_idle_noise(int q) const
    {
        return has_(q) ? entries_[q].idle : model_->get_idle_noise(q);
    }

    const QubitNoise *get_1q_gate_noise(int q) const
    {
        return has_(q) ? entries_[q].gate1q : model_->get_1q_gate_noise(q);
    }

    const QubitNoise *get_2q_gate_noise(int q) const
    {
        return has_(q) ? entries_[q].gate2q : model_->get_2q_gate_noise(q);
    }

    const Simulators::QuantumChannel *get_phase_damping(int q) const
    {
        return has_(q) ? entries_[q].phase_damping : model_->get_phase_damping(q);
    }

    double get_phase_damping_flip_probability(int q) const
    {
        return has_(q) ? entries_[q].phase_flip : model_->get_phase_damping_flip_probability(q);
    }

    const Simulators::QuantumChannel *get_generalized_amplitude_damping(int q) const
    {
        return has_(q) ? entries_[q].generalized_amplitude_damping : model_->get_generalized_amplitude_damping(q);
    }

    const std::unordered_map<int, double> *get_crosstalk_neighbors(int q) const
    {
        return has_(q) ? entries_[q].crosstalk : model_->get_crosstalk_neighbors(q);
    }

    const Simulators::QuantumChannel *get_thermal_relaxation_for_gate(int q, bool is_2q) const
    {
        return has_(q) ? entries_[q].thermal[is_2q] : model_->get_thermal_relaxation_for_gate(q, is_2q);
    }

    const ThermalRelaxation *get_thermal_relaxation_params(int q, bool is_2q) const
    {
        return has_(q) ? entries_[q].thermal_params[is_2q] : model_->get_thermal_relaxation_params(q, is_2q);
    }

    double get_t1_for_gate(int q, bool is_2q) const
    {
        return has_(q) ? entries_[q].t1[is_2q] : model_->get_t1_for_gate(q, is_2q);
    }

    double get_2q_depolarizing(int q1, int q2) const
    {
        return model_->get_2q_depolarizing(q1, q2);
    }

    const Simulators::QuantumChannel *get_correlated_phase_flip(int q1, int q2) const
    {
        return model_->get_correlated_phase_flip(q1, q2);
    }

    const std::vector<ConfiguredKrausChannel> &get_kraus_channels() const
    {
        return model_->get_kraus_channels();
    }

    bool has_additional_quantum_channels() const
    {
        return additional_;
    }

    /// Validates on the first injection only. A failure is not cached, so every
    /// later call throws again, as the model's own check would.
    void EnsureNoT1ThermalStack() const
    {
        if (validated_.load(std::memory_order_acquire))
            return;
        model_->EnsureNoT1ThermalStack();
        validated_.store(true, std::memory_order_release);
    }

  private:
    struct Entry
    {
        const QubitNoise *pauli = nullptr;
        const CoherentNoise *coherent = nullptr;
        const CorrelatedNoise *correlated = nullptr;
        const IdleNoise *idle = nullptr;
        const QubitNoise *gate1q = nullptr;
        const QubitNoise *gate2q = nullptr;
        const Simulators::QuantumChannel *phase_damping = nullptr;
        double phase_flip = 0.0;
        const Simulators::QuantumChannel *generalized_amplitude_damping = nullptr;
        const std::unordered_map<int, double> *crosstalk = nullptr;
        std::array<const Simulators::QuantumChannel *, 2> thermal{};
        std::array<const ThermalRelaxation *, 2> thermal_params{};
        std::array<double, 2> t1{};
    };

    bool has_(int q) const noexcept
    {
        return q >= 0 && static_cast<size_t>(q) < entries_.size();
    }

    const NoiseModel *model_;
    bool additional_;
    mutable std::atomic<bool> validated_{false};
    std::vector<Entry> entries_;
};

/**
 * Per-operation facts the injectors recompute on every realization, resolved
 * once for a circuit: each top-level operation's AffectedQubits(), the
 * two-qubit depolarizing probability of its qubit pair, and what
 * keep_circuit_width_ needs to decide without rescanning the circuits.
 */
struct InjectionCircuitInfo
{
    std::vector<Types::qubits_vector> affected;
    std::vector<double> depolarizing_2q;
    bool has_operations = false;
    size_t highest = 0;
    // Highest qubit of the operations every realization keeps: all operations
    // with exact channels, or all but circuit-level channels when sampled.
    bool kept_sampled = false, kept_exact = false;
    size_t highest_sampled = 0, highest_exact = 0;
    // Highest qubit any realization can touch: the circuit's own, or a
    // crosstalk spectator of a noisy gate, the only layer that reaches beyond
    // the qubits an operation acts on. spectators lists those neighbours,
    // sorted and unique.
    size_t reach = 0;
    std::vector<size_t> spectators;

    InjectionCircuitInfo(const Circuits::Circuit<double> &circuit, const NoiseModel &model)
    {
        const auto &operations = circuit.GetOperations();
        has_operations = !operations.empty();
        highest = circuit.GetMaxQubitIndex();
        reach = highest;
        affected.reserve(operations.size());
        depolarizing_2q.reserve(operations.size());
        for (const auto &op : operations)
        {
            affected.push_back(op->AffectedQubits());
            const auto &qubits = affected.back();
            depolarizing_2q.push_back(qubits.size() == 2 ? model.get_2q_depolarizing(static_cast<int>(qubits[0]), static_cast<int>(qubits[1])) : 0.0);
            if (op->GetType() == Circuits::OperationType::kGate && !op->IsNoiseless())
                for (const auto q : qubits)
                    if (const auto *neighbors = model.get_crosstalk_neighbors(static_cast<int>(q)))
                        for (const auto &entry : *neighbors)
                            if (entry.first >= 0)
                                spectators.push_back(static_cast<size_t>(entry.first));
            const bool channel = op->GetType() == Circuits::OperationType::kQuantumChannel;
            for (const auto q : qubits)
            {
                kept_exact = true;
                highest_exact = std::max<size_t>(highest_exact, q);
                if (!channel)
                {
                    kept_sampled = true;
                    highest_sampled = std::max<size_t>(highest_sampled, q);
                }
            }
        }
        std::sort(spectators.begin(), spectators.end());
        spectators.erase(std::unique(spectators.begin(), spectators.end()), spectators.end());
        if (!spectators.empty())
            reach = std::max(reach, spectators.back());
    }
};

/// Helper: inject a single-qubit Pauli error on qubit q with probabilities qn.
inline void inject_1q_pauli_(std::shared_ptr<Circuits::Circuit<double>> &out, Types::qubit_t q, const QubitNoise &qn,
                             std::uniform_real_distribution<double> &dist, std::mt19937 &rng)
{
    if (qn.total() <= 0)
        return;
    double r = dist(rng);
    if (r < qn.px)
        out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
    else if (r < qn.px + qn.py)
        out->AddOperation(std::make_shared<Circuits::YGate<>>(q));
    else if (r < qn.total())
        out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
}

/**
 * The channels of one exact injection, built once per distinct parameter set.
 * A circuit applies the same few channels at thousands of sites; sharing them
 * saves a validated construction per site and lets every site use the forms a
 * backend derives from a channel (its superoperator, for example) once.
 */
class ExactChannelMemo
{
  public:
    const Simulators::QuantumChannel &Pauli(double px, double py, double pz)
    {
        return Find({0.0, px, py, pz, 0.0}, [&]() { return Simulators::QuantumChannel::Pauli(px, py, pz); });
    }

    const Simulators::QuantumChannel &AmplitudeDamping(double decay)
    {
        return Find({1.0, decay, 0.0, 0.0, 0.0}, [&]() { return Simulators::QuantumChannel::AmplitudeDamping(decay); });
    }

    const Simulators::QuantumChannel &TwoQubitDepolarizing(double probability)
    {
        return Find({2.0, probability, 0.0, 0.0, 0.0}, [&]() { return Simulators::QuantumChannel::TwoQubitDepolarizing(probability); });
    }

    const Simulators::QuantumChannel &ThermalRelaxation(double duration, double t1, double t2, double excited_population)
    {
        return Find({3.0, duration, t1, t2, excited_population},
                    [&]() { return Simulators::QuantumChannel::ThermalRelaxation(duration, t1, t2, excited_population); });
    }

  private:
    using Key = std::array<double, 5>;

    template <class Build> const Simulators::QuantumChannel &Find(const Key &key, const Build &build)
    {
        auto found = channels_.find(key);
        if (found == channels_.end())
            found = channels_.emplace(key, build()).first;
        return found->second;
    }

    std::map<Key, Simulators::QuantumChannel> channels_;
};

/// Append the exact CPTP form of a configured single-qubit Pauli channel.
inline void inject_1q_pauli_exact_(std::shared_ptr<Circuits::Circuit<double>> &out, Types::qubit_t q, const QubitNoise &qn, ExactChannelMemo &memo)
{
    if (qn.px == 0.0 && qn.py == 0.0 && qn.pz == 0.0)
        return;
    out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, memo.Pauli(qn.px, qn.py, qn.pz)));
}

/**
 * Append the T1/T2 thermal relaxation configured for a qubit and gate type.
 *
 * Exact backends get the CPTP channel; sampled backends get the equivalent
 * stochastic mixture (reset to |0>/|1> with the T1 probabilities, else a
 * phase flip sized so the surviving trajectories carry the whole
 * exp(-duration/T2) coherence decay). Both are driven from the same physical
 * (duration, T1, T2, excited population), so the two paths agree for T2 <= T1.
 * Sampled execution clamps larger T2 to T1.
 */
template <class Model>
inline void inject_thermal_relaxation_(std::shared_ptr<Circuits::Circuit<double>> &out, const Model &nm, Types::qubit_t q, bool is_2q, bool exact_channels,
                                       std::uniform_real_distribution<double> &dist, std::mt19937 &rng, bool runtime_channels = false)
{
    const int qi = static_cast<int>(q);
    const ThermalRelaxation *params = exact_channels ? nullptr : nm.get_thermal_relaxation_params(qi, is_2q);
    // A backend that samples channels takes the channel itself where the reset
    // mixture below is not exact (T2 > T1). Where the mixture is exact it stays:
    // it draws without reading the state and usually inserts nothing.
    if (!exact_channels && runtime_channels)
        exact_channels = params && !params->sampled_realization_is_exact();
    if (exact_channels)
    {
        if (const auto *channel = nm.get_thermal_relaxation_for_gate(qi, is_2q))
            out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, *channel));
        return;
    }

    if (!params)
        return;

    const double reset0 = params->reset_to_zero_probability();
    const double reset1 = params->reset_to_one_probability();
    const double r = dist(rng);
    if (r < reset0)
    {
        out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
        return;
    }
    if (r < reset0 + reset1)
    {
        // Reset targets |0>, so an X afterwards realizes the thermal excitation.
        out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
        out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
        return;
    }

    const double pz = params->phase_flip_probability();
    if (pz > 0.0 && dist(rng) < pz)
        out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
}

/**
 * Append the configured phase damping for a qubit.
 *
 * Phase damping and the stochastic phase flip are the same channel, so the
 * sampled path realizes it exactly rather than rejecting the model.
 */
template <class Model>
inline void inject_phase_damping_(std::shared_ptr<Circuits::Circuit<double>> &out, const Model &nm, Types::qubit_t q, bool exact_channels,
                                  std::uniform_real_distribution<double> &dist, std::mt19937 &rng)
{
    const int qi = static_cast<int>(q);
    if (exact_channels)
    {
        if (const auto *channel = nm.get_phase_damping(qi))
            out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, *channel));
        return;
    }

    const double p = nm.get_phase_damping_flip_probability(qi);
    if (p > 0.0 && dist(rng) < p)
        out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
}

/** Append the extra channels that are intentionally exact-backend-only. */
template <class Model>
inline void inject_additional_exact_channels_(std::shared_ptr<Circuits::Circuit<double>> &out, const Model &nm, const Types::qubits_vector &affected)
{
    for (const Types::qubit_t q : affected)
    {
        const int qi = static_cast<int>(q);
        if (const auto *channel = nm.get_generalized_amplitude_damping(qi))
            out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, *channel));

        for (const ConfiguredKrausChannel &configured : nm.get_kraus_channels())
            if (configured.targets.size() == 1 && configured.targets[0] == q)
                out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(configured.targets, configured.channel));
    }

    if (affected.size() != 2)
        return;
    const Types::qubit_t q0 = affected[0];
    const Types::qubit_t q1 = affected[1];
    if (const auto *channel = nm.get_correlated_phase_flip(static_cast<int>(q0), static_cast<int>(q1)))
        out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q0, q1}, *channel));

    for (const ConfiguredKrausChannel &configured : nm.get_kraus_channels())
    {
        if (configured.targets.size() != 2)
            continue;
        const bool sameTargetSet = (configured.targets[0] == q0 && configured.targets[1] == q1) || (configured.targets[0] == q1 && configured.targets[1] == q0);
        if (sameTargetSet)
            out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(configured.targets, configured.channel));
    }
}

/**
 * Helper: inject a two-qubit depolarizing channel on (q1, q2).
 * Samples from 15 non-identity two-qubit Paulis each with probability p/15.
 * Total error probability = p.  With probability (1-p), identity is applied.
 */
inline void inject_2q_depol_(std::shared_ptr<Circuits::Circuit<double>> &out, Types::qubit_t q1, Types::qubit_t q2, double p,
                             std::uniform_real_distribution<double> &dist, std::mt19937 &rng)
{
    if (p <= 0)
        return;
    double r = dist(rng);
    if (r >= p)
        return; // identity (no error)

    // 15 equally-weighted non-identity Paulis on 2 qubits.
    // Map r ∈ [0, p) to one of 15 bins.
    int idx = static_cast<int>(r / p * 15.0);
    if (idx >= 15)
        idx = 14;

    // Paulis: I=0, X=1, Y=2, Z=3.  Pair index = 4*a + b, skip II (0).
    // idx 0..14 → pair indices 1..15.
    int pair = idx + 1;
    int pa = pair / 4; // Pauli on q1
    int pb = pair % 4; // Pauli on q2

    auto apply_pauli = [&](Types::qubit_t q, int pauli_id) {
        switch (pauli_id)
        {
        case 1:
            out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
            break;
        case 2:
            out->AddOperation(std::make_shared<Circuits::YGate<>>(q));
            break;
        case 3:
            out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
            break;
        default:
            break; // Identity
        }
    };
    apply_pauli(q1, pa);
    apply_pauli(q2, pb);
}

/**
 * The operation a NoiseInjectionPlan realization carries for an original
 * operation. The executors never modify plain gates, delays, no-ops, resets
 * or channels of a realization: execution, host mapping (Remap) and Optimize
 * create new objects instead. Sharing them avoids one allocation per
 * operation per realization. Measurements receive readout rates in place
 * (attach_readout_error), and classical generators, conditionals and nested
 * circuits carry state that must not leak between realizations, so those are
 * still cloned. Gates do have setters (SetTheta, SetQubit), so a shared
 * realization is read-only: editing one of its gates edits the source.
 */
inline std::shared_ptr<Circuits::IOperation<double>> share_or_clone_(const std::shared_ptr<Circuits::IOperation<double>> &op)
{
    switch (op->GetType())
    {
    case Circuits::OperationType::kGate:
    case Circuits::OperationType::kDelay:
    case Circuits::OperationType::kNoOp:
    case Circuits::OperationType::kReset:
    case Circuits::OperationType::kQuantumChannel:
        return op;
    default:
        return op->Clone();
    }
}

/**
 * Plan realizations (a non-null info) are consumed by the realization
 * executors and share immutable operations with the source. The public
 * one-off injectors return independent copies that callers may edit.
 */
inline std::shared_ptr<Circuits::IOperation<double>> carry_operation_(const std::shared_ptr<Circuits::IOperation<double>> &op, const InjectionCircuitInfo *info)
{
    return info ? share_or_clone_(op) : op->Clone();
}

/**
 * Whether a circuit-level channel stays in a sampled realization as it is.
 * A backend that samples channels from its state (runtime_channels) takes
 * any channel that is not a Pauli mixture that way; a Pauli mixture is
 * drawn once per realization instead, which needs no state and leaves the
 * realization deterministic.
 */
inline bool keeps_runtime_channel_(const std::shared_ptr<Circuits::IOperation<double>> &op, bool runtime_channels)
{
    // A reference, not a second owner: the operations of a plan are shared with the realizations the workers
    // release, and a copied pointer would write to the reference count they all contend for.
    return runtime_channels && op->GetType() == Circuits::OperationType::kQuantumChannel &&
           static_cast<const Circuits::QuantumChannelOperation<> &>(*op).GetChannel().GetPauliProbabilities().empty();
}

/**
 * The U gate that equals a one-qubit unitary:
 * e^(i gamma) [[cos, -e^(i lambda) sin], [e^(i phi) sin, e^(i (phi + lambda)) cos]] of theta / 2.
 */
inline std::shared_ptr<Circuits::IOperation<double>> unitary_gate_(Types::qubit_t q, const Eigen::MatrixXcd &u)
{
    const double c = std::abs(u(0, 0)), s = std::abs(u(1, 0));
    const double theta = 2.0 * std::atan2(s, c);
    double gamma = 0.0, phi = 0.0, lambda = 0.0;
    if (c > 1e-12)
    {
        gamma = std::arg(u(0, 0));
        if (s > 1e-12)
        {
            phi = std::arg(u(1, 0)) - gamma;
            lambda = std::arg(-u(0, 1)) - gamma;
        }
        else
            lambda = std::arg(u(1, 1)) - gamma;
    }
    else
    {
        phi = std::arg(u(1, 0));
        lambda = std::arg(-u(0, 1));
    }
    return std::make_shared<Circuits::UGate<>>(q, theta, phi, lambda, gamma);
}

// A one-qubit unitary without its global phase: the first entry that is not zero made real and positive.
inline Eigen::Matrix2cd phase_free_(const Eigen::Matrix2cd &u)
{
    for (Eigen::Index i = 0; i < 4; ++i)
        if (std::abs(u.data()[i]) > 1e-6)
            return u / (u.data()[i] / std::abs(u.data()[i]));
    return u;
}

struct CliffordWord
{
    Eigen::Matrix2cd matrix; // phase free
    std::vector<char> gates; // 'h' or 's', in the order they are applied
};

// The 24 one-qubit Cliffords, each with a shortest word of H and S gates.
inline const std::vector<CliffordWord> &one_qubit_cliffords_()
{
    static const std::vector<CliffordWord> table = [] {
        const double r = std::sqrt(0.5);
        Eigen::Matrix2cd h, s;
        h << r, r, r, -r;
        s << 1.0, 0.0, 0.0, std::complex<double>(0.0, 1.0);
        std::vector<CliffordWord> found{{Eigen::Matrix2cd::Identity(), {}}};
        for (size_t next = 0; next < found.size(); ++next)
            for (const char gate : {'h', 's'})
            {
                CliffordWord word{phase_free_((gate == 'h' ? h : s) * found[next].matrix), found[next].gates};
                word.gates.push_back(gate);
                if (std::none_of(found.begin(), found.end(), [&](const CliffordWord &known) { return (known.matrix - word.matrix).norm() < 1e-9; }))
                    found.push_back(std::move(word));
            }
        return found;
    }();
    return table;
}

/**
 * Append the gates that apply a drawn one-qubit unitary. A Clifford becomes H
 * and S gates, which every backend runs, the stabilizer ones included; the
 * global phase they may differ by is one no branch of a mixture can show. Any
 * other unitary becomes one U gate.
 */
inline void append_unitary_(std::shared_ptr<Circuits::Circuit<double>> &out, Types::qubit_t q, const Eigen::MatrixXcd &u)
{
    const Eigen::Matrix2cd wanted = phase_free_(u);
    for (const CliffordWord &word : one_qubit_cliffords_())
        if ((word.matrix - wanted).norm() < 1e-9)
        {
            for (const char gate : word.gates)
                if (gate == 'h')
                    out->AddOperation(std::make_shared<Circuits::HadamardGate<>>(q));
                else
                    out->AddOperation(std::make_shared<Circuits::SGate<>>(q));
            return;
        }
    out->AddOperation(unitary_gate_(q, u));
}

/**
 * Whether every part of a channel is drawn without the state: a Pauli, a
 * one-qubit unitary mixture, or a relaxation with T2 <= T1. Sampled injection
 * draws such a channel into gates and resets (append_sampled_channel_), which
 * every backend runs.
 */
inline bool has_sampled_form(const Simulators::QuantumChannel &channel)
{
    using Channel = Simulators::QuantumChannel;
    if (!channel.GetPauliProbabilities().empty())
        return true;
    Channel::ThermalMixture mixture;
    for (const auto &factor : channel.GetFactors())
        if (factor.kind != Channel::FactorKind::kPauli && !(factor.kind == Channel::FactorKind::kUnitaryMixture && factor.qubits.size() == 1) &&
            !(factor.kind == Channel::FactorKind::kThermal && Channel::MixtureOf(factor.thermal, mixture)))
            return false;
    return true;
}

/**
 * Append one sampled branch of a circuit-level channel, such as a translated
 * Stim DEPOLARIZE1 or a gate error given as one channel. Pure-state backends
 * that do not sample channels themselves cannot apply one, so each noise
 * realization draws what its shots experience; the ensemble of realizations is
 * the channel.
 *
 * That needs every part of the channel to be drawn without the state: a Pauli,
 * a one-qubit unitary mixture, or a relaxation with T2 <= T1, which is nothing,
 * a phase flip or a reset. A channel built by Pauli() draws exactly as it
 * always has.
 */
inline void append_sampled_channel_(std::shared_ptr<Circuits::Circuit<double>> &out, const std::shared_ptr<Circuits::IOperation<double>> &op, std::mt19937 &rng)
{
    using Channel = Simulators::QuantumChannel;
    const auto *channel_op = static_cast<const Circuits::QuantumChannelOperation<> *>(op.get());
    const Channel &channel = channel_op->GetChannel();
    const auto targets = channel_op->AffectedQubits();
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    // Base-4 digit k of the index selects I, X, Y or Z on target k.
    const auto append_paulis = [&out](const Types::qubits_vector &qubits, size_t index) {
        for (auto q : qubits)
        {
            switch (index % 4)
            {
            case 1:
                out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
                break;
            case 2:
                out->AddOperation(std::make_shared<Circuits::YGate<>>(q));
                break;
            case 3:
                out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
                break;
            default:
                break; // Identity
            }
            index /= 4;
        }
    };
    const auto draw = [&](const std::vector<double> &probabilities) {
        double r = dist(rng);
        size_t index = 0;
        while (index + 1 < probabilities.size() && r >= probabilities[index])
            r -= probabilities[index++];
        return index;
    };

    if (!channel.GetPauliProbabilities().empty())
    {
        append_paulis(targets, draw(channel.GetPauliProbabilities()));
        return;
    }

    if (!has_sampled_form(channel))
        throw std::invalid_argument("Only channels whose branches are drawn without the state (Pauli channels, one-qubit unitary mixtures, "
                                    "relaxation with T2 <= T1) can be sampled on this pure-state backend; use a density-matrix or MPO backend, "
                                    "the QCSim or GPU Pauli propagator, or a backend that samples channels (the QCSim path integral, statevector and matrix product "
                                    "state), for general Kraus channels");
    const auto &factors = channel.GetFactors();
    Channel::ThermalMixture mixture;
    for (const auto &factor : factors)
    {
        Types::qubits_vector qubits;
        for (const size_t local : factor.qubits)
            qubits.push_back(targets[local]);
        if (factor.kind == Channel::FactorKind::kPauli)
            append_paulis(qubits, draw(factor.probabilities));
        else if (factor.kind == Channel::FactorKind::kUnitaryMixture)
        {
            append_unitary_(out, qubits[0], factor.operators[draw(factor.probabilities)]);
        }
        else
        {
            Channel::MixtureOf(factor.thermal, mixture);
            const double r = dist(rng);
            if (r >= mixture.identity + mixture.phaseFlip)
            {
                // Reset targets |0>, so an X afterwards realizes the thermal excitation.
                out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{qubits[0]}));
                if ((r - mixture.identity - mixture.phaseFlip) / mixture.reset < factor.thermal.excitedStatePopulation)
                    out->AddOperation(std::make_shared<Circuits::XGate<>>(qubits[0]));
            }
            else if (r >= mixture.identity)
                out->AddOperation(std::make_shared<Circuits::ZGate<>>(qubits[0]));
        }
    }
}

/**
 * Keep a realization as wide as the circuit it came from. Count strings are
 * as wide as the highest qubit an operation touches, and an identity draw from
 * a circuit-level channel adds no gate, so a qubit touched only by channels
 * would vanish from some realizations and shorten just their counts. A
 * zero-length delay on the source's highest qubit holds its place.
 */
inline void keep_circuit_width_(const std::shared_ptr<Circuits::Circuit<double>> &out, const std::shared_ptr<Circuits::Circuit<double>> &circ,
                                const InjectionCircuitInfo *info = nullptr, bool exact_channels = false)
{
    if (info)
    {
        // The realization keeps these operations, so it already reaches their
        // highest qubit; only otherwise rescan it as below.
        if (!info->has_operations)
            return;
        const bool kept = exact_channels ? info->kept_exact : info->kept_sampled;
        if (kept && (exact_channels ? info->highest_exact : info->highest_sampled) >= info->highest)
            return;
        if (out->GetMaxQubitIndex() < info->highest)
            out->AddOperation(std::make_shared<Circuits::Delay<>>(static_cast<Types::qubit_t>(info->highest), 0.0));
        return;
    }
    const auto highest = circ->GetMaxQubitIndex();
    if (!circ->GetOperations().empty() && out->GetMaxQubitIndex() < highest)
        out->AddOperation(std::make_shared<Circuits::Delay<>>(static_cast<Types::qubit_t>(highest), 0.0));
}

/**
 * Analytically integrate an OU fluctuator band over a continuous delay tau.
 *
 * Given current state y0 = y(0) and delay tau:
 *   - Terminal state y(tau) has conditional mean y0 * exp(-theta * tau)
 *     and conditional variance sigma_stat^2 * (1 - exp(-2*theta*tau)).
 *   - Accumulated phase Delta Phi = (1 / t_g) * integral_0^tau y(t) dt has
 *     conditional mean y0 * (1 - exp(-theta * tau)) / (theta * t_g)
 *     and exact variance computed via double Ito integration.
 *   - (y(tau), Delta Phi) are jointly Gaussian with exact covariance.
 *
 * Returns {y(tau), Delta Phi}. If tau <= 1e-15, returns {y0, 0.0}.
 */
inline std::pair<double, double> integrate_ou_band_delay_(const OUBand &band, double y0, double tau, std::mt19937 &rng)
{
    if (tau <= 1e-15)
    {
        return {y0, 0.0};
    }

    double theta = band.theta;
    double tg = (band.gate_time > 0.0) ? band.gate_time : 1.0;
    double sigma_stat = band.sigma_stat;
    double x = theta * tau;

    double e1 = std::exp(-x);
    double e2 = std::exp(-2.0 * x);

    double m_y = y0 * e1;
    double V_yy = sigma_stat * sigma_stat * std::max(0.0, 1.0 - e2);

    double m_phi = 0.0;
    double V_phi = 0.0;
    double V_yphi = 0.0;

    if (x < 1e-4)
    {
        double one_minus_e1_div_theta = tau * (1.0 - 0.5 * x + (1.0 / 6.0) * x * x - (1.0 / 24.0) * x * x * x);
        m_phi = (y0 / tg) * one_minus_e1_div_theta;
        double bracket = tau * x * x * ((1.0 / 3.0) - 0.25 * x + (7.0 / 60.0) * x * x);
        V_phi = (2.0 * sigma_stat * sigma_stat / (tg * tg * theta)) * bracket;
        double om_e1_approx = x * (1.0 - 0.5 * x);
        V_yphi = (sigma_stat * sigma_stat / (tg * theta)) * (om_e1_approx * om_e1_approx);
    }
    else
    {
        m_phi = (y0 / (tg * theta)) * (1.0 - e1);
        double bracket = x - 2.0 * (1.0 - e1) + 0.5 * (1.0 - e2);
        V_phi = (2.0 * sigma_stat * sigma_stat / (tg * tg * theta * theta)) * bracket;
        double om_e1 = 1.0 - e1;
        V_yphi = (sigma_stat * sigma_stat / (tg * theta)) * (om_e1 * om_e1);
    }

    std::normal_distribution<double> normal(0.0, 1.0);
    double xi1 = normal(rng);
    double xi2 = normal(rng);

    double sigma_y = std::sqrt(std::max(0.0, V_yy));
    double y_tau = m_y + sigma_y * xi1;

    double V_cond = (V_yy > 1e-20) ? std::max(0.0, V_phi - (V_yphi * V_yphi) / V_yy) : V_phi;
    double m_cond = (sigma_y > 1e-12) ? (m_phi + (V_yphi / sigma_y) * xi1) : m_phi;
    double delta_phi = m_cond + std::sqrt(std::max(0.0, V_cond)) * xi2;

    return {y_tau, delta_phi};
}

/**
 * Inject random Pauli error gates into a circuit copy (Monte Carlo sample).
 * After each gate, for every affected qubit with noise, a random Pauli
 * (X, Y, Z, or I) is applied according to the channel probabilities.
 *
 * Supports gate-type-specific noise: if 1Q/2Q gate noise maps are set,
 * they are applied in addition to the "all gates" channel. Gates on three
 * or more qubits (CCX, CSwap) count as 2Q gates for the per-qubit 2Q layers
 * (2Q-gate Pauli, T1 and thermal relaxation), matching correlated noise's
 * after_2q; pair channels such as set_2q_depolarizing apply to exactly two.
 */
// Model is a NoiseModel or a NoiseModelCache of it. A non-null info supplies
// the circuit's per-operation qubits and pair probabilities (a
// NoiseInjectionPlan); either way the same branches draw the same RNG values.
template <class Model>
inline std::shared_ptr<Circuits::Circuit<double>> inject_noise_impl_(const std::shared_ptr<Circuits::Circuit<double>> &circ, const Model &nm, std::mt19937 &rng,
                                                                     bool exact_channels, const InjectionCircuitInfo *info = nullptr,
                                                                     bool runtime_channels = false)
{
    nm.EnsureNoT1ThermalStack();
    if (!exact_channels && !runtime_channels && nm.has_additional_quantum_channels())
        throw std::invalid_argument("Generalized amplitude damping, correlated phase flips and arbitrary "
                                    "Kraus channels require a density-matrix or MPO exact-noise backend, or a channel-capable Pauli "
                                    "propagator, or a backend that samples channels from its state (QCSim path integral, statevector, matrix product "
                                    "state)");

    auto out = std::make_shared<Circuits::Circuit<double>>();
    out->SetGlobalPhase(circ->GetGlobalPhase());
    ExactChannelMemo memo;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const auto &operations = circ->GetOperations();
    Types::qubits_vector scratch;

    for (size_t index = 0; index < operations.size(); ++index)
    {
        const auto &op = operations[index];
        // Circuit-level channels are sampled here and applied exactly on DM/MPO.
        if (!exact_channels && op->GetType() == Circuits::OperationType::kQuantumChannel && !keeps_runtime_channel_(op, runtime_channels))
        {
            append_sampled_channel_(out, op, rng);
            continue;
        }
        out->AddOperation(carry_operation_(op, info));

        if (op->GetType() == Circuits::OperationType::kDelay)
        {
            auto delay_op = std::dynamic_pointer_cast<Circuits::Delay<double>>(op);
            double tau = delay_op ? delay_op->GetDuration() : 0.0;
            if (tau <= 1e-15)
                continue;
            const auto &affected = info ? info->affected[index] : (scratch = op->AffectedQubits());
            for (auto q : affected)
            {
                int qi = static_cast<int>(q);
                const auto *idle = nm.get_idle_noise(qi);
                if (idle)
                {
                    if (exact_channels ||
                        (runtime_channels && !ThermalRelaxation{tau, idle->t1, idle->t2, idle->excited_population}.sampled_realization_is_exact()))
                    {
                        out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(
                            Types::qubits_vector{q}, memo.ThermalRelaxation(tau, idle->t1, idle->t2, idle->excited_population)));
                    }
                    else
                    {
                        ThermalRelaxation tr{tau, idle->t1, idle->t2, idle->excited_population};
                        double p_decay = tr.decay_probability();
                        if (p_decay > 0.0 && dist(rng) < p_decay)
                        {
                            out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
                            if (idle->excited_population > 0.0 && dist(rng) < idle->excited_population)
                            {
                                out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
                            }
                        }
                        else
                        {
                            double p_z = tr.phase_flip_probability();
                            if (p_z > 0.0 && dist(rng) < p_z)
                            {
                                out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
                            }
                        }
                    }

                    if (std::abs(idle->detuning_hz) > 1e-12)
                    {
                        double detuning_angle = 2.0 * M_PI * idle->detuning_hz * tau;
                        out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, detuning_angle));
                    }
                }
            }
            continue;
        }

        if (op->GetType() != Circuits::OperationType::kGate || op->IsNoiseless())
            continue;

        const auto &affected = info ? info->affected[index] : (scratch = op->AffectedQubits());
        // Gates on two or more qubits (e.g. CCX, CSwap) take the "2Q" gate-type
        // layers, as correlated noise does; pair channels need exactly two.
        const bool is_multiq = affected.size() >= 2;

        for (auto q : affected)
        {
            // T1 amplitude damping (gate-type-aware). The sampled realization is a
            // Reset, which gets the populations right but damps coherences by
            // (1-gamma) instead of sqrt(1-gamma) -- a first-order error. Use
            // set_thermal_relaxation() to specify T1 and T2 together and get
            // matching coherence decay on both backend families when T2 <= T1.
            double gamma = nm.get_t1_for_gate(static_cast<int>(q), is_multiq);
            if (exact_channels || runtime_channels)
            {
                if (gamma != 0.0)
                    out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, memo.AmplitudeDamping(gamma)));
            }
            else if (gamma > 0 && dist(rng) < gamma)
            {
                out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
            }

            // T1/T2 thermal relaxation (exact channel or equivalent reset+Z sample)
            inject_thermal_relaxation_(out, nm, q, is_multiq, exact_channels, dist, rng, runtime_channels);

            // Phase damping (identical to a phase flip, so exact on both paths)
            inject_phase_damping_(out, nm, q, exact_channels, dist, rng);

            // "All gates" channel (existing behavior)
            const auto *qn = nm.get(static_cast<int>(q));
            if (qn)
            {
                if (exact_channels)
                    inject_1q_pauli_exact_(out, q, *qn, memo);
                else
                    inject_1q_pauli_(out, q, *qn, dist, rng);
            }

            // Gate-type-specific channels
            const auto *qn_gate = is_multiq ? nm.get_2q_gate_noise(static_cast<int>(q)) : nm.get_1q_gate_noise(static_cast<int>(q));
            if (qn_gate)
            {
                if (exact_channels)
                    inject_1q_pauli_exact_(out, q, *qn_gate, memo);
                else
                    inject_1q_pauli_(out, q, *qn_gate, dist, rng);
            }
        }

        // Additional exact CPTP channels. A model without any is not searched once per gate.
        if ((exact_channels || runtime_channels) && nm.has_additional_quantum_channels())
            inject_additional_exact_channels_(out, nm, affected);

        // Two-qubit depolarizing (correlated 2Q Pauli channel)
        if (affected.size() == 2)
        {
            auto q1 = affected[0];
            auto q2 = affected[1];
            double p2q = info ? info->depolarizing_2q[index] : nm.get_2q_depolarizing(static_cast<int>(q1), static_cast<int>(q2));
            if (exact_channels)
            {
                if (p2q != 0.0)
                    out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q1, q2}, memo.TwoQubitDepolarizing(p2q)));
            }
            else if (p2q > 0)
            {
                inject_2q_depol_(out, q1, q2, p2q, dist, rng);
            }
        }
    }
    keep_circuit_width_(out, circ, info, exact_channels);
    return out;
}

/** Preserve the legacy sampled-trajectory behavior for pure-state backends. */
inline std::shared_ptr<Circuits::Circuit<double>> inject_noise(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm, std::mt19937 &rng)
{
    return inject_noise_impl_(circ, nm, rng, false);
}

/** Insert deterministic Kraus-channel operations for DM/MPO execution. */
inline std::shared_ptr<Circuits::Circuit<double>> inject_exact_noise(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm)
{
    // The implementation does not consume randomness in exact mode, but sharing
    // one implementation guarantees identical gate scheduling in both paths.
    std::mt19937 unused;
    return inject_noise_impl_(circ, nm, unused, true);
}

/**
 * Per-qubit, per-axis over/under-rotation signs for one noise realization.
 *
 * The sign of a miscalibration is a property of the DEVICE, not of each
 * individual gate: a qubit that over-rotates does so every time. Drawing the
 * sign once per realization and holding it fixed is what makes the error
 * systematic, so it accumulates coherently (amplitude ~ n·eps, and therefore
 * infidelity ~ n²·eps²) over the n gates on that qubit.
 *
 * Re-drawing per gate would instead produce a random walk whose ensemble
 * average is exactly the phase-flip channel with probability p = sin²(eps/2)
 * -- i.e. nothing beyond set_dephasing(p), and with none of the coherent
 * accumulation this model exists to capture.
 *
 * The body-diagonal rotation and the per-axis Rx/Ry/Rz rotations are separate
 * miscalibrations, so each gets its own signs: sharing them would lock the
 * sign of Rx to the x component of the diagonal, and so on.
 */
class CoherentSigns
{
  public:
    explicit CoherentSigns(std::mt19937 &rng) : rng_(&rng)
    {
    }

    /// Rx/Ry/Rz signs for qubit q, drawn on first use and stable thereafter.
    const std::array<double, 3> &axes(int q)
    {
        return draw_once_(axis_signs_, q);
    }

    /// Body-diagonal direction signs for qubit q, drawn independently of axes().
    const std::array<double, 3> &diagonal(int q)
    {
        return draw_once_(diagonal_signs_, q);
    }

  private:
    const std::array<double, 3> &draw_once_(std::unordered_map<int, std::array<double, 3>> &signs, int q)
    {
        auto it = signs.find(q);
        if (it != signs.end())
            return it->second;

        std::bernoulli_distribution sign_dist(0.5);
        std::array<double, 3> drawn = {sign_dist(*rng_) ? 1.0 : -1.0, sign_dist(*rng_) ? 1.0 : -1.0, sign_dist(*rng_) ? 1.0 : -1.0};
        return signs.emplace(q, drawn).first->second;
    }

    std::mt19937 *rng_;
    std::unordered_map<int, std::array<double, 3>> axis_signs_;
    std::unordered_map<int, std::array<double, 3>> diagonal_signs_;
};

/**
 * Rotation by `angle` about the body diagonal n = sign/√3, as one U gate.
 *
 * R_n(ε) = cos(ε/2)·I - i·sin(ε/2)·(n·σ) = e^{iγ}·U(θ, φ, λ) in the Qiskit
 * U convention. Its Pauli twirl puts sin²(ε/2)·n_k² = sin²(ε/2)/3 on each of
 * X, Y and Z whatever the signs, so every realization matches DEPOLARIZE1.
 */
inline std::shared_ptr<Circuits::UGate<>> diagonal_rotation_gate_(Types::qubit_t q, double angle, const std::array<double, 3> &sign)
{
    const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
    const double c = std::cos(angle / 2.0);
    const double sx = std::sin(angle / 2.0) * sign[0] * inv_sqrt3;
    const double sy = std::sin(angle / 2.0) * sign[1] * inv_sqrt3;
    const double sz = std::sin(angle / 2.0) * sign[2] * inv_sqrt3;

    // R = [[c - i·sz, -sy - i·sx], [sy - i·sx, c + i·sz]]; match it entrywise.
    const double gamma = std::atan2(-sz, c);
    const double theta = 2.0 * std::atan2(std::hypot(sx, sy), std::hypot(c, sz));
    const double phi = std::atan2(-sx, sy) - gamma;
    const double lambda = std::atan2(sx, sy) - gamma;
    return std::make_shared<Circuits::UGate<>>(q, theta, phi, lambda, gamma);
}

/// Append the coherent over/under-rotations configured for a qubit.
template <class Model>
inline void inject_coherent_rotations_(std::shared_ptr<Circuits::Circuit<double>> &out, const Model &nm, Types::qubit_t q, CoherentSigns &signs)
{
    const auto *cn = nm.get_coherent(static_cast<int>(q));
    if (!cn)
        return;

    if (std::abs(cn->diag) > 1e-15)
        out->AddOperation(diagonal_rotation_gate_(q, cn->diag, signs.diagonal(static_cast<int>(q))));
    if (std::abs(cn->rx) <= 1e-15 && std::abs(cn->ry) <= 1e-15 && std::abs(cn->rz) <= 1e-15)
        return;

    const auto &sign = signs.axes(static_cast<int>(q));
    if (std::abs(cn->rx) > 1e-15)
        out->AddOperation(std::make_shared<Circuits::RxGate<>>(q, sign[0] * cn->rx));
    if (std::abs(cn->ry) > 1e-15)
        out->AddOperation(std::make_shared<Circuits::RyGate<>>(q, sign[1] * cn->ry));
    if (std::abs(cn->rz) > 1e-15)
        out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, sign[2] * cn->rz));
}

/**
 * Inject coherent rotation noise into a circuit copy.
 *
 * After each gate, for every affected qubit with coherent noise parameters,
 * a rotation by θd about the body diagonal (±1, ±1, ±1)/√3 and then rotation
 * gates Rx(±θx), Ry(±θy), Rz(±θz) are applied. The ± sign is drawn once per
 * qubit and axis for the whole circuit, modelling a systematic
 * over/under-rotation (see CoherentSigns).
 *
 * This produces a SINGLE deterministic noisy circuit that should be run
 * for all shots — unlike Pauli noise where each shot samples independently.
 * For richer statistics, call this multiple times with different RNG states
 * and average the results (like noisy_execute does with noise_realizations);
 * that ensemble is what averages over the sign of the miscalibration.
 *
 * Circuit-level channels (e.g. translated Stim noise) are sampled to one Pauli
 * per realization here; inject_coherent_noise_exact keeps them as channels
 * for density-matrix/MPO backends. The rotation signs are sampled either way.
 *
 * @param circ  Input circuit (not modified).
 * @param nm    NoiseModel with coherent noise parameters set.
 * @param rng   Random number generator for sign sampling.
 * @return New circuit with coherent rotation gates inserted.
 */
template <class Model>
inline std::shared_ptr<Circuits::Circuit<double>> inject_coherent_noise_impl_(const std::shared_ptr<Circuits::Circuit<double>> &circ, const Model &nm,
                                                                              std::mt19937 &rng, bool exact_channels,
                                                                              const InjectionCircuitInfo *info = nullptr, bool runtime_channels = false)
{
    auto out = std::make_shared<Circuits::Circuit<double>>();
    out->SetGlobalPhase(circ->GetGlobalPhase());
    CoherentSigns signs(rng);
    const auto &operations = circ->GetOperations();
    Types::qubits_vector scratch;

    for (size_t index = 0; index < operations.size(); ++index)
    {
        const auto &op = operations[index];
        // Circuit-level channels are sampled here and applied exactly on DM/MPO.
        if (!exact_channels && op->GetType() == Circuits::OperationType::kQuantumChannel && !keeps_runtime_channel_(op, runtime_channels))
        {
            append_sampled_channel_(out, op, rng);
            continue;
        }
        out->AddOperation(carry_operation_(op, info));

        if (op->GetType() != Circuits::OperationType::kGate || op->IsNoiseless())
            continue;

        for (auto q : info ? info->affected[index] : (scratch = op->AffectedQubits()))
            inject_coherent_rotations_(out, nm, q, signs);
    }
    keep_circuit_width_(out, circ, info, exact_channels);
    return out;
}

inline std::shared_ptr<Circuits::Circuit<double>> inject_coherent_noise(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm,
                                                                        std::mt19937 &rng)
{
    return inject_coherent_noise_impl_(circ, nm, rng, false);
}

/** Coherent rotations, with circuit-level channels kept exact for DM/MPO execution. */
inline std::shared_ptr<Circuits::Circuit<double>> inject_coherent_noise_exact(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm,
                                                                              std::mt19937 &rng)
{
    return inject_coherent_noise_impl_(circ, nm, rng, true);
}

/**
 * Inject time-correlated (OU → AR(1)) dephasing noise into a circuit copy.
 *
 * Each qubit with correlated noise parameters gets an independent AR(1)
 * trajectory: y[k] = φ·y[k-1] + η[k], η ~ N(0, σ_η²).
 * After each gate affecting qubit q, an Rz(y[k]) rotation is injected.
 *
 * Unlike coherent noise (fixed amplitude, random sign), correlated noise
 * produces time-varying amplitudes with temporal correlations governed by φ.
 * A single OU process has a Lorentzian spectrum. More general AR(1)
 * parameters can be used phenomenologically, but do not by themselves model
 * a full 1/f spectrum.
 *
 * The inject_after_1q and inject_after_2q flags on each qubit's
 * CorrelatedNoise control whether noise is injected after single-qubit
 * and/or multi-qubit gates respectively.
 *
 * @param circ  Input circuit (not modified).
 * @param nm    NoiseModel with correlated noise parameters set.
 * @param rng   Random number generator for AR(1) driving noise.
 * @return New circuit with correlated Rz gates inserted.
 */
inline std::shared_ptr<Circuits::Circuit<double>> inject_correlated_noise(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm,
                                                                          std::mt19937 &rng)
{
    auto out = std::make_shared<Circuits::Circuit<double>>();
    out->SetGlobalPhase(circ->GetGlobalPhase());
    std::normal_distribution<double> normal(0.0, 1.0);

    // Per-qubit multi-band AR(1) state: current y value per band
    std::unordered_map<int, std::vector<double>> state;

    for (const auto &op : circ->GetOperations())
    {
        if (op->GetType() == Circuits::OperationType::kQuantumChannel)
        {
            append_sampled_channel_(out, op, rng);
            continue;
        }
        out->AddOperation(op->Clone());

        if (op->GetType() == Circuits::OperationType::kDelay)
        {
            auto delay_op = std::dynamic_pointer_cast<Circuits::Delay<double>>(op);
            double tau = delay_op ? delay_op->GetDuration() : 0.0;
            if (tau <= 1e-15)
                continue;
            auto affected = op->AffectedQubits();
            for (auto q : affected)
            {
                int qi = static_cast<int>(q);
                const auto *cn = nm.get_correlated(qi);
                if (!cn || cn->bands.empty())
                    continue;

                auto &bands_state = state[qi];
                if (bands_state.empty())
                {
                    bands_state.resize(cn->bands.size());
                    for (size_t b = 0; b < cn->bands.size(); ++b)
                    {
                        bands_state[b] = cn->bands[b].stationary_init ? cn->bands[b].sigma_stat * normal(rng) : 0.0;
                    }
                }

                double phase_total = 0.0;
                for (size_t b = 0; b < cn->bands.size(); ++b)
                {
                    const auto &band = cn->bands[b];
                    auto [y_tau, delta_phi] = integrate_ou_band_delay_(band, bands_state[b], tau, rng);
                    bands_state[b] = y_tau;
                    phase_total += delta_phi;
                }

                if (std::abs(phase_total) > 1e-18)
                {
                    out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, phase_total));
                }
            }
            continue;
        }

        if (op->GetType() != Circuits::OperationType::kGate || op->IsNoiseless())
            continue;

        auto affected = op->AffectedQubits();
        bool is_multiq = affected.size() >= 2;

        for (auto q : affected)
        {
            int qi = static_cast<int>(q);
            const auto *cn = nm.get_correlated(qi);
            if (!cn || cn->bands.empty())
                continue;

            auto &bands_state = state[qi];
            if (bands_state.empty())
            {
                bands_state.resize(cn->bands.size());
                for (size_t b = 0; b < cn->bands.size(); ++b)
                {
                    bands_state[b] = cn->bands[b].stationary_init ? cn->bands[b].sigma_stat * normal(rng) : 0.0;
                }
            }

            double y_total = 0.0;
            for (size_t b = 0; b < cn->bands.size(); ++b)
            {
                const auto &band = cn->bands[b];
                double y_b = band.phi * bands_state[b] + band.sigma_eta * normal(rng);
                bands_state[b] = y_b;
                if (!is_multiq && !band.inject_after_1q)
                    continue;
                if (is_multiq && !band.inject_after_2q)
                    continue;
                y_total += y_b;
            }

            // Inject Rz(y_total)
            if (std::abs(y_total) > 1e-18)
            {
                out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, y_total));
            }
        }
    }
    keep_circuit_width_(out, circ);
    return out;
}

/**
 * Inject ALL configured noise types into a circuit in physical order:
 *   1. Correlated dephasing (time-correlated OU/AR(1) noise)
 *   2. Coherent over-rotations (systematic gate errors)
 *   3. Spectator-Z crosstalk
 *   4. T1 amplitude damping, T1/T2 thermal relaxation, phase damping
 *   5. Pauli noise
 *   6. Gate-type-specific Pauli noise
 *   7. Additional exact CPTP channels (on density-matrix/MPO backends)
 *   8. Two-qubit depolarizing
 *
 * This is the "realistic" noise injection that combines every layer.
 * Only noise types that have been configured on the NoiseModel are applied.
 */
template <class Model>
inline std::shared_ptr<Circuits::Circuit<double>> inject_combined_noise_impl_(const std::shared_ptr<Circuits::Circuit<double>> &circ, const Model &nm,
                                                                              std::mt19937 &rng, bool exact_channels,
                                                                              const InjectionCircuitInfo *info = nullptr, bool runtime_channels = false)
{
    nm.EnsureNoT1ThermalStack();
    if (!exact_channels && !runtime_channels && nm.has_additional_quantum_channels())
        throw std::invalid_argument("Generalized amplitude damping, correlated phase flips and arbitrary "
                                    "Kraus channels require a density-matrix or MPO exact-noise backend, or a channel-capable Pauli "
                                    "propagator, or a backend that samples channels from its state (QCSim path integral, statevector, matrix product "
                                    "state)");

    auto out = std::make_shared<Circuits::Circuit<double>>();
    out->SetGlobalPhase(circ->GetGlobalPhase());
    ExactChannelMemo memo;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    CoherentSigns coherent_signs(rng);                       // systematic, per realization
    std::unordered_map<int, std::vector<double>> corr_state; // multi-band state per qubit
    const auto &operations = circ->GetOperations();
    Types::qubits_vector scratch;

    for (size_t index = 0; index < operations.size(); ++index)
    {
        const auto &op = operations[index];
        // Circuit-level channels are sampled here and applied exactly on DM/MPO.
        if (!exact_channels && op->GetType() == Circuits::OperationType::kQuantumChannel && !keeps_runtime_channel_(op, runtime_channels))
        {
            append_sampled_channel_(out, op, rng);
            continue;
        }
        out->AddOperation(carry_operation_(op, info));

        if (op->GetType() == Circuits::OperationType::kDelay)
        {
            auto delay_op = std::dynamic_pointer_cast<Circuits::Delay<double>>(op);
            double tau = delay_op ? delay_op->GetDuration() : 0.0;
            if (tau <= 1e-15)
                continue;
            const auto &affected = info ? info->affected[index] : (scratch = op->AffectedQubits());
            for (auto q : affected)
            {
                int qi = static_cast<int>(q);
                // 1. Correlated noise during delay
                const auto *crn = nm.get_correlated(qi);
                if (crn && !crn->bands.empty())
                {
                    auto &bands_state = corr_state[qi];
                    if (bands_state.empty())
                    {
                        bands_state.resize(crn->bands.size());
                        for (size_t b = 0; b < crn->bands.size(); ++b)
                        {
                            bands_state[b] = crn->bands[b].stationary_init ? crn->bands[b].sigma_stat * normal_dist(rng) : 0.0;
                        }
                    }
                    double phase_total = 0.0;
                    for (size_t b = 0; b < crn->bands.size(); ++b)
                    {
                        const auto &band = crn->bands[b];
                        auto [y_tau, delta_phi] = integrate_ou_band_delay_(band, bands_state[b], tau, rng);
                        bands_state[b] = y_tau;
                        phase_total += delta_phi;
                    }
                    if (std::abs(phase_total) > 1e-18)
                    {
                        out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, phase_total));
                    }
                }

                // 2. Idle noise: thermal relaxation and detuning
                const auto *idle = nm.get_idle_noise(qi);
                if (idle)
                {
                    if (exact_channels ||
                        (runtime_channels && !ThermalRelaxation{tau, idle->t1, idle->t2, idle->excited_population}.sampled_realization_is_exact()))
                    {
                        out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(
                            Types::qubits_vector{q}, memo.ThermalRelaxation(tau, idle->t1, idle->t2, idle->excited_population)));
                    }
                    else
                    {
                        ThermalRelaxation tr{tau, idle->t1, idle->t2, idle->excited_population};
                        double p_decay = tr.decay_probability();
                        if (p_decay > 0.0 && dist(rng) < p_decay)
                        {
                            out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
                            if (idle->excited_population > 0.0 && dist(rng) < idle->excited_population)
                            {
                                out->AddOperation(std::make_shared<Circuits::XGate<>>(q));
                            }
                        }
                        else
                        {
                            double p_z = tr.phase_flip_probability();
                            if (p_z > 0.0 && dist(rng) < p_z)
                            {
                                out->AddOperation(std::make_shared<Circuits::ZGate<>>(q));
                            }
                        }
                    }

                    if (std::abs(idle->detuning_hz) > 1e-12)
                    {
                        double detuning_angle = 2.0 * M_PI * idle->detuning_hz * tau;
                        out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, detuning_angle));
                    }
                }
            }
            continue;
        }

        if (op->GetType() != Circuits::OperationType::kGate || op->IsNoiseless())
            continue;

        const auto &affected = info ? info->affected[index] : (scratch = op->AffectedQubits());
        // Gates on two or more qubits take the "2Q" gate-type layers; pair
        // channels need exactly two (see inject_noise_impl_).
        const bool is_multiq = affected.size() >= 2;

        // Helper: check if qubit is in the affected set
        auto is_affected = [&affected](int q) {
            for (auto aq : affected)
                if (static_cast<int>(aq) == q)
                    return true;
            return false;
        };

        // ── 1. Correlated (time-correlated) dephasing on affected qubits ──
        for (auto q : affected)
        {
            int qi = static_cast<int>(q);
            const auto *crn = nm.get_correlated(qi);
            if (!crn || crn->bands.empty())
                continue;

            auto &bands_state = corr_state[qi];
            if (bands_state.empty())
            {
                bands_state.resize(crn->bands.size());
                for (size_t b = 0; b < crn->bands.size(); ++b)
                {
                    bands_state[b] = crn->bands[b].stationary_init ? crn->bands[b].sigma_stat * normal_dist(rng) : 0.0;
                }
            }

            double y_total = 0.0;
            for (size_t b = 0; b < crn->bands.size(); ++b)
            {
                const auto &band = crn->bands[b];
                double y_b = band.phi * bands_state[b] + band.sigma_eta * normal_dist(rng);
                bands_state[b] = y_b;
                if (!is_multiq && !band.inject_after_1q)
                    continue;
                if (is_multiq && !band.inject_after_2q)
                    continue;
                y_total += y_b;
            }

            if (std::abs(y_total) > 1e-18)
            {
                out->AddOperation(std::make_shared<Circuits::RzGate<>>(q, y_total));
            }
        }

        // ── 2. Coherent over-rotations on affected qubits ──
        for (auto q : affected)
            inject_coherent_rotations_(out, nm, q, coherent_signs);

        // ── 3. Crosstalk: Rz on spectator neighbors ──
        // Accumulate crosstalk from all affected qubits, then apply once
        // per spectator (avoids double-counting).
        std::unordered_map<int, double> spectator_rotations;
        for (auto q : affected)
        {
            const auto *xt = nm.get_crosstalk_neighbors(static_cast<int>(q));
            if (!xt)
                continue;
            for (const auto &[neighbor, strength] : *xt)
            {
                if (!is_affected(neighbor))
                    spectator_rotations[neighbor] += strength;
            }
        }
        for (const auto &[spectator, total] : spectator_rotations)
        {
            out->AddOperation(std::make_shared<Circuits::RzGate<>>(static_cast<Types::qubit_t>(spectator), total));
        }

        // ── 4. T1 amplitude damping (exact channel or legacy reset sample) ──
        for (auto q : affected)
        {
            double gamma = nm.get_t1_for_gate(static_cast<int>(q), is_multiq);
            if (exact_channels || runtime_channels)
            {
                if (gamma != 0.0)
                    out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q}, memo.AmplitudeDamping(gamma)));
            }
            else if (gamma > 0 && dist(rng) < gamma)
            {
                out->AddOperation(std::make_shared<Circuits::Reset<>>(Types::qubits_vector{q}));
            }

            // T1/T2 thermal relaxation and phase damping. Both are driven from the
            // same physical parameters on either backend, so the coherence decay
            // matches; see inject_thermal_relaxation_.
            inject_thermal_relaxation_(out, nm, q, is_multiq, exact_channels, dist, rng, runtime_channels);
            inject_phase_damping_(out, nm, q, exact_channels, dist, rng);
        }

        // ── 5. Pauli (incoherent) noise — "all gates" channel ──
        for (auto q : affected)
        {
            const auto *qn = nm.get(static_cast<int>(q));
            if (qn)
            {
                if (exact_channels)
                    inject_1q_pauli_exact_(out, q, *qn, memo);
                else
                    inject_1q_pauli_(out, q, *qn, dist, rng);
            }
        }

        // ── 6. Gate-type-specific Pauli noise ──
        for (auto q : affected)
        {
            const auto *qn_gate = is_multiq ? nm.get_2q_gate_noise(static_cast<int>(q)) : nm.get_1q_gate_noise(static_cast<int>(q));
            if (qn_gate)
            {
                if (exact_channels)
                    inject_1q_pauli_exact_(out, q, *qn_gate, memo);
                else
                    inject_1q_pauli_(out, q, *qn_gate, dist, rng);
            }
        }

        // ── 7. Additional exact CPTP channels ──
        if ((exact_channels || runtime_channels) && nm.has_additional_quantum_channels())
            inject_additional_exact_channels_(out, nm, affected);

        // ── 8. Two-qubit depolarizing (correlated 2Q Pauli channel) ──
        if (affected.size() == 2)
        {
            auto q1 = affected[0];
            auto q2 = affected[1];
            double p2q = info ? info->depolarizing_2q[index] : nm.get_2q_depolarizing(static_cast<int>(q1), static_cast<int>(q2));
            if (exact_channels)
            {
                if (p2q != 0.0)
                    out->AddOperation(std::make_shared<Circuits::QuantumChannelOperation<>>(Types::qubits_vector{q1, q2}, memo.TwoQubitDepolarizing(p2q)));
            }
            else if (p2q > 0)
            {
                inject_2q_depol_(out, q1, q2, p2q, dist, rng);
            }
        }
    }
    keep_circuit_width_(out, circ, info, exact_channels);
    return out;
}

inline std::shared_ptr<Circuits::Circuit<double>> inject_combined_noise(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm,
                                                                        std::mt19937 &rng)
{
    return inject_combined_noise_impl_(circ, nm, rng, false);
}

/**
 * Attach the model's per-qubit readout rates to every measurement in the
 * circuit, so the flip happens when the bit is written -- using the rates of
 * the qubit that was read, whatever classical bit it lands in.
 *
 * Readout rates are keyed by qubit while a counts bitstring is keyed by
 * classical bit; the two only coincide for measure_all()-style identity maps
 * on a register no wider than the qubit count. Attaching to the operation is
 * what makes mid-circuit, repeated, permuted and partial measurements correct.
 *
 * Rates already on a measurement, such as a translated Stim M(p), are kept:
 * the model's flip is composed after them as a second classical channel. So
 * call this exactly once per noise-injected circuit. Measurements wrapped in a
 * ConditionalMeasurement are covered. The rates then travel with the
 * operation through Clone/Remap and the circuit's measurement merging and
 * reordering.
 */
inline void attach_readout_error(const std::shared_ptr<Circuits::Circuit<double>> &circuit, const NoiseModel &nm)
{
    if (!circuit || !nm.has_readout_error())
        return;

    auto attach = [&](Circuits::MeasurementOperation<> &m) {
        const auto &qs = m.GetQubits();
        std::vector<Circuits::ReadoutRates> rates = m.GetReadout();
        rates.resize(qs.size());
        bool any = false;

        for (size_t k = 0; k < qs.size(); ++k)
        {
            const auto *re = nm.get_readout_error(static_cast<int>(qs[k]));
            if (!re)
                continue;
            const auto own = rates[k];
            rates[k] = Circuits::ReadoutRates{own.p_meas1_prep0 * (1.0 - re->p_meas0_prep1) + (1.0 - own.p_meas1_prep0) * re->p_meas1_prep0,
                                              own.p_meas0_prep1 * (1.0 - re->p_meas1_prep0) + (1.0 - own.p_meas0_prep1) * re->p_meas0_prep1};
            any = any || re->p_meas1_prep0 > 0.0 || re->p_meas0_prep1 > 0.0;
        }

        if (any)
            m.SetReadout(std::move(rates));
    };

    for (const auto &op : circuit->GetOperations())
    {
        switch (op->GetType())
        {
        case Circuits::OperationType::kMeasurement:
            attach(*std::static_pointer_cast<Circuits::MeasurementOperation<>>(op));
            break;
        case Circuits::OperationType::kConditionalMeasurement: {
            auto cond = std::static_pointer_cast<Circuits::IConditionalOperation<>>(op);
            attach(*std::static_pointer_cast<Circuits::MeasurementOperation<>>(cond->GetOperation()));
            break;
        }
        default:
            break;
        }
    }
}

/**
 * Insert exact CPTP operations for Pauli, T1, phase/thermal damping, custom
 * Kraus and two-qubit correlated layers, while retaining sampled unitary
 * trajectories for coherent and temporally correlated layers.
 */
inline std::shared_ptr<Circuits::Circuit<double>> inject_combined_noise_exact(const std::shared_ptr<Circuits::Circuit<double>> &circ, const NoiseModel &nm,
                                                                              std::mt19937 &rng)
{
    return inject_combined_noise_impl_(circ, nm, rng, true);
}

/**
 * Drop crosstalk rotations on spectators an executor does not keep:
 * `kept(q)` says whether qubit q belongs to its register. A qubit the circuit
 * never touches stays in |0>, so when every operation on it is a single-qubit
 * Rz, each one only multiplies the state by a global phase and removing them
 * leaves every probability and expectation unchanged. Any other operation on
 * such a qubit is rejected with `message(q)`.
 */
template <class Kept, class Message>
inline std::shared_ptr<Circuits::Circuit<double>> drop_spectator_phases_if(const std::shared_ptr<Circuits::Circuit<double>> &noisy, const Kept &kept,
                                                                           const Message &message)
{
    auto out = std::make_shared<Circuits::Circuit<double>>();
    out->SetGlobalPhase(noisy->GetGlobalPhase());
    for (const auto &op : noisy->GetOperations())
    {
        const auto qubits = op->AffectedQubits();
        const auto dropped = std::find_if(qubits.begin(), qubits.end(), [&kept](Types::qubit_t q) { return !kept(q); });
        if (dropped == qubits.end())
        {
            out->AddOperation(op);
            continue;
        }
        const bool phase = qubits.size() == 1 && op->GetType() == Circuits::OperationType::kGate &&
                           std::static_pointer_cast<Circuits::IQuantumGate<double>>(op)->GetGateType() == Circuits::QuantumGateType::kRzGateType;
        if (!phase)
            throw std::invalid_argument(message(*dropped));
        out->SetGlobalPhase(out->GetGlobalPhase() - 0.5 * std::static_pointer_cast<Circuits::RzGate<>>(op)->GetTheta());
    }
    return out;
}

/**
 * Drop crosstalk rotations on spectators at or above `width` from a
 * realization, for an executor whose register is fixed at `width` qubits.
 * When every operation on such a qubit is a single-qubit Rz, the qubit stays
 * in |0> and each Rz on it only multiplies the state by a global phase, so
 * removing them leaves every probability and expectation unchanged. Any other
 * operation there cannot be dropped and is rejected.
 */
inline std::shared_ptr<Circuits::Circuit<double>> drop_outside_spectator_phases(const std::shared_ptr<Circuits::Circuit<double>> &noisy, size_t width)
{
    const auto message = [width](Types::qubit_t q) {
        return "Noise acts on qubit " + std::to_string(q) + " outside the " + std::to_string(width) + "-qubit register";
    };
    return drop_spectator_phases_if(
        noisy, [width](Types::qubit_t q) { return q < width; }, message);
}

/**
 * Repeated noise injection into one circuit, for realization loops.
 *
 * Model answers per qubit, each operation's qubits, pair probabilities and the
 * width bookkeeping are resolved once. Every method returns exactly what the
 * named free function returns for the same circuit, model and RNG state, and
 * leaves the RNG in the same state: both run the same injector code, which
 * reads the cached values instead of querying again. The circuit and model
 * must outlive the plan and must not change while it is used.
 *
 * Unlike the free functions, a realization shares the source's plain gates,
 * delays, no-ops, resets and channels (share_or_clone_) to save one copy per
 * operation per realization. Realizations are for execution: treat them as
 * read-only, since editing a shared gate edits the source circuit.
 */
class NoiseInjectionPlan
{
  public:
    // runtime_channels: the backend samples quantum channels from its state,
    // so sampled realizations keep the channels that have no exact sampled
    // lowering (relaxation with T2 > T1, amplitude damping, Kraus maps) as
    // channel operations instead of approximating or rejecting them.
    // chain_order: the backend is a tensor chain whose work follows the order
    // of the operations, so every realization is returned in the order of
    // Circuits::ChainOrdered for that kind of chain.
    NoiseInjectionPlan(std::shared_ptr<Circuits::Circuit<double>> circuit, const NoiseModel &model, bool runtime_channels = false,
                       Circuits::ChainOrder chain_order = Circuits::ChainOrder::kNone)
        : circuit_(Required(std::move(circuit))), model_(&model), cache_(model, std::min<size_t>(circuit_->GetMaxQubitIndex() + 1, kMaxCachedQubits)),
          info_(*circuit_, model), runtime_channels_(runtime_channels), chain_order_(chain_order)
    {
    }

    bool RuntimeChannels() const noexcept
    {
        return runtime_channels_;
    }

    // For a plan built before the backend that runs it was known.
    void KeepRuntimeChannels(bool keep, Circuits::ChainOrder chain_order = Circuits::ChainOrder::kNone) noexcept
    {
        runtime_channels_ = keep;
        chain_order_ = chain_order;
    }

    const std::shared_ptr<Circuits::Circuit<double>> &circuit() const noexcept
    {
        return circuit_;
    }

    /// Qubits a realization can touch: the circuit's register, extended by
    /// any crosstalk spectator beyond it. Spectator indices can be sparse, so
    /// an executor with a fixed register keeps the circuit's width and, when
    /// this exceeds it, drops the rotations beyond it
    /// (drop_outside_spectator_phases) instead of allocating up to here.
    size_t RegisterWidth() const noexcept
    {
        return info_.reach + 1;
    }

    /// Qubits crosstalk can rotate after a noisy gate, sorted and unique. The
    /// network executor compacts a realization to the circuit's qubits plus
    /// those, so its memory follows their count, not RegisterWidth().
    const std::vector<size_t> &Spectators() const noexcept
    {
        return info_.spectators;
    }

    const NoiseModel &model() const noexcept
    {
        return *model_;
    }

    /// inject_noise(circuit, model, rng).
    std::shared_ptr<Circuits::Circuit<double>> Pauli(std::mt19937 &rng) const
    {
        return Ordered(inject_noise_impl_(circuit_, cache_, rng, false, &info_, runtime_channels_));
    }

    /// inject_exact_noise(circuit, model): draws no randomness from the caller.
    std::shared_ptr<Circuits::Circuit<double>> ExactPauli() const
    {
        std::mt19937 unused;
        return Ordered(inject_noise_impl_(circuit_, cache_, unused, true, &info_));
    }

    /// inject_coherent_noise / inject_coherent_noise_exact(circuit, model, rng).
    std::shared_ptr<Circuits::Circuit<double>> Coherent(std::mt19937 &rng, bool exact_channels) const
    {
        return Ordered(inject_coherent_noise_impl_(circuit_, cache_, rng, exact_channels, &info_, runtime_channels_));
    }

    /// inject_combined_noise / inject_combined_noise_exact(circuit, model, rng).
    std::shared_ptr<Circuits::Circuit<double>> Combined(std::mt19937 &rng, bool exact_channels) const
    {
        return Ordered(inject_combined_noise_impl_(circuit_, cache_, rng, exact_channels, &info_, runtime_channels_));
    }

    /// attach_readout_error(noisy, model).
    void AttachReadout(const std::shared_ptr<Circuits::Circuit<double>> &noisy) const
    {
        attach_readout_error(noisy, *model_);
    }

  private:
    // Sparse or global qubit IDs above this are answered by the model itself.
    static constexpr size_t kMaxCachedQubits = size_t{1} << 14;

    static std::shared_ptr<Circuits::Circuit<double>> Required(std::shared_ptr<Circuits::Circuit<double>> circuit)
    {
        if (!circuit)
            throw std::invalid_argument("Noise injection requires a circuit");
        return circuit;
    }

    std::shared_ptr<Circuits::Circuit<double>> Ordered(std::shared_ptr<Circuits::Circuit<double>> noisy) const
    {
        return chain_order_ == Circuits::ChainOrder::kNone ? noisy : Circuits::ChainOrdered(noisy, chain_order_);
    }

    std::shared_ptr<Circuits::Circuit<double>> circuit_;
    const NoiseModel *model_;
    NoiseModelCache cache_;
    InjectionCircuitInfo info_;
    bool runtime_channels_ = false;
    Circuits::ChainOrder chain_order_ = Circuits::ChainOrder::kNone;
};

} // namespace noise
