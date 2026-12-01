#pragma once

#include "Export.h"
#include "ITransform.h"

namespace MaestroExecution
{
// A circuit prepared once for repeated cone tracing: per-operation qubits and
// the operations that are identities on |0...0>. cx rz cx (parsed rzz) is held as
// equivalent diagonal gates, equal up to a global phase.
struct ConeSource
{
    std::shared_ptr<Circuits::Circuit<double>> circuit;
    std::vector<Types::qubits_vector> qubits;
    std::vector<bool> initial_identities;
    size_t width = 0;
    bool normalized_zz = false;
};

// The reduced circuit of a set of observables, with the observables on the
// compact register. mapping sends original qubits to compact ones.
struct PauliCone
{
    std::shared_ptr<Circuits::Circuit<double>> circuit;
    std::vector<std::string> paulis;
    Circuits::Circuit<double>::BitMapping mapping;
    // Indices of the source operations the cone keeps, in circuit order.
    std::vector<size_t> operations;
};

// Some methods approximate after each gate or accept only a restricted gate
// set. Keep their original gates even when a different decomposition is exact.
bool CanNormalizeZZ(const SimulatorConfig &config);

// width is at least the circuit's register; wider observables are handled by ReduceToCone.
MAESTRO_TRANSFORM_API ConeSource PrepareConeSource(const std::shared_ptr<Circuits::Circuit<double>> &circuit, size_t width, bool normalize_zz = true);

// Traces the union of the cones of paulis (characters IXYZixyz only) backwards
// through a unitary circuit. The source circuit is returned unchanged when
// nothing is dropped or renumbered; a reduced copy otherwise.
MAESTRO_TRANSFORM_API PauliCone ReduceToCone(const ConeSource &source, const std::vector<std::string> &paulis, bool trace_resets);

// Trace the operation indices, mapping and compact Pauli words. The circuit
// stays empty until the batch planner needs an executable copy of this cone.
PauliCone TraceCone(const ConeSource &source, const std::vector<std::string> &paulis, bool trace_resets);
std::shared_ptr<Circuits::Circuit<double>> MaterializeCone(const ConeSource &source, const PauliCone &cone);

// The source has already passed CanTraceCone for these observables or a superset.
void ApplyPreparedCone(TransformContext &ctx, const ConeSource &source);
bool ApplyCausalCone(TransformContext &ctx, bool normalize_zz);

// One shared cone preserves batching and backend selection for all observables.
// Unsupported operations leave the circuit and observables unchanged.
class MAESTRO_TRANSFORM_API CausalConeTransform : public ITransform
{
  public:
    std::string_view Name() const override;
    bool IsApplicable(const TransformContext &ctx) const override;
    void Apply(TransformContext &ctx) override;
};
} // namespace MaestroExecution
