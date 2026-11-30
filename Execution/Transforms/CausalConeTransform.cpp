#include "CausalConeTransform.h"
#include "ConeAnalysis.h"
#include "PauliCone.h"

#include "Circuit/Factory.h"
#include "Execution/SimulatorConfig.h"

#include <algorithm>
#include <cctype>

namespace MaestroExecution
{

namespace
{
// cx(a,b) rz(b,t) cx(a,b), the form rzz takes after parsing, becomes rz(a,t) rz(b,t) cp(a,b,-2t): equal up to a
// global phase and all diagonal, so tracing sees that these gates commute.
std::shared_ptr<Circuits::Circuit<double>> FoldZZRotations(const std::shared_ptr<Circuits::Circuit<double>> &circuit)
{
    using Circuits::QuantumGateType;
    const auto &ops = circuit->GetOperations();
    const auto gate_at = [&](size_t i) { return std::dynamic_pointer_cast<Circuits::IQuantumGate<double>>(ops[i]); };
    auto folded = std::make_shared<Circuits::Circuit<double>>();
    bool changed = false;
    for (size_t i = 0; i < ops.size(); ++i)
    {
        if (i + 2 < ops.size())
        {
            const auto first = gate_at(i), middle = gate_at(i + 1), last = gate_at(i + 2);
            if (first && middle && last && first->GetGateType() == QuantumGateType::kCXGateType && middle->GetGateType() == QuantumGateType::kRzGateType &&
                last->GetGateType() == QuantumGateType::kCXGateType && first->GetQubit(0) == last->GetQubit(0) && first->GetQubit(1) == last->GetQubit(1) &&
                middle->GetQubit(0) == first->GetQubit(1))
            {
                const auto control = first->GetQubit(0), target = first->GetQubit(1);
                const double angle = middle->GetParams()[0];
                folded->AddOperation(std::make_shared<Circuits::RzGate<double>>(control, angle));
                folded->AddOperation(std::make_shared<Circuits::RzGate<double>>(target, angle));
                folded->AddOperation(std::make_shared<Circuits::CPGate<double>>(control, target, -2 * angle));
                changed = true;
                i += 2;
                continue;
            }
        }
        folded->AddOperation(ops[i]);
    }
    return changed ? folded : circuit;
}
} // namespace

ConeSource PrepareConeSource(const std::shared_ptr<Circuits::Circuit<double>> &circuit, size_t width)
{
    ConeSource source;
    source.circuit = FoldZZRotations(circuit);
    const auto &operations = source.circuit->GetOperations();
    source.width = std::max(width, circuit->GetMaxQubitIndex() + 1);
    source.qubits.reserve(operations.size());
    for (const auto &op : operations)
        source.qubits.push_back(op->AffectedQubits());
    source.initial_identities = InitialIdentities(operations, source.width);
    return source;
}

PauliCone ReduceToCone(const ConeSource &source, const std::vector<std::string> &paulis, bool trace_resets)
{
    const auto &operations = source.circuit->GetOperations();
    size_t width = source.width;
    for (const auto &pauli : paulis)
        width = std::max(width, pauli.size());
    std::vector<bool> active(width, false);
    std::vector<uint64_t> x(width, 0), z(width, 0);
    for (const auto &pauli : paulis)
        for (size_t q = 0; q < pauli.size(); ++q)
        {
            const auto p = std::toupper(static_cast<unsigned char>(pauli[q]));
            x[q] |= p == 'X' || p == 'Y';
            z[q] |= p == 'Z' || p == 'Y';
            active[q] = (x[q] | z[q]) != 0;
        }

    PauliCone cone;
    for (size_t i = operations.size(); i-- > 0;)
    {
        const auto &op = operations[i];
        if (source.initial_identities[i])
            continue;
        const auto &qubits = source.qubits[i];
        if (!std::any_of(qubits.begin(), qubits.end(), [&](size_t q) { return (x[q] | z[q]) != 0; }))
            continue;
        if (!TracePauliOperation(op, x, z, trace_resets))
            continue;
        cone.operations.push_back(i);
        for (auto q : qubits)
            active[q] = true;
    }
    std::reverse(cone.operations.begin(), cone.operations.end());

    for (size_t q = 0; q < width; ++q)
        if (active[q])
            cone.mapping.emplace(q, cone.mapping.size());

    const bool remapped = std::any_of(cone.mapping.begin(), cone.mapping.end(), [](const auto &entry) { return entry.first != entry.second; });
    if (cone.operations.size() != operations.size() || remapped)
    {
        cone.circuit = std::make_shared<Circuits::Circuit<double>>();
        for (const auto i : cone.operations)
            cone.circuit->AddOperation(operations[i]->Remap(cone.mapping, {}));
    }
    else
        cone.circuit = source.circuit;

    for (const auto &pauli : paulis)
    {
        // Backends require at least one qubit, even for identity-only requests.
        std::string compact(std::max(size_t{1}, cone.mapping.size()), 'I');
        for (const auto &[original, mapped] : cone.mapping)
            if (original < pauli.size())
                compact[mapped] = pauli[original];
        cone.paulis.push_back(std::move(compact));
    }
    return cone;
}

std::string_view CausalConeTransform::Name() const
{
    return "CausalCone";
}

bool CausalConeTransform::IsApplicable(const TransformContext &ctx) const
{
    // Distributed layouts and shard counts refer to the original register.
    return ctx.config.enable_causal_cone_reduction && !Simulators::IsDistributedGpuSimulator(ctx.simulator_type);
}

void CausalConeTransform::Apply(TransformContext &ctx)
{
    auto &circuit = ctx.circuit;
    auto &paulis = ctx.observables;
    if (!CanTraceCone(circuit, paulis, HasEnsembleState(ctx.config), ctx.config.allow_reset_marginalization))
        return;

    size_t width = circuit->GetMaxQubitIndex() + 1;
    for (const auto &pauli : paulis)
        width = std::max(width, pauli.size());
    auto cone = ReduceToCone(PrepareConeSource(circuit, width), paulis, HasEnsembleState(ctx.config) || ctx.config.allow_reset_marginalization);
    circuit = std::move(cone.circuit);
    paulis = std::move(cone.paulis);
}

} // namespace MaestroExecution
