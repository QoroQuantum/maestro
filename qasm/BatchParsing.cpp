#include "BatchParsing.h"
#include "../Utils/Threads/RealizationWorkers.h"
#include "QasmCirc.h"

#include <stdexcept>

namespace qasm
{
namespace
{
using CircuitPtr = std::shared_ptr<Circuits::Circuit<double>>;

CircuitPtr CheckedCircuit(QasmToCirc<> &parser, CircuitPtr circuit)
{
    if (parser.Failed() || !circuit)
        throw std::invalid_argument("Failed to parse QASM string: " + parser.GetErrorMessage());
    return circuit;
}

template <typename Parse> std::vector<CircuitPtr> ParseRows(size_t count, size_t max_workers, Parse parse, const std::vector<size_t> &input_indices = {})
{
    if (max_workers > 1024)
        throw std::invalid_argument("max_workers must be <= 1024.");
    if (!input_indices.empty() && input_indices.size() != count)
        throw std::invalid_argument("input_indices must have one entry per QASM source.");
    std::vector<CircuitPtr> circuits(count);
    Utils::RunRealizations(
        count, max_workers, [](size_t i) { return i; },
        [&](size_t, size_t row, size_t) {
            QasmToCirc<> parser;
            try
            {
                circuits[row] = CheckedCircuit(parser, parse(parser, row));
            }
            catch (const std::invalid_argument &error)
            {
                throw std::invalid_argument("Failed to parse QASM at batch index " + std::to_string(input_indices.empty() ? row : input_indices[row]) + ": " +
                                            error.what());
            }
        });
    return circuits;
}
} // namespace

CircuitPtr ParseCircuit(const std::string &source)
{
    QasmToCirc<> parser;
    return CheckedCircuit(parser, parser.ParseAndTranslate(source));
}

std::vector<CircuitPtr> ParseCircuits(const std::vector<std::string> &sources, size_t max_workers, const std::vector<size_t> &input_indices)
{
    return ParseRows(
        sources.size(), max_workers, [&](QasmToCirc<> &parser, size_t row) { return parser.ParseAndTranslate(sources[row]); }, input_indices);
}

std::vector<CircuitPtr> ParseCircuits(const std::string &source, const std::vector<ParameterBindings> &parameter_sets, size_t max_workers)
{
    return ParseRows(parameter_sets.size(), max_workers,
                     [&](QasmToCirc<> &parser, size_t row) { return parser.ParseAndTranslateWithParams(source, parameter_sets[row]); });
}
} // namespace qasm
