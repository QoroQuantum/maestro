#pragma once

#include "../Circuit/Circuit.h"
#include "../Execution/Transforms/Export.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace qasm
{
using ParameterBindings = std::unordered_map<std::string, double>;

MAESTRO_TRANSFORM_API std::shared_ptr<Circuits::Circuit<double>> ParseCircuit(const std::string &source);

// Independent parse tasks, with results in row order and indexed errors.
MAESTRO_TRANSFORM_API std::vector<std::shared_ptr<Circuits::Circuit<double>>> ParseCircuits(const std::vector<std::string> &sources, size_t max_workers = 0,
                                                                                            const std::vector<size_t> &input_indices = {});
MAESTRO_TRANSFORM_API std::vector<std::shared_ptr<Circuits::Circuit<double>>> ParseCircuits(const std::string &source,
                                                                                            const std::vector<ParameterBindings> &parameter_sets,
                                                                                            size_t max_workers = 0);
} // namespace qasm
