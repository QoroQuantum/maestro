#pragma once

// Plain C ABI data types, also shared by dynamic loaders without importing
// the exported function declarations.
#include <stdint.h>

typedef struct MaestroGateFusionStatistics
{
    uint64_t submittedGates;
    uint64_t backendGates;
    uint64_t fusedBlocks;
} MaestroGateFusionStatistics;

// Optional fields are meaningful only when the corresponding has* flag
// is set. A measured zero is distinct from an unavailable diagnostic.
typedef struct MaestroTensorStatistics
{
    uint64_t batchedGates;
    int hasSquaredNorm;
    double squaredNorm;
    int hasSamplingExcursion;
    double samplingExcursion;
    int hasCacheUsageBytes;
    uint64_t cacheUsageBytes;
    int hasLastSvdAlgorithm;
    int lastSvdAlgorithm;
    int observingCuts;
    uint64_t cuts, truncatedCuts, incompleteCuts;
    double sumDiscardedWeight, maxDiscardedWeight;
    int hasPeakBond;
    uint64_t peakBond;
} MaestroTensorStatistics;
