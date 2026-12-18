/* Compile, link and exercise every request symbol from a C consumer. */
#include "../maestrolib/Interface.h"
#include <string.h>

static int accepted(char *value)
{
    if (!value)
        return 0;
    const int valid = strstr(value, "\"ok\":true") != 0;
    FreeResult(value);
    return valid;
}

int maestro_request_c_header_test(void)
{
    MaestroGateFusionStatistics statistics = {0, 0, 0};
    MaestroTensorStatistics tensor = {0};
    tensor.batchedGates = 17;
    if (MaestroGetTensorStatistics(0, &tensor) || tensor.batchedGates != 17 || MaestroGetTensorStatistics(0, 0))
        return 0;
    if (GetGateFusionMaxQubits(0) || IsGateFusionEnabled(0) || GetGateFusionStatistics(0, &statistics) || ApplyGenericOneQubitGate(0, 0, 0) ||
        ApplyGenericTwoQubitGate(0, 0, 1, 0) || ApplyGenericThreeQubitGate(0, 0, 1, 2, 0))
        return 0;
    /* New typed MPO entry points must be usable by a plain C consumer. */
    if (MaestroProbabilityBits(0, 0, 0, 0) || MaestroDensityMatrixElementBits(0, 0, 0, 0, 0, 0) || MaestroDensityMatrixTrace(0, 0, 0) ||
        MaestroExpectationValueComplex(0, 0, 1, 0, 0) || MaestroExpectationValues(0, 0, 0, 0, 0) || MaestroExpectationValuesComplex(0, 0, 0, 1, 0, 0, 0) ||
        MaestroGetStateVector(0, 0, 0) || MaestroExpectationValueOperators(0, 0, 0, 0, 0, 0) || MaestroGetDensityMatrix(0, 1, 0, 0) ||
        MaestroApplyOperator(0, 0, 0, 0, 0) || MaestroMoveAtBeginningOfChain(0, 0, 0) || MaestroSampleCountsBits(0, 0, 0, 0, 0, 0, 0, 0) ||
        MaestroMeasureBits(0, 0, 0, 0))
        return 0;
    /* Channels on a simulator handle. */
    if (MaestroApplyKrausChannel(0, 0, 0, 0, 0) || MaestroSupportsQuantumChannels(0) || MaestroSamplesQuantumChannels(0) ||
        MaestroGetTrajectoryBlockStatistics(0, 0, 0))
        return 0;
    /* Packed shot rows and reference frame sampler handles. */
    if (MaestroCreateReferenceFrameSampler(0, 0) || MaestroReferenceFrameSamplerShape(0, 0, 0) || MaestroReferenceFrameSampleBits(0, 0, 0, 0, 0) ||
        MaestroReferenceFrameSampleCountsBits(0, 0, 0, 0, 0, 0, 0))
        return 0;
    MaestroDestroyReferenceFrameSampler(0);
    {
        char *rows = MaestroRunRequestSamples(0, 0, 0); /* a null request is an error envelope */
        if (!rows || accepted(rows))
            return 0;
    }
    const char *request = "{\"schema_version\":2,\"operation\":\"state_probability\",\"target_state\":\"1\",\"circuit\":{\"num_qubits\":1,\"source\":"
                          "\"OPENQASM 2.0; qreg q[1]; x q[0];\"}}";
    return accepted(MaestroGetCapabilitiesJson()) && accepted(MaestroValidateRequestJson(request)) && accepted(MaestroRunRequestJson(request)) &&
           accepted(MaestroFinalizeDistributedMpiGpuJson());
}
#ifdef MAESTRO_ABI_CONSUMER_MAIN
int main(void)
{
    return maestro_request_c_header_test() ? 0 : 1;
}
#endif
