#pragma once

#include <cuda_runtime.h>

namespace physics {

    struct GPUCollisionPair {
        int indexA;
        int indexB;
        float3 normal;
        float penetration;
    };

    __global__ void DetectCollisionsKernel(const float3* positions,
        const float3* sizes,
        int numObjects,
        GPUCollisionPair* outPairs,
        int* outPairCount,
        int maxPairs);

} 