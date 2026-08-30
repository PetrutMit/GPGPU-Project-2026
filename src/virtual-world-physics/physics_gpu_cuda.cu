#include "physics_gpu.h"

#include "physics_gpu.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace physics {

    __device__ inline bool BoxesOverlap(const float3& ca, const float3& sa,
        const float3& cb, const float3& sb,
        float3& normal, float& penetration) {
        float3 delta = make_float3(cb.x - ca.x, cb.y - ca.y, cb.z - ca.z);
        float3 overlap = make_float3((sa.x + sb.x) - fabsf(delta.x),
            (sa.y + sb.y) - fabsf(delta.y),
            (sa.z + sb.z) - fabsf(delta.z));
        if (overlap.x <= 0.0f || overlap.y <= 0.0f || overlap.z <= 0.0f) return false;

        if (overlap.x < overlap.y && overlap.x < overlap.z) {
            normal = make_float3(delta.x < 0.0f ? -1.0f : 1.0f, 0.0f, 0.0f);
            penetration = overlap.x;
        }
        else if (overlap.y < overlap.z) {
            normal = make_float3(0.0f, delta.y < 0.0f ? -1.0f : 1.0f, 0.0f);
            penetration = overlap.y;
        }
        else {
            normal = make_float3(0.0f, 0.0f, delta.z < 0.0f ? -1.0f : 1.0f);
            penetration = overlap.z;
        }
        return true;
    }

    __global__ void DetectCollisionsKernel(const float3* positions,
        const float3* sizes,
        int numObjects,
        GPUCollisionPair* outPairs,
        int* outPairCount,
        int maxPairs) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= numObjects) return;

        float3 ca = positions[i], sa = sizes[i];

        for (int j = i + 1; j < numObjects; ++j) {
            float3 normal; float penetration;
            if (BoxesOverlap(ca, sa, positions[j], sizes[j], normal, penetration)) {
                int slot = atomicAdd(outPairCount, 1);
                if (slot < maxPairs) {
                    outPairs[slot] = { i, j, normal, penetration };
                }
            }
        }
    }

    GPUCollisionDetector::GPUCollisionDetector() = default;

    GPUCollisionDetector::~GPUCollisionDetector() {
        if (d_positions) cudaFree(d_positions);
        if (d_sizes) cudaFree(d_sizes);
        if (d_pairCount) cudaFree(d_pairCount);
        if (d_pairsBuffer) cudaFree(d_pairsBuffer);
    }

    bool GPUCollisionDetector::Initialize() {
        int deviceCount = 0;
        cudaError_t err = cudaGetDeviceCount(&deviceCount);
        m_initialized = (err == cudaSuccess && deviceCount > 0);
        return m_initialized;
    }

    std::vector<CollisionInfo>
        GPUCollisionDetector::DetectCollisions(const std::vector<PhysicsObject>& objects) {
        if (!m_initialized || objects.empty()) return {};

        size_t n = objects.size();

        // (Re)aloca bufferele daca a crescut numarul de obiecte
        if (n > m_capacity) {
            if (d_positions) cudaFree(d_positions);
            if (d_sizes) cudaFree(d_sizes);
            d_positions = nullptr;
            d_sizes = nullptr;
            if (cudaMalloc(&d_positions, n * sizeof(float3)) != cudaSuccess ||
                cudaMalloc(&d_sizes, n * sizeof(float3)) != cudaSuccess) {
                throw std::runtime_error("cudaMalloc failed for position/size buffers");
            }
            m_capacity = n;
        }

        if (!d_pairCount) {
            if (cudaMalloc(&d_pairCount, sizeof(int)) != cudaSuccess) {
                throw std::runtime_error("cudaMalloc failed for pair counter");
            }
        }

        // maxPairs se leaga de m_capacity, nu de un n vechi, altfel kernelul
        // scrie in afara bufferului cand creste numarul de obiecte
        const int maxPairs = static_cast<int>(m_capacity * 8);
        if (!d_pairsBuffer || m_pairCapacity < maxPairs) {
            if (d_pairsBuffer) cudaFree(d_pairsBuffer);
            d_pairsBuffer = nullptr;
            if (cudaMalloc(&d_pairsBuffer, maxPairs * sizeof(GPUCollisionPair)) != cudaSuccess) {
                m_pairCapacity = 0;
                throw std::runtime_error("cudaMalloc failed for pairs buffer");
            }
            m_pairCapacity = maxPairs;
        }

        // AoS -> array-uri plate de float3, pentru acces coalesced
        std::vector<float3> hostPos(n), hostSize(n);
        for (size_t i = 0; i < n; ++i) {
            hostPos[i] = make_float3(objects[i].boundingVolume.center.x,
                objects[i].boundingVolume.center.y,
                objects[i].boundingVolume.center.z);
            hostSize[i] = make_float3(objects[i].boundingVolume.sizes.x,
                objects[i].boundingVolume.sizes.y,
                objects[i].boundingVolume.sizes.z);
        }

        cudaMemcpy(d_positions, hostPos.data(), n * sizeof(float3), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sizes, hostSize.data(), n * sizeof(float3), cudaMemcpyHostToDevice);
        cudaMemset(d_pairCount, 0, sizeof(int));

        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        DetectCollisionsKernel << <blocks, threads >> > (
            d_positions, d_sizes, static_cast<int>(n),
            static_cast<GPUCollisionPair*>(d_pairsBuffer), d_pairCount, maxPairs);

        cudaError_t launchErr = cudaGetLastError();
        if (launchErr != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(launchErr));
        }

        cudaError_t syncErr = cudaDeviceSynchronize();
        if (syncErr != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(syncErr));
        }

        int pairCount = 0;
        cudaMemcpy(&pairCount, d_pairCount, sizeof(int), cudaMemcpyDeviceToHost);
        pairCount = std::min(pairCount, maxPairs);
        if (pairCount < 0) pairCount = 0;

        std::vector<GPUCollisionPair> hostPairs(pairCount);
        if (pairCount > 0) {
            cudaMemcpy(hostPairs.data(), d_pairsBuffer,
                pairCount * sizeof(GPUCollisionPair), cudaMemcpyDeviceToHost);
        }

        std::vector<CollisionInfo> results;
        results.reserve(pairCount);
        for (const auto& p : hostPairs) {
            CollisionInfo info;
            info.isValid = true;
            info.indexA = static_cast<size_t>(p.indexA);
            info.indexB = static_cast<size_t>(p.indexB);
            info.normal = glm::vec3(p.normal.x, p.normal.y, p.normal.z);
            info.penetration = p.penetration;
            results.push_back(info);
        }
        return results;
    }

} // namespace physics
