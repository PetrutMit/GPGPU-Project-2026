#pragma once

#include "physics_object.h"
#include "virtual-world-physics/bounding_volume.h"
#include "virtual-world-physics/physics_gpu.h"
#include <unordered_map>
#include <utility>
#include <vector>

namespace physics {

    //Toate obiectele fizice sunt stocate intr-un singur vector
    class PhysicsEngine {
    public:
        struct Statistics {
            int detectedCollisions{};
            float collisionDetectionTime{};
            int objectCount{};
        };

        PhysicsEngine() = default;
        ~PhysicsEngine();

        void Init(const glm::vec3& gravity, bool useGpu = false);
        glm::vec3 GetGravity() const { return m_gravity; }
        bool GetGPUMode() const { return m_useGPU; }
        void ToggleGPUMode() { m_useGPU = (m_gpuDetector != nullptr) && !m_useGPU; }

        size_t AddObject(const PhysicsObject& object) {
            m_objects.push_back(object);
            return m_objects.size() - 1;
        }

        std::vector<PhysicsObject>& GetObjects() { return m_objects; }
        const std::vector<PhysicsObject>& GetObjects() const { return m_objects; }

        const Statistics& GetStatistics() const { return m_stats; }

        void ClearObjects();
        void Update(float deltaTime);

    private:
        void ApplyGravity(float deltaTime);

        // Broad phase: elimina perechile care nu se ating
        void BroadPhase();
        std::vector<std::pair<size_t, size_t>> GetPotentialCollisionPairs();

        // Narrow phase: perechi ce se ating
        void NarrowPhase();

        CollisionInfo DetectCollision(size_t indexA, size_t indexB);
        CollisionInfo ComputeBoxBoxCollision(size_t indexA, size_t indexB,
            const bounding_volume_t& boxA,
            const bounding_volume_t& boxB);

        void ResolveCollision(size_t indexA, size_t indexB,
            const CollisionInfo& collision);

    private:
        std::vector<PhysicsObject> m_objects;
        std::vector<std::pair<size_t, size_t>> m_potentialPairs;

        glm::vec3 m_gravity{ 0.0f, -9.81f, 0.0f };
        Statistics m_stats{};
        bool m_useGPU{ false };
        GPUCollisionDetector* m_gpuDetector{ nullptr };

        float m_accumulator{ 0.0f };
        const float m_fixedDeltaTime{ 1.0f / 125.0f };
        const int m_maxSubSteps{ 5 };
    };

} // namespace physics