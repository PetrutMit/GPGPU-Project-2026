#pragma once

#include <cstddef>
#include <vector>
#include <glm/glm.hpp>
#include <cuda_runtime.h>

#include "physics_object.h"

namespace physics {

	typedef struct CollisionInfo_ {
		bool isValid{ false };
		size_t indexA{ 0 };
		size_t indexB{ 0 };
		glm::vec3 normal{ 0.0f };
		float penetration{ 0.0f };
	} CollisionInfo;

	class GPUCollisionDetector {
	public:
		GPUCollisionDetector();
		~GPUCollisionDetector();

		bool Initialize();
		std::vector<CollisionInfo> DetectCollisions(const std::vector<PhysicsObject>& objects);

	private:
		bool m_initialized{ false };
		float3* d_positions{ nullptr };
		float3* d_sizes{ nullptr };
		int* d_pairCount{ nullptr };
		void* d_pairsBuffer{ nullptr };
		size_t m_capacity{ 0 };
		int    m_pairCapacity{ 0 };
	};

} // namespace physics