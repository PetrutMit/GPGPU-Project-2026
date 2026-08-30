#include "physics_object.h"
#include <glm/gtc/matrix_transform.hpp>

namespace physics {
glm::mat4 PhysicsObject::GetModelMatrix() const {
  glm::mat4 modelMatrix = glm::mat4(1.0f);
  modelMatrix = glm::translate(modelMatrix, position);
  modelMatrix = glm::scale(modelMatrix, scale);
  return modelMatrix;
}

void PhysicsObject::UpdateBoundingVolume() {
	boundingVolume.center = position;
	boundingVolume.sizes = scale * 0.5f;
}

void PhysicsObject::ApplyForce(const glm::vec3 &force) {
	if (isStatic != 0) 
		return;
	acceleration += force / mass;
}

void PhysicsObject::ApplyImpulse(const glm::vec3 &impulse) {
	if (isStatic != 0)
		return;
	velocity += impulse / mass;
}

void PhysicsObject::Integrate(float deltaTime) {
	if (isStatic != 0) 
		return;
	velocity += acceleration * deltaTime;
	position += velocity * deltaTime;

	acceleration = glm::vec3(0.0f);
}
} // namespace physics
