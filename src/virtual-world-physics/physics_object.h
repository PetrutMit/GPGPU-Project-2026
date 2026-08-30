#pragma once

#include "bounding_volume.h"
#include "core/gpu/mesh.h"
#include <glm/glm.hpp>

namespace physics {

struct PhysicsObject {
  // date transformabile
  glm::vec3 position;
  glm::vec3 velocity;
  glm::vec3 acceleration;

  // proprietati fizice
  float mass;
  float friction;
  float restitution;
  // Daca este adevarat, obiectul nu se misca.
  bool isStatic;

  // Proprietati vizuale
  glm::vec3 color;
  glm::vec3 scale;

  // volum de delimitare pentru detectarea coliziunilor
  bounding_volume_t boundingVolume;

  // referinta la mesh-ul asociat obiectului fizic
  Mesh *mesh;

public:
  PhysicsObject()
      : position(0.0f), velocity(0.0f), acceleration(0.0f), mass(1.0f),
        friction(0.05f), restitution(0.8f), isStatic(false), color(1.0f),
        scale(1.0f), boundingVolume(bounding_volume_t()), mesh(nullptr) {}

  PhysicsObject(Mesh *m, bounding_volume_t bv)
      : position(0.0f), velocity(0.0f), acceleration(0.0f), mass(1.0f),
        restitution(0.8f), isStatic(false), color(1.0f), scale(1.0f),
        boundingVolume(bv), mesh(m) {}

  glm::mat4 GetModelMatrix() const;
  void UpdateBoundingVolume();
  void ApplyForce(const glm::vec3 &force);
  void ApplyImpulse(const glm::vec3 &impulse);
  void Integrate(float deltaTime);
};
} // namespace physics
