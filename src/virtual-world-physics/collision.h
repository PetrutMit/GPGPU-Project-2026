#pragma once

#include "bounding_volume.h"
#include <glm/glm.hpp>

namespace physics {

inline bool Intersects(const bounding_volume_t &boxA,
                       const bounding_volume_t &boxB) {
    glm::vec3 delta = glm::abs(boxA.center - boxB.center);
    glm::vec3 combinedExtents = boxA.sizes + boxB.sizes;
    return delta.x <= combinedExtents.x &&
        delta.y <= combinedExtents.y &&
        delta.z <= combinedExtents.z;
}

} // namespace physics
