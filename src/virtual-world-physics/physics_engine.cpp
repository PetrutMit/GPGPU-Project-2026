
//  physics_engine.cpp
//  Motor de fizica data-oriented: integrare Euler semi-implicit, broad-phase
//  cu spatial hashing, narrow-phase AABB, rezolvare pe baza de impuls.
//  Detectia coliziunilor poate rula pe CPU sau pe GPU (CUDA).


#include "physics_engine.h"
#include "virtual-world-physics/bounding_volume.h"
#include "virtual-world-physics/collision.h"
#include "virtual-world-physics/physics_gpu.h"
#include <algorithm>   
#include <chrono>      // masurarea timpului de fizica
#include <cmath>      
#include <cstddef>    
#include <cstdint>     // int64_t pentru hash-ul spatial
#include <iostream>   
#include <stdexcept>   // std::exception prins de la stratul CUDA

namespace physics {

   
    //  goleste scena

    void PhysicsEngine::ClearObjects() {
        // clear() distruge elementele dar PASTREAZA capacitatea alocata,
        // deci urmatorul SpawnObjects(5000) nu mai realoca vectorul.
        m_objects.clear();
        m_potentialPairs.clear();

        // daca resetam scena cu 30 ms acumulate, scena noua ar
        // primi instant 30 ms de simulare in primul frame. Cu obiecte spawnate
        // suprapuse asta produce o explozie vizibila.
        m_accumulator = 0.0f;
    }

    //  Update - bucla principala, cu pas fix de timp
    //
    // coliziunile se comporta altfel, obiectele trec prin pereti la
    //  framerate mic. Cu pas fix, fizica avanseaza mereu in pasi de 8 ms,
    //  identic indiferent de framerate. Randarea ramane variabila.
   
    void PhysicsEngine::Update(float deltaTime) {
        // Reset statistici la inceputul frame-ului.

        m_stats.detectedCollisions = 0;
        m_stats.objectCount = static_cast<int>(m_objects.size());

        auto startTime = std::chrono::high_resolution_clock::now();

       // Fara am incerca sa simulam 5 secunde intr-un singur frame.
        deltaTime = std::min(deltaTime, 0.25f);

        // Adaugam timpul real scurs la ce a ramas din timp nesimulat.
        m_accumulator += deltaTime;

        // maximul de timp simulat pe frame: 5 pasi x 8 ms = 40 ms.
        //
        // Previne "spiral of death": daca un frame dureaza mai mult decat
        // timpul pe care il simuleaza, acumulatorul creste, cere mai multi
        // pasi mici, frame-ul devine mai lent pana la inghetare totala.
        // Aici surplusul se arunca: simularea intra in slow-motion, dar ramane responsiva.
        const float maxAccumulated = m_fixedDeltaTime * static_cast<float>(m_maxSubSteps);
        if (m_accumulator > maxAccumulated) {
            m_accumulator = maxAccumulated;
        }

        int subSteps = 0;
        // Consumam cate 8 ms cat timp mai avem datorie si nu am depasit plafonul.
        while (m_accumulator >= m_fixedDeltaTime && subSteps < m_maxSubSteps) {

            // Fortele externe se aplica inaite de integrare. Daca le-am aplica
            // dupa ne am folosi de pasul urmator ceea ce nu e bine
            ApplyGravity(m_fixedDeltaTime);

            // Un singur pas peste tot vectorul
            for (auto& object : m_objects) {
                object.Integrate(m_fixedDeltaTime);   // muta obiectul
                object.UpdateBoundingVolume();        // resincronizeaza AABB-ul
               
            }

            if (m_useGPU && m_gpuDetector) {
                try {
                    // Detectia se face pe GPU (paralel, toate perechile),
                    // rezolvarea ramane pe CPU (secvential).
                   
                    auto collisions = m_gpuDetector->DetectCollisions(m_objects);

                   
                    m_stats.detectedCollisions += static_cast<int>(collisions.size());

                    for (const auto& collision : collisions) {
                        ResolveCollision(collision.indexA, collision.indexB, collision);
                    }
                }
                catch (const std::exception& ex) {
                    // Daca CUDA cedeaza, nu crapam aplicatia: comutam permanent pe CPU
                    // pentru sesiunea asta si refacem pasul curent pe CPU, ca sa nu pierdem un pas.
                    std::cerr << "CUDA collision backend failed, falling back to CPU: "
                        << ex.what() << std::endl;
                    m_useGPU = false;
                    BroadPhase();
                    NarrowPhase();
                }
            }
            else {
                // Calea CPU: partitionare spatiala, apoi test precis.
                BroadPhase();
                NarrowPhase();
            }

            m_accumulator -= m_fixedDeltaTime;  // Consumam 8 ms 
            subSteps++;
        }

        auto endTime = std::chrono::high_resolution_clock::now();
        // Converteste diferenta in ms ca float.
        m_stats.collisionDetectionTime =
            std::chrono::duration<float, std::milli>(endTime - startTime).count();
    }

    //  Aplica greutatea tuturor obiectelor

    void PhysicsEngine::ApplyGravity(float deltaTime) {
        .
        (void)deltaTime;

        for (auto& object : m_objects) {
        
            if (object.isStatic) continue;
.
            object.ApplyForce(m_gravity * object.mass);
        }
    }

    
    //  Elimina perechile care sigur nu se ating
     // Broad-phase-ul reduce calcularea la aproximativ O(n).

    void PhysicsEngine::BroadPhase() {
      
        m_potentialPairs = GetPotentialCollisionPairs();
    }

   

    std::vector<std::pair<size_t, size_t>>
        PhysicsEngine::GetPotentialCollisionPairs() {

       
        constexpr float kCellSize = 2.0f;

        // Mapeaza o pozitie continua la coordonate intregi de celula.
        // floor si nu face trunchiere. Fara floor, celulele din jurul originii s-ar suprapune gresit.
        auto cellCoord = [&](const glm::vec3& p) {
            return glm::ivec3(static_cast<int>(std::floor(p.x / kCellSize)),
                static_cast<int>(std::floor(p.y / kCellSize)),
                static_cast<int>(std::floor(p.z / kCellSize)));
            };

        
   
     // Cu hash alocam memorie doar pentru celulele ocupate, coliziuni de hash, 
     // perechi false, dar narrow-phase le elimina oricum.
        auto hashCell = [](const glm::ivec3& c) -> int64_t {
            return (static_cast<int64_t>(c.x) * 73856093) ^
                (static_cast<int64_t>(c.y) * 19349663) ^
                (static_cast<int64_t>(c.z) * 83492791);
            };

      
        std::unordered_map<int64_t, std::vector<size_t>> grid;
        grid.reserve(m_objects.size() * 2);  // evita rehashing in timpul inserarilor

        // Inseram fiecare obiect in celula din centrul sau.
    
        for (size_t i = 0; i < m_objects.size(); ++i) {
            glm::ivec3 c = cellCoord(m_objects[i].boundingVolume.center);
            grid[hashCell(c)].push_back(i);
        }

      
        // static const: array-ul se construieste o singura data, nu la fiecare
        // apel al functiei.
        static const glm::ivec3 kNeighborOffsets[14] = {
            {0,0,0}, {1,0,0}, {-1,1,0}, {0,1,0}, {1,1,0},
            {-1,-1,1}, {0,-1,1}, {1,-1,1}, {-1,0,1}, {0,0,1},
            {1,0,1}, {-1,1,1}, {0,1,1}, {1,1,1} };

        std::vector<std::pair<size_t, size_t>> pairs;
        pairs.reserve(m_objects.size() * 4);  // estimare, evita realocari repetate

        for (size_t i = 0; i < m_objects.size(); ++i) {
            glm::ivec3 c = cellCoord(m_objects[i].boundingVolume.center);

            for (const auto& off : kNeighborOffsets) {
               
                auto it = grid.find(hashCell(c + off));
                if (it == grid.end()) continue;

                for (size_t j : it->second) {
                   
                    if (off == glm::ivec3(0, 0, 0)) {
                        if (j <= i) continue;
                    }
                    pairs.emplace_back(i, j);
                }
            }
        }
        return pairs;
    }

   
    // Test pt perechi
 
    void PhysicsEngine::NarrowPhase() {
        
        for (const auto& [i, j] : m_potentialPairs) {
            CollisionInfo collision = DetectCollision(i, j);
            if (collision.isValid) {
                m_stats.detectedCollisions++;
                ResolveCollision(i, j, collision);
            }
        }
    }

    //  Test, apoi calcul detaliat
    CollisionInfo PhysicsEngine::DetectCollision(size_t indexA, size_t indexB) {
        const auto& boxA = m_objects[indexA].boundingVolume;
        const auto& boxB = m_objects[indexB].boundingVolume;

       
        if (!Intersects(boxA, boxB)) return CollisionInfo{};
        return ComputeBoxBoxCollision(indexA, indexB, boxA, boxB);
    }

    // Determina normala si adancimea de intrare
   
    CollisionInfo
        PhysicsEngine::ComputeBoxBoxCollision(size_t indexA, size_t indexB,
            const bounding_volume_t& boxA,
            const bounding_volume_t& boxB) {

        glm::vec3 delta = boxB.center - boxA.center;

        // Cat de mult intra cutiile una in alta pe fiecare axa.
     
        glm::vec3 overlap = (boxA.sizes + boxB.sizes) - glm::abs(delta);

        
        if (overlap.x <= 0.0f || overlap.y <= 0.0f || overlap.z <= 0.0f)
            return CollisionInfo{};

        CollisionInfo info;
        info.isValid = true;
        info.indexA = indexA;
        info.indexB = indexB;

       
        if (overlap.x < overlap.y && overlap.x < overlap.z) {
            info.normal = glm::vec3(delta.x < 0.0f ? -1.0f : 1.0f, 0.0f, 0.0f);
            info.penetration = overlap.x;
        }
        else if (overlap.y < overlap.z) {
            info.normal = glm::vec3(0.0f, delta.y < 0.0f ? -1.0f : 1.0f, 0.0f);
            info.penetration = overlap.y;
        }
        else {
            info.normal = glm::vec3(0.0f, 0.0f, delta.z < 0.0f ? -1.0f : 1.0f);
            info.penetration = overlap.z;
        }
        return info;
    }

    
    //  Corectie pozitionala
   
    void PhysicsEngine::ResolveCollision(size_t indexA, size_t indexB,
        const CollisionInfo& collision) {

  
        if (indexA >= m_objects.size() || indexB >= m_objects.size()) return;

        auto& a = m_objects[indexA];
        auto& b = m_objects[indexB];

        // 1/inf o sa fie 0
        float invMassA = a.isStatic ? 0.0f : 1.0f / a.mass;
        float invMassB = b.isStatic ? 0.0f : 1.0f / b.mass;
        float invMassSum = invMassA + invMassB;

       
        if (invMassSum <= 0.0f) return;

       
        const float kPercent = 0.8f;
        const float kSlop = 0.01f;

        
        glm::vec3 correction = collision.normal *
            (std::max(collision.penetration - kSlop, 0.0f) / invMassSum) * kPercent;
        a.position -= correction * invMassA;
        b.position += correction * invMassB;


        // Proiectam viteza relativa pe normala.
        glm::vec3 relativeVelocity = b.velocity - a.velocity;
        float velAlongNormal = glm::dot(relativeVelocity, collision.normal);

        // Daca e pozitiva, obiectele se indeparteaza
        if (velAlongNormal > 0.0f) return;

       
        float restitution = std::min(a.restitution, b.restitution);

       
        float j = -(1.0f + restitution) * velAlongNormal / invMassSum;

        glm::vec3 impulse = j * collision.normal;
        a.velocity -= impulse * invMassA;
        b.velocity += impulse * invMassB;
    }

    
    // configureaza gravitatia si backend-ul de coliziuni
   
    void PhysicsEngine::Init(const glm::vec3& gravity, bool useGpu) {
        m_gravity = gravity;
        m_useGPU = false;      // pornim mereu de la CPU; GPU doar daca reuseste
        m_accumulator = 0.0f;

        
        delete m_gpuDetector;
        m_gpuDetector = nullptr;

        if (useGpu) {
            m_gpuDetector = new GPUCollisionDetector();

            // Initializarea CUDA poate esua: fara GPU NVIDIA, driver vechi, GPU ocupat.
            if (m_gpuDetector->Initialize()) {
                m_useGPU = true;
            }
            else {
                delete m_gpuDetector;
                m_gpuDetector = nullptr;
                std::cerr << "CUDA collision backend unavailable; using CPU backend."
                    << std::endl;
            }
        }
    }

    
    //  Destructor

    PhysicsEngine::~PhysicsEngine() { delete m_gpuDetector; }

} // namespace physics