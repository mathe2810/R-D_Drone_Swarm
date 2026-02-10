# 🚁 Navigation Multi-Drone AirSim - Documentation Détaillée

## Table des Matières
1. [Vue d'ensemble](#vue-densemble)
2. [Architecture générale](#architecture-générale)
3. [Algorithme de navigation](#algorithme-de-navigation)
4. [Système de threading](#système-de-threading)
5. [Répulsion inter-drone](#répulsion-inter-drone)
6. [Traitement Lidar](#traitement-lidar)
7. [Zones de patrouille](#zones-de-patrouille)
8. [Algorithme de planification locale](#algorithme-de-planification-locale)
9. [Références et inspiration](#références-et-inspiration)

---

## Vue d'ensemble

### Objectif principal
Ce système contrôle **3 drones** qui naviguent **simultanément** dans un environnement avec obstacles:
- Chaque drone patrouille dans **sa propre zone concentrique** (séparation spatiale)
- Utilise un **lidar 3D** pour détecter les obstacles en temps réel
- Applique une **répulsion inter-drone** pour éviter les collisions entre eux
- Fonctionne en **multithreading** pour réduire la latence

### Cas d'usage
- Surveillance d'zone urbaine avec obstacles (bâtiments, arbres)
- Cartographie collaborative sans collision entre drones
- Navigation autonome avec évitement d'obstacles temps réel

---

## Architecture générale

### Structure du programme

```
┌─────────────────────────────────────────────────────────┐
│         MAIN LOOP (Boucle principale)                   │
│  Itération toutes les 50ms (20 Hz)                      │
└──────────────┬──────────────────────────────────────────┘
               │
        ┌──────┴──────┐
        │             │
   ┌────▼─────┐   ┌──▼─────────┐
   │ DroneState│   │Calculs Nav │
   │(State     │   │(Obstacles) │
   │Manager)   │   │            │
   └────┬─────┘   └──┬──────────┘
        │           │
   ┌────▼───────────▼────┐
   │  Threads de capture │
   │  • State worker     │
   │  • Lidar worker     │
   └─────────────────────┘
```

### Fichiers principaux
- **drone_forward_planner_multi_stable_threaded.py** - Script principal (730+ lignes)
- **fast_nav.pyx** - Accélération Cython pour collision detection
- **settings.json** - Configuration AirSim (généré automatiquement)

---

## Algorithme de navigation

### Hiérarchie des modes de navigation

```mermaid
État drone:
├─ TAKEOFF (décollage)
├─ CRUISE (croisière directe vers waypoint)
│  ├─ CRUISE-AVOID (croisière + répulsion)
│  └─ FORWARD_CLEAR (passage obstacle libre)
├─ PLAN (planification locale)
│  ├─ PLAN-HOLD (maintien du plan)
│  └─ PLAN-HOLD-AVOID (plan + répulsion)
└─ HOLD (arrêt - aucun corridor sûr)
```

### État machine de navigation

```python
def control_loop():
    """Boucle de contrôle pour chaque drone"""
    
    1. Récupérer l'état drone (position, orientation, lidar)
    
    2. Calculer direction vers waypoint (target)
    
    3. Détecter les obstacles localement (Lidar)
    
    4. Calculer répulsion inter-drone
    
    5. Décider du mode:
    
       IF (chemin avant est libre):
           → Mode CRUISE: Avance rapide vers waypoint
           
       ELSE IF (direction active disponible):
           → Mode PLAN-HOLD: Continue direction déjà planifiée
           
       ELSE:
           → Mode PLAN: Cherche nouveau corridor sûr
           → Si rien trouvé: Mode HOLD
```

### Pseudocode de la boucle principale

```python
while True:
    now = time.time()
    
    # 1. Récupérer positions de TOUS les drones (cache mémoire)
    all_positions = get_all_drone_positions()
    
    for each_drone:
        # 2. Récupérer état du drone
        drone_state = drone.get_cached_state()  # Thread worker
        drone_lidar = drone.get_cached_lidar()  # Thread worker
        
        # 3. Convertir points Lidar en repère monde
        pts_world = body_to_world(pts_body, yaw) + drone_pos
        
        # 4. Calculer force de répulsion
        repulsion = compute_inter_drone_repulsion(drone_pos, all_positions)
        
        # 5. Prendre décision de mouvement
        
        if COLLISION IMMÉDIATE:
            → EMERGENCY: Recul
            
        elif forward_clear(pts_body):
            → CRUISE + Appliquer répulsion
            
        elif direction_active_valide:
            → PLAN-HOLD + Appliquer répulsion
            
        else:
            → Chercher nouveau corridor (score_candidates)
            
        # 6. Envoyer commande vitesse au drone
        client.moveByVelocityAsync(vx, vy, vz)
        
        # 7. Logger les données
        drone.log([time, x, y, z, mode, dist_to_target, ...])
    
    time.sleep(CONTROL_DT)  # 50ms
```

---

## Système de threading

### Problème résolu par threading

**Sans threading:** 
- Appel API AirSim bloquant → ~100ms par appel
- 3 drones × 2 appels/cycle (état + lidar) = 600ms pour 50ms voulu
- **Résultat:** Latence énorme, navigation lente et instable

**Avec threading:**
- Threads en arrière-plan capturent données continuellement
- Main thread lit le cache (non-bloquant)
- **Résultat:** Latence réduite, navigation fluide

### Architecture threading

```
┌─────────────────────────────────────────────────────────────┐
│                   MAIN THREAD (20 Hz)                       │
│  • Détermine les commandes de mouvement                     │
│  • Lit cache (lock) → ~1ms                                  │
│  • Envoie moveByVelocityAsync                               │
└────────────┬────────────────────────────────────────────────┘
             │
    ┌────────┴────────┐
    │                 │
┌───▼──────────────┐ ┌──▼─────────────────┐
│  STATE WORKER    │ │  LIDAR WORKER      │
│  (Thread 1)      │ │  (Thread 2)        │
│                  │ │                    │
│ • Boucle 20Hz    │ │ • Boucle 20Hz      │
│ • Client local   │ │ • Client local     │
│ • Lit position   │ │ • Lit points Lidar │
│ • Cache avec     │ │ • Cache avec       │
│   threading.Lock │ │   threading.Lock   │
└──────────────────┘ └────────────────────┘
```

### Code du threading

```python
class DroneState:
    def __init__(self, drone_name):
        self.drone_name = drone_name
        self.lock = threading.Lock()  # Protège l'accès concurrent
        self.last_state = None
        self.last_lidar = np.empty((0, 3))
    
    def start_workers(self):
        """Démarre 2 threads daemon pour ce drone"""
        
        def state_worker():
            # Client LOCAL (évite IOLoop conflict)
            local_client = airsim.MultirotorClient()
            local_client.confirmConnection()
            
            while True:
                try:
                    state = local_client.getMultirotorState(self.drone_name)
                    with self.lock:  # Section critique
                        self.last_state = state
                        self.last_state_time = time.time()
                except:
                    pass
                time.sleep(CONTROL_DT)  # 50ms
        
        def lidar_worker():
            # Client LOCAL
            local_client = airsim.MultirotorClient()
            local_client.confirmConnection()
            
            while True:
                try:
                    pts = get_lidar_3d(local_client, self.drone_name)
                    with self.lock:  # Section critique
                        self.last_lidar = pts
                        self.last_lidar_time = time.time()
                except:
                    pass
                time.sleep(CONTROL_DT)
        
        # Démarrer les threads en mode daemon
        threading.Thread(target=state_worker, daemon=True).start()
        threading.Thread(target=lidar_worker, daemon=True).start()
    
    def get_last_state(self):
        """Lecture non-bloquante (avec lock minimal)"""
        with self.lock:
            return self.last_state
    
    def get_last_lidar(self):
        """Lecture non-bloquante du cache Lidar"""
        with self.lock:
            return self.last_lidar
```

### Avantages du threading ici

| Aspect | Sans threads | Avec threads |
|--------|-------------|--------------|
| **Latence états** | 100-150ms | 0-50ms (cache) |
| **Latence Lidar** | 100-150ms | 0-50ms (cache) |
| **Réactivité** | Faible | Excellente |
| **Fréquence contrôle** | ~2Hz | 20Hz stable |
| **Stabilité** | Instable | Très stable |

---

## Répulsion inter-drone

### Concept physique

Inspiré de **champs de force répulsifs** (potentiel répulsif en robotique mobile):

```
Drone A              Drone B
  O ←─────── r ────────→ O

Si r < REPULSION_RANGE:
  Force = k × (1 - r/R_range)
  Direction: Away from B
```

### Mathématiques de la répulsion

```python
def compute_inter_drone_repulsion(drone_pos, all_positions, drone_name):
    """
    Calcule un vecteur de répulsion basé sur la distance
    à tous les autres drones
    
    Formule:
    repulsion = Σ (pos_self - pos_other) / |...| × strength(distance)
    """
    
    repulsion = [0, 0, 0]
    
    for other_drone in all_positions:
        if other_drone == self:
            continue
        
        # Vecteur de l'autre vers self
        diff = my_pos - other_pos
        dist = ||diff||
        
        # Détection collision critique
        if dist < COLLISION_THRESHOLD (2m):
            ALERT: "TOO CLOSE"
        
        # Activation répulsion seulement si près
        if dist < REPULSION_RANGE (8m):
            # Normalize la direction
            direction = diff / dist
            
            # Force décroît avec la distance
            # À dist=0 → force maximale
            # À dist=REPULSION_RANGE → force = 0
            strength = REPULSION_STRENGTH × (1 - dist/REPULSION_RANGE)
            
            repulsion += direction × strength
    
    # Normaliser le vecteur final
    if ||repulsion|| > 0:
        repulsion = repulsion / ||repulsion||
    
    return repulsion
```

### Paramètres de répulsion

```python
MIN_DRONE_DISTANCE = 3.0      # Distance idéale entre drones
REPULSION_RANGE = 8.0          # Distance max d'influence
REPULSION_STRENGTH = 0.8       # Force (0-1)
COLLISION_THRESHOLD = 2.0      # Alerte critique
```

### Application de la répulsion

```python
# Mode CRUISE normal
if forward_clear(pts_body):
    direction_to_waypoint = (target - pos) / distance
    velocity = direction_to_waypoint * CRUISE_SPEED
    
    # SI autre drone proche: appliquer répulsion
    if ||repulsion_force|| > 0.1:
        # Mélanger: 70% vers waypoint, 30% répulsion
        velocity = 0.7 * velocity - 0.3 * repulsion_force * CRUISE_SPEED
        velocity = normalize(velocity)
        state.mode = "CRUISE-AVOID"
    
    sendVelocity(velocity)
```

### Exemple scénario

```
Itération 1:
  Drone0 à (0, 0)
  Drone1 à (5, 0)
  Distance = 5m → Dans REPULSION_RANGE (8m)
  
  Repulsion force = 0.8 × (1 - 5/8) = 0.8 × 0.375 = 0.3
  Direction = (0-5, 0-0) / 5 = (-1, 0)  [loin de D1]
  Repulsion = (-1, 0) × 0.3 = (-0.3, 0)
  
  D0 veut aller vers (10, 0):
    Dir waypoint = (10, 0) / 10 = (1, 0)
    Vitesse = 0.7 × (1, 0) - 0.3 × (-0.3, 0)
           = (0.7, 0) + (0.09, 0)
           = (0.79, 0)  ← Légèrement accéléré (moins de répulsion du point de vue)
```

---

## Traitement Lidar

### Système Lidar AirSim

```python
"Lidar3D": {
    "SensorType": 6,
    "NumberOfChannels": 16,          # 16 "rayons" verticaux
    "VerticalFOVUpper": 25,          # Champ de vue: 25° vers haut
    "VerticalFOVLower": -35,         # -35° vers bas = 60° total
    "RotationsPerSecond": 6,         # Rotation 6 tours/sec
    "PointsPerSecond": 180000,       # 180k points/sec
    "X": 0, "Y": 0, "Z": 0.8,       # Position sur drone (80cm haut)
}
```

### Filtre des points Lidar

```python
def get_lidar_3d(client, drone_name):
    """
    1. Récupère tous les points Lidar
    2. Les filtre par distance
    3. Les retourne en array NumPy
    """
    
    lidar = client.getLidarData(drone_name)
    
    # Points bruts (peut être 0 si pas d'obstacle)
    raw_points = lidar.point_cloud  # 1D array
    
    if len(raw_points) < 3:
        return empty_array  # Aucun point
    
    # Reshape en (N, 3) pour [x, y, z]
    pts = reshape(raw_points, (-1, 3))
    
    # Filtrer par distance
    distances = ||pts||  # Distance à l'origine du drone
    
    # Garder que les points entre:
    # - MIN_DISTANCE (0.3m) pour ignorer le drone lui-même
    # - MAX_DISTANCE (50m) pour ne pas trop loin
    
    mask = (distances >= 0.3) & (distances <= 50.0)
    
    return pts[mask]  # Points filtrés
```

### Repère corps vs repère monde

```
Repère CORPS du drone:
  X: Avant
  Y: Droite
  Z: Haut
  Lidar retourne points dans repère corps

Repère MONDE AirSim:
  X: Est
  Y: Nord
  Z: Vertical
  Pour planifier, faut transformer en repère monde

Transformation:
  pts_world = Rotation(yaw) × pts_body + position_drone
  
Réciproquement:
  pts_body = Rotation(-yaw) × (pts_world - position_drone)
```

### Rotation Yaw (lacet)

```python
def body_to_world(vec_body, yaw):
    """
    Transforme un vecteur du repère corps au repère monde
    
    Matrice de rotation pour yaw (rotation autour Z):
    [cos(y)  -sin(y)   0]
    [sin(y)   cos(y)   0]
    [  0        0      1]
    """
    c = cos(yaw)
    s = sin(yaw)
    
    rotation_matrix = [
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1]
    ]
    
    return rotation_matrix @ vec_body
```

### Test "Forward Clear"

**Question:** "Y a-t-il un obstacle devant le drone?"

```python
def forward_clear(pts_body):
    """
    Regarde les points Lidar et détermine si le chemin
    avant est libre (pas d'obstacle devant)
    
    Critères:
    1. Angle en azimut < CLEAR_CONE_DEG (45°)
       → Points devant, pas trop à côté
    
    2. Distance < CLEAR_RANGE (8m)
       → Proche devant, pas loin
    """
    
    if pts_body.size == 0:
        return True  # Aucun obstacle détecté
    
    # Angle azimut de chaque point
    # atan2(y, x) donne l'angle dans le plan XY
    angles = degrees(atan2(pts_body[:, 1], pts_body[:, 0]))
    
    # Distance de chaque point
    distances = ||pts_body||
    
    # Masque: points qui sont devant et proches
    # Devant = angle faible (±45°)
    # Proche = distance < 8m
    mask = (|angles| < 45) & (distances < 8)
    
    # S'il y a DES POINTS devant et proches → obstacle
    # S'il n'y a PAS de points → passage libre
    return not any(mask)
```

### Distance minimale vers waypoint

```python
def nearest_distance_along_dir(pts_body, target_direction, tolerance_deg):
    """
    Trouve la distance minimale vers le waypoint
    en ne regardant que dans la direction du waypoint
    
    Entrées:
    - pts_body: tous les points Lidar
    - target_direction: direction vers waypoint
    - tolerance_deg: cone autour la direction (8°)
    
    Retour:
    - Distance minimale (999 si rien)
    """
    
    if pts_body.size == 0:
        return 999
    
    # Angle des points Lidar
    angles_lidar = degrees(atan2(pts_body[:, 1], pts_body[:, 0]))
    
    # Angle du waypoint
    angle_target = degrees(atan2(target_direction[1], target_direction[0]))
    
    # Différence angulaire (toujours 0-180°)
    diff_angles = |angles_lidar - angle_target|
    diff_angles = ((diff_angles + 180) % 360) - 180  # Normaliser
    
    # Garder que les points dans la direction (~8° de tolérance)
    mask = diff_angles <= 8
    
    if not any(mask):
        return 999  # Aucun point vers cible
    
    # Distance minimale des points vers cible
    return min(||pts_body[mask]||)
```

---

## Zones de patrouille

### Motivation: Éviter convergence

**Problème sans zones séparées:**
- 3 drones vont tous vers le même waypoint central
- Risque de collision massif
- Chemin inefficace

**Solution: Zones concentriques**
- Drone0: zone externe (60m)
- Drone1: zone intermédiaire (40m, 66% size)
- Drone2: zone centrale (20m, 33% size)

### Géométrie des zones

```
              Drone0 Zone (60m)
            ┌─────────────────────┐
            │                     │
            │   Drone1 Zone (40m) │
            │  ┌──────────────┐   │
            │  │              │   │
            │  │ Drone2 (20m) │   │
            │  │  Zone      │   │
            │  │ ┌─────────┐ │   │
            │  │ │  ARBRE │ │   │
            │  │ └─────────┘ │   │
            │  └──────────────┘   │
            └─────────────────────┘
```

### Code des zones

```python
PATROL_SIZE = 60.0

DRONE_ZONES = {
    "Drone0": [
        (30, 30, -3),      # Quadrant 1 (NE)
        (30, -30, -3),     # Quadrant 4 (SE)
        (-30, -30, -3),    # Quadrant 3 (SW)
        (-30, 30, -3),     # Quadrant 2 (NW)
    ],
    "Drone1": [
        (20, 20, -3),      # 66% de 30
        (20, -20, -3),
        (-20, -20, -3),
        (-20, 20, -3),
    ],
    "Drone2": [
        (10, 10, -3),      # 33% de 30
        (10, -10, -3),
        (-10, -10, -3),
        (-10, 10, -3),
    ],
}
```

### Détection waypoint atteint

```python
# Waypoint courant du drone
target = waypoints[current_wp]

# Distance vers waypoint
dist_to_target = ||target - drone_pos||

# Seuil d'arrivée
WAYPOINT_ARRIVAL_RADIUS = 3.0

if dist_to_target < 3.0:
    # Waypoint atteint!
    current_wp = (current_wp + 1) % len(waypoints)
    # Passer au prochain (circulaire)
```

---

## Algorithme de planification locale

### Problème: S'échapper des obstacles

**Entrée:** 
- Drone bloqué par obstacle (forward_clear = False)

**Sortie:**
- Direction sûre pour continuer vers waypoint

**Stratégie:** Test progressifs de cônes de recherche

### Les 3 passages de recherche

```
Passage 1: NARROW CONE
  Priorité: aller droit vers waypoint
  Cone = 80°, Pitch = 15°
  ↑ Rapide, privilégie la progression vers cible

Passage 2: FALLBACK CONE  
  Cone = 140°, Pitch = 25°
  ↑ Plus large si passage 1 échoue

Passage 3: WIDE CONE
  Cone = 170°, Pitch = 35°
  ↑ Très large, presque 180°

Passage 4: FULL SWEEP
  Yaw: -180° à +180° (24 angles)
  Pitch: -45° à +45° (9 angles)
  ↑ Dernier recours: regarde partout
```

### Fonction de scoring

```python
def _score_with_cone(pos, yaw, target, pts_body, pts_world, 
                     cone_deg, pitch_deg):
    """
    Teste toutes les directions dans un cone et retourne
    la meilleure avec son score
    
    Score = 3 × alignment + 0.8 × clearance - 1 × |pitch_offset|
    
    Explications:
    - 3 × alignment: Très important, aller vers cible
    - 0.8 × clearance: Important, rester loin des obstacles
    - -1 × |pitch_offset|: Petit pénalité pour nez pointé
    """
    
    best_direction = None
    best_score = -infinity
    
    # Vers la cible
    to_target = target - pos
    dist_to_target = ||to_target||
    to_target_unit = to_target / (dist_to_target + eps)
    
    # Tous les angles à tester
    yaw_offsets = linspace(-cone_deg, cone_deg, 13)  # 13 angles
    pitch_offsets = linspace(-pitch_deg, pitch_deg, 5)  # 5 angles
    
    for dyaw in yaw_offsets:
        for dpitch in pitch_offsets:
            # Vecteur direction pour cet angle
            dir_body = [
                cos(pitch) × cos(yaw),
                cos(pitch) × sin(yaw),
                sin(pitch)
            ]
            
            # Vérifier clearance dans cette direction
            clearance = nearest_distance_along_dir(
                pts_body, 
                dir_body, 
                tolerance=8°
            )
            
            # Ignorer si trop proche obstacle
            if clearance < STOP_RADIUS × 1.5:
                continue
            
            # Convertir en repère monde
            dir_world = body_to_world(dir_body, yaw)
            
            # Vérifier que toute la trajectoire est sûre
            # (pas seulement la direction)
            if not segment_is_safe(pos, dir_world, pts_world, STEP_DISTANCE):
                continue
            
            # Score d'alignement: dot product
            # 1 = parfaitement vers cible
            # 0 = perpendiculaire
            # -1 = inverse
            alignment = dot(dir_world, to_target_unit)
            
            # Calcul du score final
            progress = alignment × STEP_DISTANCE  # Avance en m
            score = (3.0 × progress +           # Avance vers cible (prio HIGH)
                    0.8 × clearance -           # Dégagement (prio MED)
                    1.0 × |dpitch|)             # Pitch nez (prio LOW)
            
            # Garder le meilleur
            if score > best_score:
                best_score = score
                best_direction = dir_world
    
    return best_direction, best_score
```

### Vérification sécurité du segment

```python
def segment_is_safe(drone_pos, direction, pts_world, length):
    """
    Vérifie que toute la trajectoire de `length` mètres
    dans la direction est libre d'obstacles
    
    Méthode: Checker progressivement tous les 0.5m
    """
    
    # Points à vérifier: 0m, 0.5m, 1m, 1.5m, ... jusqu'à length
    check_points = arange(0, length + 0.001, 0.5)
    
    for distance_along_path in check_points:
        # Position à vérifier
        check_pos = drone_pos + direction × distance_along_path
        
        # Distance vers tous les obstacles
        distances = ||pts_world - check_pos||
        
        # Trop proche d'un obstacle?
        if any(distances < STOP_RADIUS):  # 1.5m
            return False  # Pas sûr!
    
    return True  # Tout est sûr
```

### Exemple d'exécution

```
Scénario: Drone à (0, 0) bloqué par arbre à (5, 0)

forward_clear() → False (arbre devant)

score_candidates():
  
  Passage 1 (cone 80°):
    Teste: -40° à +40° en yaw, -7.5° à +7.5° en pitch
    → Tous bloqués par arbre
    → Aucun passage trouvé
    
  Passage 2 (cone 140°):
    Teste: -70° à +70° en yaw
    → Direction +60° (côté) a clearance = 8m
    → Score = 3×0.2 + 0.8×8 - 0 = 0.6 + 6.4 = 7.0
    ✓ Trouvé!
    
  Retour: Direction +60° (contourner arbre par la droite)
```

---

## Références et inspiration

### 1. **Obstacle Avoidance Algorithms**

#### Dynamic Window Approach (DWA)
- **Source:** Fox et al., "The Dynamic Window Approach to Collision Avoidance"
- **Concept:** Test toutes les vélocités possibles et score chacune
- **Notre usage:** Inspiré pour le scoring multi-directionnel

**Différence:** 
- DWA teste des vitesses dans l'espace (v, ω)
- Nous testons des directions spatiales + angles

#### Potential Field Methods
- **Source:** Khatib, "Real-time Obstacle Avoidance for Manipulators"
- **Concept:** Attractions vers but + répulsion d'obstacles
- **Notre usage:** Répulsion inter-drone

**Notre implémentation:**
```python
repulsion_force = Σ (1/distance) × direction_from_other
```

### 2. **Path Planning**

#### RRT (Rapidly-exploring Random Trees)
- **Source:** LaValle, "Rapidly-exploring Random Trees: A New Tool for Path Planning"
- **Pas utilisé directement mais inspirant**
- Concept de "tree expansion" adapté à notre scoring progressif

#### Forward Planning (A*)
- **Source:** Hart, Nilsson, Raphael, "A Formal Basis for the Heuristic Determination"
- **Notre adaptation:** 
  - Passages progressifs (narrow → wide)
  - Heuristique: alignment + clearance

### 3. **Multi-Agent Systems**

#### Distributed Collision Avoidance
- **Concept:** Chaque agent décide localement sans coordination centrale
- **Notre usage:** Chaque drone calcule sa propre répulsion
- **Avantage:** Scalable, pas besoin de communication

#### Reciprocal Collision Avoidance
- **Inspiration pour:** Repulsion mutuelle
- **Limitation:** Pas d'engagement/promesse, juste répulsion

### 4. **Lidar Processing**

#### Point Cloud Registration
- **Usage:** Filtrage par distance (MIN/MAX)
- **Technique:** Standard en robotique

#### Angular/Range Filtering
- **Cone tests:** Forward-clear utilise cones angulaires
- **Standard:** Used in SLAM, 3D object detection

### 5. **Threading/Concurrency**

#### Producer-Consumer Pattern
- **Notre implémentation:** 
  - Producers: State worker, Lidar worker (background)
  - Consumer: Main control loop (reads cache)
- **Avantage:** Reduce latency, smooth updates

---

## Configuration des paramètres

### Tuning pour différentes situations

#### Pour éviter PLUS les collisions inter-drone:
```python
MIN_DRONE_DISTANCE = 3.0 → 5.0
REPULSION_RANGE = 8.0 → 12.0
REPULSION_STRENGTH = 0.8 → 1.0
```

#### Pour navigation PLUS rapide:
```python
CRUISE_SPEED = 3.0 → 4.0 ou 5.0
CONTROL_DT = 0.05 → 0.033 (30 Hz)
PLAN_SPEED = 1.4 → 2.0
```

#### Pour évitement d'obstacles PLUS robuste:
```python
CLEAR_CONE_DEG = 45 → 60
CLEAR_RANGE = 8.0 → 10.0
PLAN_CONE_DEG = 80 → 100
```

---

## Métriques et logging

### Données loggées par drone

```csv
time,x,y,z,mode,dist_to_target,waypoint,min_dist,pts_count,repulsion_mag
1770764291.68, 30.06, 30.06, -2.96, CRUISE, 60.06, 1, 12.40, 4217, 0.0
```

### Interprétation

| Field | Meaning | Example |
|-------|---------|---------|
| `time` | Timestamp AirSim | 1770764291.68 |
| `x,y,z` | Position drone | (30.06, 30.06, -2.96) |
| `mode` | État navigation | CRUISE, PLAN, HOLD |
| `dist_to_target` | Distance waypoint | 60.06 m |
| `waypoint` | Index WP courant | 1 (deuxième WP) |
| `min_dist` | Distance min Lidar | 12.40 m |
| `pts_count` | Nombre points Lidar | 4217 |
| `repulsion_mag` | Magnitude répulsion | 0.0-1.0 |

### Statistiques post-run

```
BILAN Drone0:
• Durée: 245.3s
• Distance: 1523.4m
• Dégagement min: 2.12m | moyen: 8.45m
• Répulsion max: 0.87
```

---

## Limitations et améliorations futures

### Limitations actuelles

1. **Pas de communication drone-drone**
   - Seulement répulsion basée position locale
   - Pas de coordination de waypoints

2. **Lidar statique dans l'espace drone**
   - Ne balaie pas vertical rapidement
   - FOV limité (60° vertical)

3. **Planification greedy (court-terme)**
   - Pas de planning global
   - Peut se bloquer dans coins

4. **Pas d'optimisation trajectoire**
   - Distance de voyage non-minimale
   - Juste évite obstacles localement

### Améliorations possibles

1. **Communication V2V (Vehicle-to-Vehicle)**
   - Partager positions + intentions
   - Meilleur evitement

2. **Planification globale (RRT/RRT*)**
   - Avant de lancer, calculer chemins globaux
   - Plus efficace

3. **Lidar actif (gimbal)**
   - Orienter Lidar selon besoins
   - Meilleure couverture

4. **Machine Learning**
   - Apprendre meilleurs coefficients scoring
   - Préédiction intentions autres drones

5. **Formation flying**
   - Maintenir distance fixe entre drones
   - Patterns coordonnés

---

## Conclusion

Cet algorithme combine:
- **Navigation locale réactive** (forward planning)
- **Répulsion inter-agent** (potential fields)
- **Threading temps-réel** (réduction latence)
- **Lidar 3D** (perception 360°)

Pour un système **multi-drone autonome, réactif et évolutif** dans des environnements complexes avec obstacles statiques et dynamiques.

### Performance achievable

- **3 drones simultanés** sans collision
- **Latence < 100ms** grâce threading
- **Navigation stable** à 20Hz
- **Zones séparées** évitent congestion centrale
