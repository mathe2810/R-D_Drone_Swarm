"""
NAVIGATION AVANT MULTI-DRONE STABLE - VERSION THREADED
=====================================================

Même logique que drone_forward_planner_multi_stable.py
mais avec threads pour réduire la latence:
- État drone en background
- Lidar en background
"""
import json
import math
import time
from typing import Tuple, List, Dict
import threading

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import cosysairsim as airsim

try:
    from fast_nav import (
        forward_clear_fast,
        nearest_distance_along_dir_fast,
        segment_is_safe_fast,
    )
    _FAST_NAV_AVAILABLE = True
except Exception:
    _FAST_NAV_AVAILABLE = False

# === CONFIGURATION GÉNÉRALE ===
SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"
DRONE_NAMES = ["Drone0", "Drone1", "Drone2"]
NUM_DRONES = len(DRONE_NAMES)

# Altitude et sécurité
TARGET_ALTITUDE = -3.0
ALTITUDE_MARGIN = 0.3
DRONE_RADIUS = 1.0
SAFETY_MARGIN = 0.5
STOP_RADIUS = DRONE_RADIUS + SAFETY_MARGIN  # 1.5m

# === DISTANCES DE SÉCURITÉ INTER-DRONE ===
MIN_DRONE_DISTANCE = 3.0      # Distance minimale entre 2 drones
REPULSION_RANGE = 8.0          # Distance d'activation de la répulsion
REPULSION_STRENGTH = 0.8       # Force de répulsion (0-1)
COLLISION_THRESHOLD = 2.0      # Arrêt d'urgence si < 2m

# Vitesses
CRUISE_SPEED = 3.0
PLAN_SPEED = 1.4
EMERGENCY_BACK = -1.0
CONTROL_DT = 0.05  # 20 Hz

# Lidar
MIN_DISTANCE = 0.3
MAX_DISTANCE = 50.0
CLEAR_CONE_DEG = 45.0
CLEAR_RANGE = 8.0
PLAN_CONE_DEG = 80.0
PLAN_PITCH_DEG = 15.0
STEP_DISTANCE = 5.0
CLEAR_SAMPLE_STEP = 0.5
PLAN_CONE_FALLBACK = 140.0
PLAN_PITCH_FALLBACK = 25.0
PLAN_CONE_WIDE = 170.0
PLAN_PITCH_WIDE = 35.0
PLAN_YAW_FULL_SWEEP = 24
PLAN_PITCH_FULL_SWEEP = 9
PLAN_HOLD_TIME = 0.8
REUSE_CHECK_DISTANCE = 3.0

# === ZONES DE PATROUILLE SÉPARÉES PAR DRONE ===
# Chaque drone a sa propre zone concentrique pour éviter les collisions
PATROL_SIZE = 60.0
DRONE_ZONES = {
    "Drone0": [  # Zone extérieure (60m)
        (PATROL_SIZE / 2, PATROL_SIZE / 2, TARGET_ALTITUDE),
        (PATROL_SIZE / 2, -PATROL_SIZE / 2, TARGET_ALTITUDE),
        (-PATROL_SIZE / 2, -PATROL_SIZE / 2, TARGET_ALTITUDE),
        (-PATROL_SIZE / 2, PATROL_SIZE / 2, TARGET_ALTITUDE),
    ],
    "Drone1": [  # Zone intermédiaire (40m - 66% de la taille)
        (PATROL_SIZE * 0.33, PATROL_SIZE * 0.33, TARGET_ALTITUDE),
        (PATROL_SIZE * 0.33, -PATROL_SIZE * 0.33, TARGET_ALTITUDE),
        (-PATROL_SIZE * 0.33, -PATROL_SIZE * 0.33, TARGET_ALTITUDE),
        (-PATROL_SIZE * 0.33, PATROL_SIZE * 0.33, TARGET_ALTITUDE),
    ],
    "Drone2": [  # Zone centrale (20m - 33% de la taille)
        (PATROL_SIZE * 0.17, PATROL_SIZE * 0.17, TARGET_ALTITUDE),
        (PATROL_SIZE * 0.17, -PATROL_SIZE * 0.17, TARGET_ALTITUDE),
        (-PATROL_SIZE * 0.17, -PATROL_SIZE * 0.17, TARGET_ALTITUDE),
        (-PATROL_SIZE * 0.17, PATROL_SIZE * 0.17, TARGET_ALTITUDE),
    ],
}

# === DÉLAIS DE DÉCOLLAGE ÉCHELONNÉS ===
# Évite la convergence au sol
DRONE_START_DELAYS = {
    "Drone0": 0.0,
    "Drone1": 2.0,   # +2 secondes
    "Drone2": 4.0,   # +4 secondes
}

WAYPOINT_ARRIVAL_RADIUS = 3.0


drone_states: Dict[str, "DroneState"] = {}


def update_settings_json():
    """Active Lidar3D sur chaque drone avec positions échelonnées."""
    vehicles = {}
    start_positions = [
        (12.0, 0.0),  # Drone0 décalé sur X pour éviter l'arbre
        (8.0, 2.0),
        (16.0, 4.0),
    ]
    for i, drone_name in enumerate(DRONE_NAMES):
        # Positions de départ échelonnées (X différents, Y offset léger)
        start_x, start_y = start_positions[i]
        vehicles[drone_name] = {
            "VehicleType": "SimpleFlight",
            "X": float(start_x), "Y": float(start_y), "Z": 0.0,
            "EnableCollisionPassthrough": True,
            "Sensors": {
                "Lidar3D": {
                    "SensorType": 6,
                    "Enabled": True,
                    "NumberOfChannels": 16,
                    "VerticalFOVUpper": 25,
                    "VerticalFOVLower": -35,
                    "RotationsPerSecond": 6,
                    "PointsPerSecond": 180000,
                    "X": 0, "Y": 0, "Z": 0.8,
                    "Yaw": 0, "Pitch": 0, "Roll": 0,
                    "DrawDebugPoints": True,
                }
            },
        }

    settings = {
        "SettingsVersion": 2.0,
        "SimMode": "Multirotor",
        "ClockSpeed": 1.0,
        "Vehicles": vehicles,
    }
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"✓ Settings.json configuré ({NUM_DRONES} drones, zones séparées)")


def get_lidar_3d(client: airsim.MultirotorClient, drone_name: str) -> np.ndarray:
    try:
        lidar = client.getLidarData(lidar_name="Lidar3D", vehicle_name=drone_name)
        if len(lidar.point_cloud) < 3:
            return np.empty((0, 3), dtype=np.float32)
        pts = np.array(lidar.point_cloud, dtype=np.float32).reshape(-1, 3)
        d = np.linalg.norm(pts, axis=1)
        mask = (d >= MIN_DISTANCE) & (d <= MAX_DISTANCE)
        return pts[mask]
    except Exception:
        return np.empty((0, 3), dtype=np.float32)


def get_all_drone_positions(client: airsim.MultirotorClient, drone_names: List[str],
                            states: Dict[str, "DroneState"] = None) -> Dict[str, np.ndarray]:
    """Récupère la position de TOUS les drones - cache prioritaire."""
    positions = {}
    for drone_name in drone_names:
        state_obj = states.get(drone_name) if states else None
        cached = state_obj.get_last_state() if state_obj else None
        if cached is not None:
            pos = cached.kinematics_estimated.position
            positions[drone_name] = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float32)
            continue
        try:
            state = client.getMultirotorState(vehicle_name=drone_name)
            pos = state.kinematics_estimated.position
            positions[drone_name] = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float32)
        except Exception as e:
            print(f"⚠️ Erreur lecture position {drone_name}: {e}")
            positions[drone_name] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    return positions


def compute_inter_drone_repulsion(drone_pos: np.ndarray, all_positions: Dict[str, np.ndarray],
                                   drone_name: str) -> np.ndarray:
    """
    Calcule une force de répulsion de tous les autres drones.
    Retourne vecteur de répulsion normalisé.
    """
    repulsion = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    for other_name, other_pos in all_positions.items():
        if other_name == drone_name:
            continue

        diff = drone_pos - other_pos
        dist = np.linalg.norm(diff)

        # Alerte collision imminente
        if dist < COLLISION_THRESHOLD:
            print(f"🚨 {drone_name} trop proche de {other_name}: {dist:.2f}m!")

        # Force de répulsion si dans la zone d'influence
        if dist > 1e-6 and dist < REPULSION_RANGE:
            direction = diff / dist  # Normaliser
            strength = REPULSION_STRENGTH * (1.0 - dist / REPULSION_RANGE)  # Décroit avec distance
            repulsion += direction * strength

    # Normaliser si magnitude > 0
    mag = np.linalg.norm(repulsion)
    if mag > 1e-6:
        repulsion = repulsion / mag

    return repulsion


def quat_to_yaw(quat: airsim.Quaternionr) -> float:
    w, x, y, z = quat.w_val, quat.x_val, quat.y_val, quat.z_val
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def body_to_world(vec_body: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return rot @ vec_body


def forward_clear(pts_body: np.ndarray) -> bool:
    if _FAST_NAV_AVAILABLE:
        return bool(forward_clear_fast(pts_body, CLEAR_CONE_DEG, CLEAR_RANGE))
    if pts_body.size == 0:
        return True
    angles = np.degrees(np.arctan2(pts_body[:, 1], pts_body[:, 0]))
    dist = np.linalg.norm(pts_body, axis=1)
    mask = (np.abs(angles) < CLEAR_CONE_DEG) & (dist < CLEAR_RANGE)
    return not np.any(mask)


def nearest_distance_along_dir(pts_body: np.ndarray, dir_body: np.ndarray, ang_tol_deg: float) -> float:
    if _FAST_NAV_AVAILABLE:
        return float(nearest_distance_along_dir_fast(pts_body, dir_body, ang_tol_deg))
    if pts_body.size == 0:
        return 999.0
    ang = np.degrees(np.arctan2(pts_body[:, 1], pts_body[:, 0]))
    dir_ang = math.degrees(math.atan2(dir_body[1], dir_body[0]))
    diff = np.abs((ang - dir_ang + 180) % 360 - 180)
    mask = diff <= ang_tol_deg
    if not np.any(mask):
        return 999.0
    return float(np.min(np.linalg.norm(pts_body[mask], axis=1)))


def segment_is_safe(drone_pos: np.ndarray, dir_world: np.ndarray, pts_world: np.ndarray, step: float) -> bool:
    if _FAST_NAV_AVAILABLE:
        return bool(segment_is_safe_fast(drone_pos, dir_world, pts_world, step, CLEAR_SAMPLE_STEP, STOP_RADIUS))
    if pts_world.size == 0:
        return True
    steps = np.arange(0.0, step + 1e-3, CLEAR_SAMPLE_STEP)
    for s in steps:
        p = drone_pos + dir_world * s
        dists = np.linalg.norm(pts_world - p, axis=1)
        if np.any(dists < STOP_RADIUS):
            return False
    return True


def _score_with_cone(drone_pos: np.ndarray, yaw: float, waypoint: np.ndarray,
                     pts_body: np.ndarray, pts_world: np.ndarray,
                     cone_deg: float, pitch_deg: float) -> Tuple[np.ndarray, float]:
    best_dir = None
    best_score = -1e9
    to_wp = waypoint - drone_pos
    dist_wp = np.linalg.norm(to_wp)
    to_wp_unit = to_wp / (dist_wp + 1e-6)

    yaw_offsets = np.linspace(-cone_deg, cone_deg, 13)
    pitch_offsets = np.linspace(-pitch_deg, pitch_deg, 5)

    for dyaw in yaw_offsets:
        for dpitch in pitch_offsets:
            yaw_rad = math.radians(dyaw)
            pitch_rad = math.radians(dpitch)
            dir_body = np.array([
                math.cos(pitch_rad) * math.cos(yaw_rad),
                math.cos(pitch_rad) * math.sin(yaw_rad),
                math.sin(pitch_rad),
            ], dtype=np.float32)
            clearance = nearest_distance_along_dir(pts_body, dir_body, ang_tol_deg=8.0)
            if clearance < STOP_RADIUS * 1.5:
                continue
            dir_world = body_to_world(dir_body, yaw)
            if not segment_is_safe(drone_pos, dir_world, pts_world, STEP_DISTANCE):
                continue
            align = float(np.dot(dir_world, to_wp_unit))
            progress = align * STEP_DISTANCE
            score = 3.0 * progress + 0.8 * clearance - 1.0 * abs(dpitch)
            if score > best_score:
                best_score = score
                best_dir = dir_world
    return best_dir, best_score


def score_candidates(drone_pos: np.ndarray, yaw: float, waypoint: np.ndarray,
                    pts_body: np.ndarray, pts_world: np.ndarray) -> Tuple[np.ndarray, float]:
    # Passage 1
    dir1, score1 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_DEG, PLAN_PITCH_DEG)
    if dir1 is not None:
        return dir1, score1
    # Passage 2
    dir2, score2 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_FALLBACK, PLAN_PITCH_FALLBACK)
    if dir2 is not None:
        return dir2, score2
    # Passage 3
    dir3, score3 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_WIDE, PLAN_PITCH_WIDE)
    if dir3 is not None:
        return dir3, score3
    # Balayage complet
    yaw_offsets = np.linspace(-180.0, 180.0, PLAN_YAW_FULL_SWEEP)
    pitch_offsets = np.linspace(-45.0, 45.0, PLAN_PITCH_FULL_SWEEP)
    best_dir = None
    best_score = -1e9
    to_wp = waypoint - drone_pos
    dist_wp = np.linalg.norm(to_wp)
    to_wp_unit = to_wp / (dist_wp + 1e-6)
    for dyaw in yaw_offsets:
        for dpitch in pitch_offsets:
            yaw_rad = math.radians(dyaw)
            pitch_rad = math.radians(dpitch)
            dir_body = np.array([
                math.cos(pitch_rad) * math.cos(yaw_rad),
                math.cos(pitch_rad) * math.sin(yaw_rad),
                math.sin(pitch_rad),
            ], dtype=np.float32)
            clearance = nearest_distance_along_dir(pts_body, dir_body, ang_tol_deg=10.0)
            if clearance < STOP_RADIUS * 1.2:
                continue
            dir_world = body_to_world(dir_body, yaw)
            if not segment_is_safe(drone_pos, dir_world, pts_world, STEP_DISTANCE):
                continue
            align = float(np.dot(dir_world, to_wp_unit))
            progress = align * STEP_DISTANCE
            score = 4.0 * progress + 0.6 * clearance - 0.5 * abs(dpitch)
            if score > best_score:
                best_score = score
                best_dir = dir_world
    if best_dir is not None:
        return best_dir, best_score
    return None, -1e9


class DroneState:
    """État d'un drone unique (threaded)."""
    def __init__(self, drone_name: str, waypoints: List[Tuple[float, float, float]]):
        self.drone_name = drone_name
        self.waypoints = waypoints
        self.current_wp = 0
        self.traj = []
        self.mode = "TAKEOFF"
        self.last_plan_time = 0.0
        self.active_dir = None
        self.active_dir_expire = 0.0
        self.log_records = []
        self.takeoff_time = None
        self.start_delay = DRONE_START_DELAYS.get(drone_name, 0.0)
        self.is_ready = False

        # Threaded cache
        self.lock = threading.Lock()
        self.last_state = None
        self.last_lidar = np.empty((0, 3), dtype=np.float32)
        self.last_state_time = 0.0
        self.last_lidar_time = 0.0

    def log(self, data: list):
        with self.lock:
            self.log_records.append(data)

    def start_workers(self):
        def state_worker():
            local_client = airsim.MultirotorClient()
            local_client.confirmConnection()
            while True:
                try:
                    state = local_client.getMultirotorState(vehicle_name=self.drone_name)
                    with self.lock:
                        self.last_state = state
                        self.last_state_time = time.time()
                except Exception:
                    pass
                time.sleep(CONTROL_DT)

        def lidar_worker():
            local_client = airsim.MultirotorClient()
            local_client.confirmConnection()
            while True:
                try:
                    pts = get_lidar_3d(local_client, self.drone_name)
                    with self.lock:
                        self.last_lidar = pts
                        self.last_lidar_time = time.time()
                except Exception:
                    pass
                time.sleep(CONTROL_DT)

        threading.Thread(target=state_worker, daemon=True).start()
        threading.Thread(target=lidar_worker, daemon=True).start()

    def get_last_state(self):
        with self.lock:
            return self.last_state

    def get_last_lidar(self) -> np.ndarray:
        with self.lock:
            if self.last_lidar is None:
                return np.empty((0, 3), dtype=np.float32)
            return self.last_lidar


def main():
    global drone_states

    print("=" * 70)
    print("🚁 NAVIGATION MULTI-DRONE STABLE - ZONES SÉPARÉES (THREADED)")
    print("=" * 70)
    print(f"📍 Drones: {DRONE_NAMES}")
    print(f"📍 Zones: Concentriques (60m → 40m → 20m)")
    print(f"📍 Répulsion inter-drone: ACTIVÉE")
    print(f"📍 Distance sécurité: {MIN_DRONE_DISTANCE}m")
    print("=" * 70)

    update_settings_json()
    input("✓ Lance AirSim puis appuie sur Entrée...")

    client = airsim.MultirotorClient()
    client.confirmConnection()

    # Initialisation
    drone_states = {}
    for drone_name in DRONE_NAMES:
        print(f"📍 Init {drone_name}...")
        client.enableApiControl(True, drone_name)
        client.armDisarm(True, drone_name)
        waypoints = DRONE_ZONES.get(drone_name, DRONE_ZONES["Drone0"])
        drone_states[drone_name] = DroneState(drone_name, waypoints)

    print("✓ Tous les drones initialisés")

    # Démarrer les threads de capture
    for drone_name in DRONE_NAMES:
        drone_states[drone_name].start_workers()

    # Décollage échelonné
    for drone_name in DRONE_NAMES:
        state = drone_states[drone_name]
        if state.start_delay > 0.001:
            print(f"⏳ {drone_name}: attente {state.start_delay}s avant décollage...")
            time.sleep(state.start_delay)
        print(f"⏳ Décollage {drone_name}...")
        client.takeoffAsync(vehicle_name=drone_name).join()
        state.takeoff_time = time.time()
        state.is_ready = True
        time.sleep(0.5)

    # Montée
    print("⏳ Montée à l'altitude cible...")
    tasks = []
    for drone_name in DRONE_NAMES:
        task = client.moveToZAsync(TARGET_ALTITUDE, 1.0, vehicle_name=drone_name)
        tasks.append(task)
    for task in tasks:
        task.join()
    time.sleep(1.0)

    # Transit vers premier waypoint (dans ses zones respectives)
    print("➡️  Transit vers premier WP de chaque zone...")
    tasks = []
    for drone_name in DRONE_NAMES:
        state = drone_states[drone_name]
        first_wp = state.waypoints[0]
        task = client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], PLAN_SPEED,
                                         vehicle_name=drone_name)
        tasks.append(task)
    for task in tasks:
        task.join()
    time.sleep(0.5)

    print("✓ Boucle de navigation démarrée")

    iteration = 0

    # Visualisation
    plt.ion()
    fig_live = plt.figure(figsize=(12, 8))
    mngr = plt.get_current_fig_manager()
    try:
        mngr.window.wm_geometry("+2400+20")
    except Exception:
        pass

    axes_local = []
    scatter_lidar_list = []
    scatter_drone_list = []
    scatter_target_list = []

    for i in range(NUM_DRONES):
        ax = fig_live.add_subplot(2, 3, i+1)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-20, 20)
        ax.set_xlabel('X rel (m)', fontsize=7)
        ax.set_ylabel('Y rel (m)', fontsize=7)
        ax.set_title(f'LIDAR {DRONE_NAMES[i]}', fontsize=8)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)

        scatter_lidar = ax.scatter([], [], c='red', s=1, alpha=0.5)
        scatter_drone = ax.scatter([0], [0], c='blue', s=80, marker='o')
        scatter_target = ax.scatter([], [], c='green', s=60, marker='*')
        circle_critical = plt.Circle((0, 0), STOP_RADIUS, color='red', fill=False,
                                     linestyle='--', linewidth=1, alpha=0.6)
        ax.add_patch(circle_critical)

        axes_local.append(ax)
        scatter_lidar_list.append(scatter_lidar)
        scatter_drone_list.append(scatter_drone)
        scatter_target_list.append(scatter_target)

    # Subplot global
    ax_global = fig_live.add_subplot(2, 3, NUM_DRONES + 1)
    ax_global.set_xlim(-PATROL_SIZE, PATROL_SIZE)
    ax_global.set_ylim(-PATROL_SIZE, PATROL_SIZE)
    ax_global.set_xlabel('X (m)', fontsize=7)
    ax_global.set_ylabel('Y (m)', fontsize=7)
    ax_global.set_title('Zones Patrouille', fontsize=8)
    ax_global.set_aspect('equal')
    ax_global.grid(True, alpha=0.3)
    ax_global.tick_params(labelsize=6)

    # Zones concentriques
    colors = ['blue', 'red', 'green']
    for idx, drone_name in enumerate(DRONE_NAMES):
        zone = DRONE_ZONES[drone_name]
        zx = [w[0] for w in zone] + [zone[0][0]]
        zy = [w[1] for w in zone] + [zone[0][1]]
        ax_global.plot(zx, zy, color=colors[idx], linewidth=2, alpha=0.6, label=drone_name)
        ax_global.scatter([z[0] for z in zone], [z[1] for z in zone],
                         c=colors[idx], s=40, marker='s', alpha=0.5)

    trajectory_lines = []
    scatter_drones_global = []
    for i, drone_name in enumerate(DRONE_NAMES):
        line, = ax_global.plot([], [], color=colors[i], alpha=0.5, linewidth=0.8)
        scatter = ax_global.scatter([], [], c=colors[i], s=60, marker='o', edgecolors='black', linewidths=1)
        trajectory_lines.append(line)
        scatter_drones_global.append(scatter)
    ax_global.legend(fontsize=7)

    plt.tight_layout(pad=0.5)
    plt.draw()
    plt.pause(0.001)

    # === BOUCLE PRINCIPALE ===
    while True:
        now = time.time()

        # Récupérer positions de TOUS les drones (cache)
        all_positions = get_all_drone_positions(client, DRONE_NAMES, drone_states)

        for drone_idx, drone_name in enumerate(DRONE_NAMES):
            state = drone_states[drone_name]

            if not state.is_ready:
                continue

            # État du drone (cache)
            cached_state = state.get_last_state()
            if cached_state is None:
                try:
                    cached_state = client.getMultirotorState(vehicle_name=drone_name)
                except Exception as e:
                    print(f"⚠️ Erreur état {drone_name}: {e}")
                    continue
            pos = cached_state.kinematics_estimated.position
            ori = cached_state.kinematics_estimated.orientation
            yaw = quat_to_yaw(ori)
            drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float32)

            state.traj.append(drone_pos.copy())

            # Waypoint courant (dans SA zone)
            target = np.array(state.waypoints[state.current_wp], dtype=np.float32)
            to_target = target - drone_pos
            dist_target = np.linalg.norm(to_target)

            if dist_target < WAYPOINT_ARRIVAL_RADIUS:
                state.current_wp = (state.current_wp + 1) % len(state.waypoints)
                print(f"✓ {drone_name} WP {state.current_wp} atteint")
                continue

            desired_yaw = math.degrees(math.atan2(to_target[1], to_target[0]))

            # === DÉTECTION INTER-DRONE ===
            pts_body = state.get_last_lidar()
            if pts_body.size == 0:
                pts_body = get_lidar_3d(client, drone_name)
            repulsion_force = compute_inter_drone_repulsion(drone_pos, all_positions, drone_name)

            min_dist = float(np.min(np.linalg.norm(pts_body, axis=1))) if pts_body.size > 0 else 999.0

            # Collision 360° immédiate
            if pts_body.size > 0 and np.min(np.linalg.norm(pts_body, axis=1)) < STOP_RADIUS:
                print(f"🚨 {drone_name}: STOP proche, recul")
                client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                client.moveByVelocityAsync(EMERGENCY_BACK, 0, 0, 0.5, vehicle_name=drone_name).join()
                continue

            # Projection points monde
            if pts_body.size > 0:
                pts_world = body_to_world(pts_body.T, yaw).T + drone_pos
            else:
                pts_world = np.empty((0, 3), dtype=np.float32)

            # === CONTRÔLE NAVIGATION ===
            if state.active_dir is not None and now < state.active_dir_expire:
                if segment_is_safe(drone_pos, state.active_dir, pts_world, REUSE_CHECK_DISTANCE):
                    vx, vy, vz = state.active_dir * PLAN_SPEED

                    # AJOUTER RÉPULSION SI TROP PROCHE
                    if np.linalg.norm(repulsion_force) > 0.1:
                        vx, vy, vz = (np.array([vx, vy, vz]) - repulsion_force * PLAN_SPEED * 0.5).tolist()
                        state.mode = "PLAN-HOLD-AVOID"
                    else:
                        state.mode = "PLAN-HOLD"

                    client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                               yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                               vehicle_name=drone_name)
                else:
                    state.active_dir = None
            elif forward_clear(pts_body):
                # Avance rapide vers waypoint
                dir_world = to_target / (dist_target + 1e-6)

                # APPLIQUER RÉPULSION
                if np.linalg.norm(repulsion_force) > 0.1:
                    dir_world = dir_world * 0.7 - repulsion_force * 0.3
                    dir_world = dir_world / (np.linalg.norm(dir_world) + 1e-6)
                    state.mode = "CRUISE-AVOID"
                else:
                    state.mode = "CRUISE"

                vx, vy, vz = dir_world * CRUISE_SPEED
                client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                           vehicle_name=drone_name)
                state.active_dir = None
            else:
                # Planification locale
                if now - state.last_plan_time < 0.2:
                    client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                    continue
                best_dir, score = score_candidates(drone_pos, yaw, target, pts_body, pts_world)
                state.last_plan_time = now
                if best_dir is None:
                    print(f"⚠️ {drone_name}: Aucun corridor sûr")
                    client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                    state.mode = "HOLD"
                    state.active_dir = None
                    continue
                seg = best_dir * min(STEP_DISTANCE, dist_target)
                goal = drone_pos + seg
                print(f"↪️ {drone_name}: Plan {np.linalg.norm(seg):.1f}m")
                client.moveToPositionAsync(float(goal[0]), float(goal[1]), float(goal[2]),
                                           PLAN_SPEED,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                           vehicle_name=drone_name)
                state.mode = "PLAN"
                state.active_dir = best_dir
                state.active_dir_expire = now + PLAN_HOLD_TIME

            # Garde-fou altitude
            z_err = drone_pos[2] - TARGET_ALTITUDE
            if abs(z_err) > ALTITUDE_MARGIN:
                vz = -z_err * 1.0
                vz = max(min(vz, 1.5), -1.5)
                client.moveByVelocityAsync(0, 0, float(vz), CONTROL_DT, vehicle_name=drone_name)

            # Log
            state.log([
                time.time(),
                drone_pos[0], drone_pos[1], drone_pos[2],
                state.mode,
                dist_target,
                state.current_wp,
                min_dist,
                len(pts_body),
                np.linalg.norm(repulsion_force),
            ])

            # Visualisation toutes les 3 itérations
            if iteration % 3 == 0:
                if pts_body.size > 0:
                    lidar_xy = pts_body[:, :2]
                    scatter_lidar_list[drone_idx].set_offsets(lidar_xy)
                    dists_xy = np.sqrt(lidar_xy[:, 0] ** 2 + lidar_xy[:, 1] ** 2)
                    colors_lidar = np.where(dists_xy < STOP_RADIUS, 'red', 'orange')
                    scatter_lidar_list[drone_idx].set_color(colors_lidar)
                else:
                    scatter_lidar_list[drone_idx].set_offsets(np.empty((0, 2)))
                target_rel = target[:2] - drone_pos[:2]
                scatter_target_list[drone_idx].set_offsets([target_rel])
                scatter_drone_list[drone_idx].set_offsets([[0, 0]])
                axes_local[drone_idx].set_title(
                    f'{drone_name} {state.mode} WP{state.current_wp}', fontsize=7)

                # Global
                scatter_drones_global[drone_idx].set_offsets([drone_pos[:2]])
                if len(state.traj) > 1:
                    traj_array = np.array(state.traj)
                    trajectory_lines[drone_idx].set_data(traj_array[:, 0], traj_array[:, 1])

        # Mise à jour figure
        if iteration % 3 == 0:
            fig_live.canvas.draw_idle()
            fig_live.canvas.flush_events()

        iteration += 1
        time.sleep(CONTROL_DT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⏹️  Arrêt utilisateur")
    finally:
        try:
            if not isinstance(drone_states, dict) or len(drone_states) == 0:
                raise RuntimeError("Aucun état drone pour bilan")
            print("\n📊 GÉNÉRATION DES BILANS...")
            for drone_name in DRONE_NAMES:
                state = drone_states.get(drone_name)
                if state is None or len(state.log_records) == 0:
                    continue

                log_path = f"forward_stable_{drone_name}_{int(time.time())}.csv"
                header = "time,x,y,z,mode,dist_to_target,waypoint,min_dist,pts_count,repulsion_mag"
                np.savetxt(log_path, np.array(state.log_records, dtype=object), delimiter=",",
                          fmt="%s", header=header, comments="")
                print(f"✓ Log {drone_name}: {log_path}")

                logs = np.array(state.log_records, dtype=object)
                duration = float(logs[-1, 0]) - float(logs[0, 0])
                dist_travel = 0.0
                if len(state.traj) > 1:
                    arr_traj = np.array(state.traj)
                    dist_travel = float(np.sum(np.linalg.norm(np.diff(arr_traj, axis=0), axis=1)))
                min_clear = float(np.min(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 999.0
                mean_clear = float(np.mean(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 0.0
                max_repulsion = float(np.max(logs[:, 9].astype(float))) if logs.shape[0] > 0 else 0.0

                print(f"\n📊 BILAN {drone_name}:")
                print(f"   • Durée: {duration:.1f}s")
                print(f"   • Distance: {dist_travel:.1f}m")
                print(f"   • Dégagement min: {min_clear:.2f}m | moyen: {mean_clear:.2f}m")
                print(f"   • Répulsion max: {max_repulsion:.2f}")

            # Visualisation finale
            if any(len(drone_states[d].traj) > 10 for d in DRONE_NAMES):
                fig = plt.figure(figsize=(14, 6))

                ax1 = fig.add_subplot(121, projection='3d')
                ax1.set_xlabel('X (m)')
                ax1.set_ylabel('Y (m)')
                ax1.set_zlabel('Z (m)')
                ax1.set_title('Trajectoires - Zones Séparées')

                colors = ['blue', 'red', 'green']
                for idx, drone_name in enumerate(DRONE_NAMES):
                    state = drone_states[drone_name]
                    if len(state.traj) > 1:
                        traj_arr = np.array(state.traj)
                        zone = DRONE_ZONES[drone_name]
                        zx = [w[0] for w in zone]
                        zy = [w[1] for w in zone]
                        zz = [w[2] for w in zone]
                        ax1.plot(zx + [zx[0]], zy + [zy[0]], zz + [zz[0]], 'o--',
                                color=colors[idx], alpha=0.4, linewidth=1)
                        ax1.plot(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2], '-',
                                linewidth=2, alpha=0.7, color=colors[idx], label=drone_name)

                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2 = fig.add_subplot(122)
                ax2.set_aspect('equal')
                ax2.set_xlabel('X (m)')
                ax2.set_ylabel('Y (m)')
                ax2.set_title('Vue XY - Zones de Patrouille')
                ax2.grid(True, alpha=0.3)

                for idx, drone_name in enumerate(DRONE_NAMES):
                    state = drone_states[drone_name]
                    zone = DRONE_ZONES[drone_name]
                    zx = [w[0] for w in zone] + [zone[0][0]]
                    zy = [w[1] for w in zone] + [zone[0][1]]
                    ax2.plot(zx, zy, color=colors[idx], linewidth=2, alpha=0.6, label=f'{drone_name} zone')
                    if len(state.traj) > 1:
                        traj_arr = np.array(state.traj)
                        ax2.plot(traj_arr[:, 0], traj_arr[:, 1], '-', linewidth=1.5,
                                alpha=0.7, color=colors[idx])

                ax2.legend(fontsize=8)
                plt.tight_layout()
                plt.show()

        except Exception as e:
            print(f"⚠️ Erreur bilan: {e}")
