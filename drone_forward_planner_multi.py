"""
Navigation avant avec Lidar 3D (corridor avant, décision blocante en obstacle).
VERSION MULTI-DRONE: gère plusieurs drones simultanément.
- Chaque drone avance rapide tant que le cône avant est clair.
- Si obstrué: pause, évalue plusieurs directions (yaw/pitch) dans l'hémisphère avant,
  choisit un segment sûr qui rapproche du waypoint tout en respectant le gabarit du drone (Ø ≈ 2 m).
- Collision 360°: si un point est trop proche, stop + recul court.
Hypothèses:
- Le Lidar est monté dans le repère du drone (AirSim par défaut) : +X avant, +Y droite, +Z bas.
- On aligne le yaw vers le waypoint à chaque itération pour garder la "voiture" orientée vers l'avant.
"""
import json
import math
import time
from typing import Tuple, List, Dict

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (utilisé pour aligner l'affichage avec l'ancien code)
import cosysairsim as airsim

# --- Config générale ---
SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"
DRONE_NAMES = ["Drone0", "Drone1", "Drone2"]  # Liste des drones à contrôler
NUM_DRONES = len(DRONE_NAMES)
TARGET_ALTITUDE = -3.0  # NED (vers le bas)
ALTITUDE_MARGIN = 0.3
DRONE_RADIUS = 1.0       # Rayon de sécurité (drone Ø ≈ 2 m)
SAFETY_MARGIN = 0.5
STOP_RADIUS = DRONE_RADIUS + SAFETY_MARGIN  # arrêt si obstacle 360° dedans

# Vitesse / timing
CRUISE_SPEED = 3.0        # Avance rapide quand clair
PLAN_SPEED = 1.4          # Vitesse sur segments planifiés
EMERGENCY_BACK = -1.0     # Recul d'urgence
CONTROL_DT = 0.05         # 20 Hz

# Lidar
MIN_DISTANCE = 0.3
MAX_DISTANCE = 50.0
CLEAR_CONE_DEG = 45.0     # demi-angle du cône avant pour décider "clair"
CLEAR_RANGE = 8.0         # portée dans le cône avant pour considérer clair (réduit pour moins de blocages)
PLAN_CONE_DEG = 80.0      # éventail de recherche yaw/pitch (passage 1)
PLAN_PITCH_DEG = 15.0
STEP_DISTANCE = 5.0       # longueur du segment planifié (plus court pour mieux contourner)
CLEAR_SAMPLE_STEP = 0.5   # pas pour vérifier collision sur le segment
PLAN_CONE_FALLBACK = 140.0    # passage 2
PLAN_PITCH_FALLBACK = 25.0
PLAN_CONE_WIDE = 170.0        # passage 3 (très large)
PLAN_PITCH_WIDE = 35.0
PLAN_YAW_FULL_SWEEP = 24      # passage final: nombre d'échantillons yaw sur 360°
PLAN_PITCH_FULL_SWEEP = 9     # passage final: nombre d'échantillons pitch
PLAN_HOLD_TIME = 0.8          # maintenir un corridor trouvé pendant ce temps si toujours sûr
REUSE_CHECK_DISTANCE = 3.0    # distance pour vérifier que le corridor actuel reste dégagé

# Waypoints (carré simple)
PATROL_SIZE = 60.0
WAYPOINTS_3D = [
    (PATROL_SIZE / 2, PATROL_SIZE / 2, TARGET_ALTITUDE),
    (PATROL_SIZE / 2, -PATROL_SIZE / 2, TARGET_ALTITUDE),
    (-PATROL_SIZE / 2, -PATROL_SIZE / 2, TARGET_ALTITUDE),
    (-PATROL_SIZE / 2, PATROL_SIZE / 2, TARGET_ALTITUDE),
]
WAYPOINT_ARRIVAL_RADIUS = 3.0


def update_settings_json():
    """Active un Lidar3D dense sur chaque drone."""
    vehicles = {}
    for i, drone_name in enumerate(DRONE_NAMES):
        # Position de départ échelonnée pour éviter les collisions au sol
        start_x = i * 5.0
        vehicles[drone_name] = {
            "VehicleType": "SimpleFlight",
            "X": start_x, "Y": 0, "Z": 0,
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
        "Vehicles": vehicles,
    }
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"✓ Settings.json configuré ({NUM_DRONES} drones)")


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


def quat_to_yaw(quat: airsim.Quaternionr) -> float:
    # AirSim quaternion to yaw (rad)
    w, x, y, z = quat.w_val, quat.x_val, quat.y_val, quat.z_val
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def body_to_world(vec_body: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return rot @ vec_body


def forward_clear(pts_body: np.ndarray) -> bool:
    if pts_body.size == 0:
        return True
    angles = np.degrees(np.arctan2(pts_body[:, 1], pts_body[:, 0]))
    dist = np.linalg.norm(pts_body, axis=1)
    mask = (np.abs(angles) < CLEAR_CONE_DEG) & (dist < CLEAR_RANGE)
    return not np.any(mask)


def nearest_distance_along_dir(pts_body: np.ndarray, dir_body: np.ndarray, ang_tol_deg: float) -> float:
    if pts_body.size == 0:
        return MAX_DISTANCE
    ang = np.degrees(np.arctan2(pts_body[:, 1], pts_body[:, 0]))
    dir_ang = math.degrees(math.atan2(dir_body[1], dir_body[0]))
    diff = np.abs((ang - dir_ang + 180) % 360 - 180)
    mask = diff <= ang_tol_deg
    if not np.any(mask):
        return MAX_DISTANCE
    return float(np.min(np.linalg.norm(pts_body[mask], axis=1)))


def segment_is_safe(drone_pos: np.ndarray, dir_world: np.ndarray, pts_world: np.ndarray, step: float) -> bool:
    if pts_world.size == 0:
        return True
    steps = np.arange(0.0, step + 1e-3, CLEAR_SAMPLE_STEP)
    for s in steps:
        p = drone_pos + dir_world * s
        dists = np.linalg.norm(pts_world - p, axis=1)
        if np.any(dists < STOP_RADIUS):
            return False
    return True


def _score_with_cone(drone_pos: np.ndarray, yaw: float, waypoint: np.ndarray, pts_body: np.ndarray,
                    pts_world: np.ndarray, cone_deg: float, pitch_deg: float) -> Tuple[np.ndarray, float]:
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


def score_candidates(drone_pos: np.ndarray, yaw: float, waypoint: np.ndarray, pts_body: np.ndarray, pts_world: np.ndarray) -> Tuple[np.ndarray, float]:
    # Premier passage: cône normal
    dir1, score1 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_DEG, PLAN_PITCH_DEG)
    if dir1 is not None:
        return dir1, score1
    # Si rien, élargir le cône pour tenter un détour
    dir2, score2 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_FALLBACK, PLAN_PITCH_FALLBACK)
    if dir2 is not None:
        print("↪️ Fallback: corridor élargi trouvé")
        return dir2, score2
    # Dernière tentative: cône très large
    dir3, score3 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_WIDE, PLAN_PITCH_WIDE)
    if dir3 is not None:
        print("↪️ Fallback large: corridor très large trouvé")
        return dir3, score3
    # Balayage complet: yaw 360°, pitch large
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
            # Favorise progrès vers cible mais accepte léger détour
            score = 4.0 * progress + 0.6 * clearance - 0.5 * abs(dpitch)
            if score > best_score:
                best_score = score
                best_dir = dir_world
    if best_dir is not None:
        print("↪️ Balayage complet: corridor trouvé")
        return best_dir, best_score
    return None, -1e9


class DroneState:
    """État d'un drone unique."""
    def __init__(self, drone_name: str):
        self.drone_name = drone_name
        self.current_wp = 0
        self.traj = []
        self.mode = "CRUISE"
        self.last_plan_time = 0.0
        self.active_dir = None
        self.active_dir_expire = 0.0
        self.log_records = []
        
    def log(self, data: list):
        """Ajoute une ligne de log."""
        self.log_records.append(data)


def main():
    print("=" * 60)
    print(f"NAVIGATION AVANT MULTI-DRONE (Lidar 3D)")
    print(f"- {NUM_DRONES} drones simultanés")
    print("=" * 60)

    update_settings_json()
    input("Lance AirSim puis Entrée...")

    client = airsim.MultirotorClient()
    client.confirmConnection()

    # Initialisation de tous les drones
    drone_states: Dict[str, DroneState] = {}
    for drone_name in DRONE_NAMES:
        print(f"📍 Initialisation {drone_name}...")
        client.enableApiControl(True, drone_name)
        client.armDisarm(True, drone_name)
        drone_states[drone_name] = DroneState(drone_name)

    # Décollage simultané
    print("⏳ Décollage de tous les drones...")
    tasks = []
    for drone_name in DRONE_NAMES:
        task = client.takeoffAsync(vehicle_name=drone_name)
        tasks.append(task)
    for task in tasks:
        task.join()
    time.sleep(1.0)

    # Montée à l'altitude cible
    print("⏳ Montée à l'altitude cible...")
    tasks = []
    for drone_name in DRONE_NAMES:
        task = client.moveToZAsync(TARGET_ALTITUDE, 1.0, vehicle_name=drone_name)
        tasks.append(task)
    for task in tasks:
        task.join()
    time.sleep(1.0)

    # Transit vers le premier waypoint
    print("➡️ Transit vers le premier WP...")
    first_wp = WAYPOINTS_3D[0]
    tasks = []
    for drone_name in DRONE_NAMES:
        task = client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], PLAN_SPEED,
                                         vehicle_name=drone_name)
        tasks.append(task)
    for task in tasks:
        task.join()
    time.sleep(0.5)

    print("✓ Prêt, boucle démarrée")

    iteration = 0

    # Visualisation live
    plt.ion()
    fig_live = plt.figure(figsize=(10, 6))
    mngr = plt.get_current_fig_manager()
    try:
        mngr.window.wm_geometry("+2400+20")
    except Exception:
        pass

    # Subplots pour chaque drone + global
    axes_local = []
    scatter_lidar_list = []
    scatter_drone_list = []
    scatter_target_list = []
    circle_critical_list = []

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
        circle_critical = plt.Circle((0, 0), STOP_RADIUS, color='red', fill=False, linestyle='--', linewidth=1, alpha=0.6)
        ax.add_patch(circle_critical)
        
        axes_local.append(ax)
        scatter_lidar_list.append(scatter_lidar)
        scatter_drone_list.append(scatter_drone)
        scatter_target_list.append(scatter_target)
        circle_critical_list.append(circle_critical)

    # Subplot global
    ax_global = fig_live.add_subplot(2, 3, NUM_DRONES + 1)
    ax_global.set_xlim(-PATROL_SIZE, PATROL_SIZE)
    ax_global.set_ylim(-PATROL_SIZE, PATROL_SIZE)
    ax_global.set_xlabel('X (m)', fontsize=7)
    ax_global.set_ylabel('Y (m)', fontsize=7)
    ax_global.set_title('Waypoints', fontsize=8)
    ax_global.set_aspect('equal')
    ax_global.grid(True, alpha=0.3)
    ax_global.tick_params(labelsize=6)
    
    wp_x = [w[0] for w in WAYPOINTS_3D]
    wp_y = [w[1] for w in WAYPOINTS_3D]
    ax_global.scatter(wp_x, wp_y, c='gray', s=60, marker='s', alpha=0.4, edgecolors='black', linewidths=0.5)
    for i, (x, y) in enumerate(zip(wp_x, wp_y)):
        ax_global.text(x, y + 3, f'{i}', ha='center', fontsize=7, fontweight='bold')
    
    # Trajectoires de chaque drone
    trajectory_lines = []
    scatter_drones_global = []
    colors = ['blue', 'red', 'green']
    for i, drone_name in enumerate(DRONE_NAMES):
        line, = ax_global.plot([], [], color=colors[i % len(colors)], alpha=0.5, linewidth=0.8, label=drone_name)
        scatter = ax_global.scatter([], [], c=colors[i % len(colors)], s=60, marker='o', edgecolors='black', linewidths=1)
        trajectory_lines.append(line)
        scatter_drones_global.append(scatter)
    ax_global.legend(fontsize=7)

    plt.tight_layout(pad=0.5)
    plt.draw()
    plt.pause(0.001)

    # Boucle principale
    while True:
        now = time.time()
        all_reached = True

        # Traitement de chaque drone
        for drone_idx, drone_name in enumerate(DRONE_NAMES):
            state = drone_states[drone_name]

            # État du drone
            try:
                multi_state = client.getMultirotorState(vehicle_name=drone_name)
                pos = multi_state.kinematics_estimated.position
                ori = multi_state.kinematics_estimated.orientation
                yaw = quat_to_yaw(ori)
                drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float32)
            except Exception as e:
                print(f"⚠️ Erreur lecture état {drone_name}: {e}")
                continue

            state.traj.append(drone_pos.copy())

            # Waypoint courant
            target = np.array(WAYPOINTS_3D[state.current_wp], dtype=np.float32)
            to_target = target - drone_pos
            dist_target = np.linalg.norm(to_target)

            if dist_target < WAYPOINT_ARRIVAL_RADIUS:
                state.current_wp = (state.current_wp + 1) % len(WAYPOINTS_3D)
                print(f"✓ {drone_name} WP {state.current_wp} atteint")
                all_reached = False
                continue

            all_reached = False

            # Yaw vers cible
            desired_yaw = math.degrees(math.atan2(to_target[1], to_target[0]))

            # Lidar
            pts_body = get_lidar_3d(client, drone_name)
            min_dist = float(np.min(np.linalg.norm(pts_body, axis=1))) if pts_body.size > 0 else 999.0

            # Collision 360 immédiate
            if pts_body.size > 0 and np.min(np.linalg.norm(pts_body, axis=1)) < STOP_RADIUS:
                print(f"🚨 {drone_name}: STOP proche, recul")
                client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                client.moveByVelocityAsync(EMERGENCY_BACK, 0, 0, 0.5, vehicle_name=drone_name).join()
                continue

            # Projection points en monde
            if pts_body.size > 0:
                pts_world = body_to_world(pts_body.T, yaw).T + drone_pos
            else:
                pts_world = np.empty((0, 3), dtype=np.float32)

            # Contrôle du drone
            if state.active_dir is not None and now < state.active_dir_expire:
                if segment_is_safe(drone_pos, state.active_dir, pts_world, REUSE_CHECK_DISTANCE):
                    vx, vy, vz = state.active_dir * PLAN_SPEED
                    client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                               yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                               vehicle_name=drone_name)
                    state.mode = "PLAN-HOLD"
                else:
                    state.active_dir = None
            elif forward_clear(pts_body):
                # Avance rapide
                dir_world = to_target / (dist_target + 1e-6)
                vx, vy, vz = dir_world * CRUISE_SPEED
                client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                           vehicle_name=drone_name)
                state.mode = "CRUISE"
                state.active_dir = None
            else:
                # Planification locale
                if now - state.last_plan_time < 0.2:
                    client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                    continue
                best_dir, score = score_candidates(drone_pos, yaw, target, pts_body, pts_world)
                state.last_plan_time = now
                if best_dir is None:
                    print(f"⚠️ {drone_name}: Aucun corridor sûr, attente")
                    client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=drone_name)
                    state.mode = "HOLD"
                    state.active_dir = None
                    continue
                seg = best_dir * min(STEP_DISTANCE, dist_target)
                goal = drone_pos + seg
                print(f"↪️ {drone_name}: Plan {np.linalg.norm(seg):.1f}m score {score:.1f}")
                client.moveToPositionAsync(float(goal[0]), float(goal[1]), float(goal[2]),
                                           PLAN_SPEED,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=desired_yaw),
                                           vehicle_name=drone_name)
                state.mode = "PLAN"
                state.active_dir = best_dir
                state.active_dir_expire = now + PLAN_HOLD_TIME

            # Altitude garde-fou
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
            ])

            # Mise à jour visuelle toutes les 3 itérations
            if iteration % 3 == 0:
                if pts_body.size > 0:
                    lidar_xy = pts_body[:, :2]
                    scatter_lidar_list[drone_idx].set_offsets(lidar_xy)
                    dists_xy = np.sqrt(lidar_xy[:, 0] ** 2 + lidar_xy[:, 1] ** 2)
                    colors_lidar = np.where(dists_xy < STOP_RADIUS, 'red', 'green')
                    scatter_lidar_list[drone_idx].set_color(colors_lidar)
                else:
                    scatter_lidar_list[drone_idx].set_offsets(np.empty((0, 2)))
                target_rel = target[:2] - drone_pos[:2]
                scatter_target_list[drone_idx].set_offsets([target_rel])
                scatter_drone_list[drone_idx].set_offsets([[0, 0]])
                axes_local[drone_idx].set_title(f'{drone_name} WP{state.current_wp} {dist_target:.0f}m', fontsize=8)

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

        # Stop si tous atteint derniers waypoints
        # (option: enlever pour boucle infinie)
        if all_reached and iteration > 100:
            print("\n✓ Tous les drones ont terminé la patrouille!")
            time.sleep(2.0)
            break

        time.sleep(CONTROL_DT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        # Fin de mission: bilan et logs
        try:
            for drone_name in DRONE_NAMES:
                state = drone_states.get(drone_name)
                if state is None or len(state.log_records) == 0:
                    continue

                log_path = f"forward_multi_log_{drone_name}_{int(time.time())}.csv"
                header = "time,x,y,z,mode,dist_to_target,waypoint,min_dist,pts_count"
                np.savetxt(log_path, np.array(state.log_records, dtype=object), delimiter=",", fmt="%s", header=header, comments="")
                print(f"✓ Log {drone_name} sauvegardé: {log_path}")

                logs = np.array(state.log_records, dtype=object)
                duration = float(logs[-1, 0]) - float(logs[0, 0])
                dist_travel = 0.0
                if len(state.traj) > 1:
                    arr_traj = np.array(state.traj)
                    dist_travel = float(np.sum(np.linalg.norm(np.diff(arr_traj, axis=0), axis=1)))
                min_clear = float(np.min(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 999.0
                mean_clear = float(np.mean(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 0.0
                
                print(f"\n📊 BILAN {drone_name}:")
                print(f"   • Durée: {duration:.1f}s ({len(logs)} frames)")
                print(f"   • Distance parcourue: {dist_travel:.1f}m")
                print(f"   • Dégagement min: {min_clear:.2f}m | moyen: {mean_clear:.2f}m")

            # Visualisation trajectoires
            if len(drone_states) > 0 and any(len(s.traj) > 10 for s in drone_states.values()):
                fig = plt.figure(figsize=(14, 6))
                
                ax1 = fig.add_subplot(121, projection='3d')
                ax1.set_xlabel('X (m)')
                ax1.set_ylabel('Y (m)')
                ax1.set_zlabel('Z (m)')
                ax1.set_title('Trajectoires - Planner avant (Multi-drone)')
                
                wp_x = [w[0] for w in WAYPOINTS_3D]
                wp_y = [w[1] for w in WAYPOINTS_3D]
                wp_z = [w[2] for w in WAYPOINTS_3D]
                ax1.scatter(wp_x, wp_y, wp_z, c='blue', s=120, marker='s', edgecolors='black', label='Waypoints')
                
                colors = ['red', 'green', 'orange']
                for idx, drone_name in enumerate(DRONE_NAMES):
                    state = drone_states[drone_name]
                    if len(state.traj) > 1:
                        traj_arr = np.array(state.traj)
                        ax1.plot(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2], '-', 
                                linewidth=2, alpha=0.7, color=colors[idx], label=drone_name)
                        ax1.scatter([traj_arr[0, 0]], [traj_arr[0, 1]], [traj_arr[0, 2]], 
                                   c=colors[idx], s=160, marker='o')
                        ax1.scatter([traj_arr[-1, 0]], [traj_arr[-1, 1]], [traj_arr[-1, 2]], 
                                   c=colors[idx], s=160, marker='X')

                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2 = fig.add_subplot(122)
                ax2.set_aspect('equal')
                ax2.set_xlabel('X (m)')
                ax2.set_ylabel('Y (m)')
                ax2.set_title('Vue XY - Trajectoires')
                ax2.grid(True, alpha=0.3)
                ax2.scatter(wp_x, wp_y, c='blue', s=120, marker='s', edgecolors='black', label='Waypoints')
                
                for idx, drone_name in enumerate(DRONE_NAMES):
                    state = drone_states[drone_name]
                    if len(state.traj) > 1:
                        traj_arr = np.array(state.traj)
                        ax2.plot(traj_arr[:, 0], traj_arr[:, 1], '-', 
                                linewidth=2, alpha=0.7, color=colors[idx], label=drone_name)
                        ax2.scatter([traj_arr[0, 0]], [traj_arr[0, 1]], 
                                   c=colors[idx], s=160, marker='o')
                        ax2.scatter([traj_arr[-1, 0]], [traj_arr[-1, 1]], 
                                   c=colors[idx], s=160, marker='X')

                ax2.legend()

                plt.tight_layout()
                plt.show()

        except Exception as e:
            print(f"⚠️ Bilan/visualisation non généré: {e}")
