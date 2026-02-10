"""
Navigation avant avec Lidar 3D (version smooth/rapide)
- Avance vite quand le cône avant est clair.
- Corridor conservé plus longtemps pour éviter les arrêts/replans fréquents.
- Replanification moins fréquente, mais fallback multi-cônes + balayage complet.
- Bilan + visualisation finale comme le script réactif.
"""
import json
import math
import time
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import cosysairsim as airsim

# --- Config générale ---
SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"
DRONE_NAME = "Drone0"
TARGET_ALTITUDE = -3.0
ALTITUDE_MARGIN = 0.3
DRONE_RADIUS = 1.0
SAFETY_MARGIN = 0.5
STOP_RADIUS = DRONE_RADIUS + SAFETY_MARGIN

# Vitesse / timing (plus rapide)
CRUISE_SPEED = 5.5
PLAN_SPEED = 3.2
EMERGENCY_BACK = -1.0
CONTROL_DT = 0.05

# Lidar
MIN_DISTANCE = 0.3
MAX_DISTANCE = 50.0
CLEAR_CONE_DEG = 45.0
CLEAR_RANGE = 8.0
PLAN_CONE_DEG = 80.0
PLAN_PITCH_DEG = 15.0
STEP_DISTANCE = 8.0
CLEAR_SAMPLE_STEP = 0.7
PLAN_CONE_FALLBACK = 140.0
PLAN_PITCH_FALLBACK = 25.0
PLAN_CONE_WIDE = 170.0
PLAN_PITCH_WIDE = 35.0
PLAN_YAW_FULL_SWEEP = 24
PLAN_PITCH_FULL_SWEEP = 9
PLAN_HOLD_TIME = 2.5          # corridor tenu plus longtemps
REUSE_CHECK_DISTANCE = 1.8
REPLAN_COOLDOWN = 0.45        # moins de pauses
SAFE_KEEP_DISTANCE = 2.0      # distance pour réutiliser une vitesse existante quand pas de corridor
VEL_SMOOTH_ALPHA = 0.5        # pondération sur la nouvelle consigne (plus faible = plus lissé)
MAX_ACCEL = 3.0               # limite d'accélération pour éviter les à-coups
YAW_SMOOTH_ALPHA = 0.35       # lissage du cap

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
    settings = {
        "SettingsVersion": 2.0,
        "SimMode": "Multirotor",
        "Vehicles": {
            DRONE_NAME: {
                "VehicleType": "SimpleFlight",
                "X": 0, "Y": 0, "Z": 0,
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
        },
    }
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    print("✓ Settings.json configuré (Lidar3D)")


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
    w, x, y, z = quat.w_val, quat.x_val, quat.y_val, quat.z_val
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def body_to_world(vec_body: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return rot @ vec_body


def smooth_velocity(prev_vel: np.ndarray, desired_vel: np.ndarray) -> np.ndarray:
    """Lissage + limite d'accélération pour éviter les saccades."""
    blended = (1.0 - VEL_SMOOTH_ALPHA) * prev_vel + VEL_SMOOTH_ALPHA * desired_vel
    delta = blended - prev_vel
    max_delta = MAX_ACCEL * CONTROL_DT
    norm = np.linalg.norm(delta)
    if norm > max_delta > 0:
        delta = delta / (norm + 1e-6) * max_delta
    return prev_vel + delta


def smooth_yaw(prev_yaw: float, desired_yaw: float) -> float:
    delta = (desired_yaw - prev_yaw + 180.0) % 360.0 - 180.0
    return prev_yaw + delta * YAW_SMOOTH_ALPHA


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
    dir1, score1 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_DEG, PLAN_PITCH_DEG)
    if dir1 is not None:
        return dir1, score1
    dir2, score2 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_FALLBACK, PLAN_PITCH_FALLBACK)
    if dir2 is not None:
        print("↪️ Fallback: corridor élargi trouvé")
        return dir2, score2
    dir3, score3 = _score_with_cone(drone_pos, yaw, waypoint, pts_body, pts_world, PLAN_CONE_WIDE, PLAN_PITCH_WIDE)
    if dir3 is not None:
        print("↪️ Fallback large: corridor très large trouvé")
        return dir3, score3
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
        print("↪️ Balayage complet: corridor trouvé")
        return best_dir, best_score
    return None, -1e9


def main():
    print("=" * 60)
    print("NAVIGATION AVANT SMOOTH (Lidar 3D)")
    print("- Avance rapide si clair, corridor tenu plus longtemps")
    print("=" * 60)

    update_settings_json()
    input("Lance AirSim puis Entrée...")

    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True, DRONE_NAME)
    client.armDisarm(True, DRONE_NAME)

    print("⏳ Décollage...")
    client.takeoffAsync(vehicle_name=DRONE_NAME).join()
    time.sleep(1.0)

    client.moveToZAsync(TARGET_ALTITUDE, 1.2, vehicle_name=DRONE_NAME).join()
    time.sleep(1.0)

    first_wp = WAYPOINTS_3D[0]
    print(f"➡️  Transit vers le premier WP {first_wp}")
    client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], PLAN_SPEED,
                               vehicle_name=DRONE_NAME).join()
    time.sleep(0.5)

    print("✓ Prêt, boucle démarrée")

    current_wp = 0
    traj = []
    mode = "CRUISE"
    last_plan_time = 0.0
    iteration = 0
    active_dir = None
    active_dir_expire = 0.0
    log_records = []
    prev_vel = np.zeros(3, dtype=np.float32)
    prev_yaw_cmd = 0.0

    # Visu live
    plt.ion()
    fig_live = plt.figure(figsize=(6, 3))
    mngr = plt.get_current_fig_manager()
    try:
        mngr.window.wm_geometry("+2400+20")
    except Exception:
        pass
    ax_live = fig_live.add_subplot(121)
    ax_live.set_xlim(-20, 20)
    ax_live.set_ylim(-20, 20)
    ax_live.set_xlabel('X rel (m)', fontsize=7)
    ax_live.set_ylabel('Y rel (m)', fontsize=7)
    ax_live.set_title('LIDAR', fontsize=8)
    ax_live.set_aspect('equal')
    ax_live.grid(True, alpha=0.3)
    ax_live.tick_params(labelsize=6)
    scatter_lidar = ax_live.scatter([], [], c='red', s=1, alpha=0.5)
    scatter_drone = ax_live.scatter([0], [0], c='blue', s=80, marker='o')
    scatter_target = ax_live.scatter([], [], c='green', s=60, marker='*')
    circle_critical = plt.Circle((0, 0), STOP_RADIUS, color='red', fill=False, linestyle='--', linewidth=1, alpha=0.6)
    ax_live.add_patch(circle_critical)

    ax_global = fig_live.add_subplot(122)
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
    scatter_waypoints = ax_global.scatter(wp_x, wp_y, c='gray', s=60, marker='s', alpha=0.4, edgecolors='black', linewidths=0.5)
    scatter_current_wp = ax_global.scatter([], [], c='green', s=100, marker='s', edgecolors='black', linewidths=2)
    scatter_drone_global = ax_global.scatter([], [], c='blue', s=60, marker='o', edgecolors='black', linewidths=1)
    trajectory_line, = ax_global.plot([], [], 'b-', alpha=0.5, linewidth=0.8)
    for i, (x, y) in enumerate(zip(wp_x, wp_y)):
        ax_global.text(x, y + 3, f'{i}', ha='center', fontsize=7, fontweight='bold')
    plt.tight_layout(pad=0.5)
    plt.draw()
    plt.pause(0.001)

    try:
        while True:
            state = client.getMultirotorState(vehicle_name=DRONE_NAME)
            pos = state.kinematics_estimated.position
            ori = state.kinematics_estimated.orientation
            yaw = quat_to_yaw(ori)
            drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val], dtype=np.float32)
            traj.append(drone_pos.copy())

            target = np.array(WAYPOINTS_3D[current_wp], dtype=np.float32)
            to_target = target - drone_pos
            dist_target = np.linalg.norm(to_target)
            if dist_target < WAYPOINT_ARRIVAL_RADIUS:
                current_wp = (current_wp + 1) % len(WAYPOINTS_3D)
                print(f"✓ WP {current_wp} atteint, on continue")
                active_dir = None
                active_dir_expire = 0.0
                continue

            desired_yaw = math.degrees(math.atan2(to_target[1], to_target[0]))
            yaw_cmd = smooth_yaw(prev_yaw_cmd, desired_yaw)

            pts_body = get_lidar_3d(client, DRONE_NAME)
            min_dist = float(np.min(np.linalg.norm(pts_body, axis=1))) if pts_body.size > 0 else 999.0

            if pts_body.size > 0 and min_dist < STOP_RADIUS:
                print("🚨 STOP proche: recul")
                client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=DRONE_NAME)
                client.moveByVelocityAsync(EMERGENCY_BACK, 0, 0, 0.5, vehicle_name=DRONE_NAME).join()
                active_dir = None
                active_dir_expire = 0.0
                continue

            if pts_body.size > 0:
                pts_world = body_to_world(pts_body.T, yaw).T + drone_pos
            else:
                pts_world = np.empty((0, 3), dtype=np.float32)

            now = time.time()

            # Hysteresis: garder un corridor tant qu'il reste sûr
            if active_dir is not None and now < active_dir_expire:
                if segment_is_safe(drone_pos, active_dir, pts_world, REUSE_CHECK_DISTANCE):
                    desired_v = active_dir * PLAN_SPEED
                    smoothed_v = smooth_velocity(prev_vel, desired_v)
                    vx, vy, vz = smoothed_v
                    client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                               yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_cmd),
                                               vehicle_name=DRONE_NAME)
                    mode = "PLAN-HOLD"
                else:
                    active_dir = None
            elif forward_clear(pts_body):
                dir_world = to_target / (dist_target + 1e-6)
                desired_v = dir_world * CRUISE_SPEED
                smoothed_v = smooth_velocity(prev_vel, desired_v)
                vx, vy, vz = smoothed_v
                client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_cmd),
                                           vehicle_name=DRONE_NAME)
                mode = "CRUISE"
                active_dir = None
            else:
                if now - last_plan_time < REPLAN_COOLDOWN:
                    # Garder la dernière vitesse pour éviter les à-coups pendant le cooldown
                    vx, vy, vz = prev_vel
                    client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                               yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_cmd),
                                               vehicle_name=DRONE_NAME)
                    continue
                best_dir, score = score_candidates(drone_pos, yaw, target, pts_body, pts_world)
                last_plan_time = now
                if best_dir is None:
                    print("⚠️ Aucun corridor sûr, on garde la dernière vitesse si sûr")
                    # Si on a une vitesse précédente et qu'elle reste sûre sur une courte distance, on la conserve
                    if np.linalg.norm(prev_vel) > 0.1 and segment_is_safe(drone_pos, prev_vel / (np.linalg.norm(prev_vel)+1e-6), pts_world, SAFE_KEEP_DISTANCE):
                        vx, vy, vz = prev_vel
                        client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                                   yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_cmd),
                                                   vehicle_name=DRONE_NAME)
                        mode = "KEEP"
                    else:
                        vx = vy = vz = 0.0
                        client.moveByVelocityAsync(0, 0, 0, CONTROL_DT, vehicle_name=DRONE_NAME)
                        mode = "HOLD"
                        active_dir = None
                    continue
                seg = best_dir * min(STEP_DISTANCE, dist_target)
                print(f"↪️ Plan: corridor {np.linalg.norm(seg):.1f}m score {score:.1f}")
                desired_v = best_dir * PLAN_SPEED
                smoothed_v = smooth_velocity(prev_vel, desired_v)
                vx, vy, vz = smoothed_v
                client.moveByVelocityAsync(float(vx), float(vy), float(vz), CONTROL_DT,
                                           yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_cmd),
                                           vehicle_name=DRONE_NAME)
                mode = "PLAN"
                active_dir = best_dir
                active_dir_expire = now + PLAN_HOLD_TIME

            prev_vel = np.array([vx, vy, vz], dtype=np.float32) if 'vx' in locals() else prev_vel
            prev_yaw_cmd = yaw_cmd

            # Altitude garde-fou
            z_err = drone_pos[2] - TARGET_ALTITUDE
            if abs(z_err) > ALTITUDE_MARGIN:
                vz = -z_err * 0.8
                vz = max(min(vz, 1.5), -1.5)
                client.moveByVelocityAsync(0, 0, float(vz), CONTROL_DT, vehicle_name=DRONE_NAME)

            # Visu live (toutes les 3 itérations)
            if iteration % 3 == 0:
                if pts_body.size > 0:
                    lidar_xy = pts_body[:, :2]
                    scatter_lidar.set_offsets(lidar_xy)
                    dists_xy = np.sqrt(lidar_xy[:, 0] ** 2 + lidar_xy[:, 1] ** 2)
                    colors = np.where(dists_xy < STOP_RADIUS, 'red', 'green')
                    scatter_lidar.set_color(colors)
                else:
                    scatter_lidar.set_offsets(np.empty((0, 2)))
                target_rel = target[:2] - drone_pos[:2]
                scatter_target.set_offsets([target_rel])
                scatter_drone_global.set_offsets([drone_pos[:2]])
                current_wp_pos = WAYPOINTS_3D[current_wp]
                scatter_current_wp.set_offsets([current_wp_pos[:2]])
                if len(traj) > 1:
                    traj_array = np.array(traj)
                    trajectory_line.set_data(traj_array[:, 0], traj_array[:, 1])
                ax_global.set_title(f'WP{current_wp} {dist_target:.0f}m', fontsize=8)
                fig_live.canvas.draw_idle()
                fig_live.canvas.flush_events()

            log_records.append([
                time.time(),
                drone_pos[0], drone_pos[1], drone_pos[2],
                mode,
                dist_target,
                current_wp,
                min_dist,
                len(pts_body),
            ])

            iteration += 1
            time.sleep(CONTROL_DT)

    except KeyboardInterrupt:
        print("\n✓ Arrêt demandé")
    except Exception as e:
        print(f"✗ Erreur: {e}")
    finally:
        try:
            plt.ioff()
            plt.close(fig_live)
        except Exception:
            pass
        try:
            print("\n⏳ Atterrissage...")
            client.hoverAsync(vehicle_name=DRONE_NAME).join()
            time.sleep(1)
            client.landAsync(vehicle_name=DRONE_NAME).join()
            time.sleep(2)
            client.armDisarm(False, DRONE_NAME)
            client.enableApiControl(False, DRONE_NAME)
        except Exception:
            pass

        print("\n" + "=" * 60)
        print("GÉNÉRATION DES RÉSULTATS")
        print("=" * 60)

        try:
            if len(log_records) > 0:
                log_path = f"forward_smooth_log_{int(time.time())}.csv"
                header = "time,x,y,z,mode,dist_to_target,waypoint,min_dist,pts_count"
                np.savetxt(log_path, np.array(log_records, dtype=object), delimiter=",", fmt="%s", header=header, comments="")
                print(f"✓ Log sauvegardé: {log_path}")

                logs = np.array(log_records, dtype=object)
                duration = float(logs[-1, 0]) - float(logs[0, 0])
                dist_travel = 0.0
                if len(traj) > 1:
                    arr_traj = np.array(traj)
                    dist_travel = float(np.sum(np.linalg.norm(np.diff(arr_traj, axis=0), axis=1)))
                min_clear = float(np.min(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 999.0
                mean_clear = float(np.mean(logs[:, 7].astype(float))) if logs.shape[0] > 0 else 0.0
                print("\n📊 BILAN:")
                print(f"   • Durée: {duration:.1f}s ({len(logs)} frames)")
                print(f"   • Distance parcourue: {dist_travel:.1f}m")
                print(f"   • Dégagement min: {min_clear:.2f}m | moyen: {mean_clear:.2f}m")

            if len(traj) > 10:
                traj_arr = np.array(traj)
                fig = plt.figure(figsize=(12, 6))
                ax1 = fig.add_subplot(121, projection='3d')
                ax1.set_xlabel('X (m)')
                ax1.set_ylabel('Y (m)')
                ax1.set_zlabel('Z (m)')
                ax1.set_title('Trajectoire - Planner smooth')
                wp_x = [w[0] for w in WAYPOINTS_3D]
                wp_y = [w[1] for w in WAYPOINTS_3D]
                wp_z = [w[2] for w in WAYPOINTS_3D]
                ax1.scatter(wp_x, wp_y, wp_z, c='blue', s=120, marker='s', edgecolors='black', label='Waypoints')
                ax1.plot(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2], 'r-', linewidth=2, alpha=0.7, label='Trajectoire')
                ax1.scatter([traj_arr[0, 0]], [traj_arr[0, 1]], [traj_arr[0, 2]], c='lime', s=160, marker='o', label='Départ')
                ax1.scatter([traj_arr[-1, 0]], [traj_arr[-1, 1]], [traj_arr[-1, 2]], c='red', s=160, marker='X', label='Arrivée')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2 = fig.add_subplot(122)
                ax2.set_aspect('equal')
                ax2.set_xlabel('X (m)')
                ax2.set_ylabel('Y (m)')
                ax2.set_title('Vue XY - Trajectoire')
                ax2.grid(True, alpha=0.3)
                ax2.scatter(wp_x, wp_y, c='blue', s=120, marker='s', edgecolors='black', label='Waypoints')
                ax2.plot(traj_arr[:, 0], traj_arr[:, 1], 'r-', linewidth=2, alpha=0.7, label='Trajectoire')
                ax2.scatter([traj_arr[0, 0]], [traj_arr[0, 1]], c='lime', s=160, marker='o', label='Départ')
                ax2.scatter([traj_arr[-1, 0]], [traj_arr[-1, 1]], c='red', s=160, marker='X', label='Arrivée')
                ax2.legend()

                plt.tight_layout()
                plt.show()
        except Exception as e:
            print(f"⚠️ Bilan/visualisation non généré: {e}")


if __name__ == "__main__":
    main()
