import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
TARGET_ALTITUDE = -2.0
SPEED = 1.0

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

LIDAR_RADIUS = 5.0
LIDAR_POINTS = 360
LIDAR_ROT_PER_SEC = 5

MIN_DISTANCE = 0.2
MAX_DISTANCE = 50.0
OBSTACLE_THRESHOLD = 1.5

# PATROUILLE AUTONOME
PATROL_SIZE = 50.0
WAYPOINTS = [
    (PATROL_SIZE/2, PATROL_SIZE/2),
    (PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, PATROL_SIZE/2)
]
WAYPOINT_TOLERANCE = 2.0
OBSTACLE_THRESHOLD = 4.0  # Détection très précoce (base)
AVOID_DISTANCE = 5.0  # Distance de sécurité d'esquive (base)
BASE_OBS_THRESHOLD = 3.0
SPEED_FACTOR = 1.2
DENSITY_FACTOR = 0.015
NEAR_RADIUS = 6.0
MIN_REPULSE_GAIN = 0.6
MAX_REPULSE_GAIN = 2.5
# Planar projection window (keep points near drone height)
Z_PLANE_WINDOW = 0.6
# ---------------------------------------- #

def update_settings_json():
    settings = {
        "SettingsVersion": 2.0,
        "SimMode": "Multirotor",
        "Vehicles": {
            "Drone0": {
                "VehicleType": "SimpleFlight",
                "X": 0.0, "Y": 0.0, "Z": 0.0,
                "EnableCollisionPassthrough": True,
                "Sensors": {
                    "Lidar": {
                        "SensorType": 6,
                        "Enabled": True,
                        "NumberOfChannels": 1,
                        "RotationsPerSecond": LIDAR_ROT_PER_SEC,
                        "PointsPerSecond": LIDAR_POINTS * LIDAR_ROT_PER_SEC,
                        "X": 0, "Y": 0, "Z": 0.5,
                        "Pitch": 10,
                        "Roll": 0,
                        "Yaw": 0,
                        "DrawDebugPoints": True
                    },
                    "UltraUp": {
                        "SensorType": 5,
                        "Enabled": True,
                        "MinDistance": 0.05,
                        "MaxDistance": 10.0,
                        "X": 0, "Y": 0, "Z": 0.6,
                        "Pitch": 90,
                        "Roll": 0,
                        "Yaw": 0,
                        "DrawDebugPoints": True
                    }
                }
            }
        }
    }
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    print("✓ Settings.json configuré")

def get_lidar_points(client, drone_name, lidar_name="Lidar"):
    try:
        lidar_data = client.getLidarData(lidar_name=lidar_name, vehicle_name=drone_name)
        if len(lidar_data.point_cloud) < 3:
            return np.empty((0, 2))
        pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
        # Project to XY using z-gating to keep points near the drone plane
        z = pts[:, 2]
        dists = np.linalg.norm(pts[:, :2], axis=1)
        mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE) & (np.abs(z) <= Z_PLANE_WINDOW)
        planar = pts[mask, :2]
        if planar.size == 0:
            # fallback without z-gating if empty
            mask2 = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
            planar = pts[mask2, :2]
        return np.array(planar, copy=True)
    except:
        return np.empty((0, 2))

def get_lidar_points_3d(client, drone_name, lidar_name):
    try:
        lidar_data = client.getLidarData(lidar_name=lidar_name, vehicle_name=drone_name)
        if len(lidar_data.point_cloud) < 3:
            return np.empty((0, 3))
        pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
        dists = np.linalg.norm(pts[:, :2], axis=1)
        mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
        return np.array(pts[mask], copy=True)
    except:
        return np.empty((0, 3))

def get_ultra_up_distance(client, drone_name, sensor_name="UltraUp"):
    try:
        data = client.getDistanceSensorData(distance_sensor_name=sensor_name, vehicle_name=drone_name)
        # If sensor not ready or invalid, distance may be NaN or negative
        d = float(data.distance)
        if d <= 0 or np.isnan(d):
            return None
        return d
    except:
        return None

def has_upward_clearance(pts3d_up, climb_step=1.0, radius=1.0):
    """Return True if there is no obstacle within a vertical cylinder above the drone.
    - climb_step: required free height in meters
    - radius: horizontal radius to check around the drone (meters)
    """
    if pts3d_up.size == 0:
        return True
    # Keep points above (z>0) within cylinder radius and below climb_step
    z = pts3d_up[:, 2]
    r_xy = np.linalg.norm(pts3d_up[:, :2], axis=1)
    mask = (z > 0.0) & (z <= climb_step) & (r_xy <= radius)
    return not np.any(mask)

def check_obstacle_and_avoid(pts_2d, dyn_threshold):
    if pts_2d.size == 0:
        return False, 0, 0
    
    distances = np.linalg.norm(pts_2d, axis=1)
    min_dist = np.min(distances)
    
    # Esquive précoce et agressive (seuil dynamique)
    if min_dist < dyn_threshold:
        min_idx = np.argmin(distances)
        obstacle_dir = pts_2d[min_idx]
        
        # Calculer direction d'esquive perpendiculaire
        avoid_dir = np.array([-obstacle_dir[1], obstacle_dir[0]])
        norm = np.linalg.norm(avoid_dir)
        if norm > 1e-6:
            avoid_dir = avoid_dir / norm
        
        # Intensity augmente avec la proximité
        intensity = max(0.5, 1.0 - (min_dist / dyn_threshold))
        
        return True, avoid_dir[0] * SPEED * intensity, avoid_dir[1] * SPEED * intensity
    
    return False, 0, 0

def compute_dynamic_params(speed, pts_2d):
    if pts_2d.size > 0:
        dists = np.linalg.norm(pts_2d, axis=1)
        near_mask = dists < NEAR_RADIUS
        near_count = int(np.sum(near_mask))
    else:
        near_count = 0

    dyn_thresh = max(1.0, BASE_OBS_THRESHOLD + SPEED_FACTOR * speed + DENSITY_FACTOR * near_count)
    dyn_avoid = max(dyn_thresh + 1.0, AVOID_DISTANCE)
    kR = np.clip(0.8 + 0.4 * speed + 0.002 * near_count, MIN_REPULSE_GAIN, MAX_REPULSE_GAIN)
    return dyn_thresh, dyn_avoid, near_count, float(kR)

def get_velocity_to_waypoint(drone_pos, target):
    diff = np.array(target) - np.array(drone_pos[:2])
    distance = np.linalg.norm(diff)
    
    if distance < WAYPOINT_TOLERANCE:
        return 0, 0, True
    
    if distance > 1e-6:
        direction = diff / distance
        return direction[0] * SPEED, direction[1] * SPEED, False
    
    return 0, 0, False

def main():
    global CURRENT_WAYPOINT
    
    print("=== PATROUILLE AUTONOME BASSE ALTITUDE ===")
    update_settings_json()
    input("Lance AirSim puis appuie sur Entrée...")
    
    try:
        client = airsim.MultirotorClient()
        client.confirmConnection()
        drone_name = "Drone0"
        
        print("✓ Connexion établie")
        client.enableApiControl(True, drone_name)
        client.armDisarm(True, drone_name)
        
        print("⏳ Décollage...")
        client.takeoffAsync(vehicle_name=drone_name).join()
        print("✓ Drone en l'air")
        time.sleep(1)
        
        client.moveToZAsync(TARGET_ALTITUDE, SPEED, vehicle_name=drone_name).join()
        print(f"✓ Altitude {TARGET_ALTITUDE}m atteinte")
        time.sleep(1)
        
        print("=== PATROUILLE LANCÉE ===\n")
        
        current_waypoint = 0
        iteration = 0
        last_command_time = 0
        last_progress_check_time = time.time()
        last_progress_pos = None
        stuck_cooldown_until = 0.0
        
        # Initialiser la visualisation LIDAR (encore plus petit)
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3))
        
        # Positionner la fenêtre en haut à droite
        fig.canvas.manager.window.geometry("+1400+0")
        
        # Subplot 1: Vue radar polaire
        ax1.set_aspect('equal')
        ax1.set_xlim(-LIDAR_RADIUS, LIDAR_RADIUS)
        ax1.set_ylim(-LIDAR_RADIUS, LIDAR_RADIUS)
        ax1.set_title('Vue LIDAR')
        ax1.grid(True, alpha=0.3)
        scatter1 = ax1.scatter([], [], c='r', s=6, label='Points LIDAR')
        circle1 = plt.Circle((0, 0), OBSTACLE_THRESHOLD, color='orange', fill=False, linestyle='--', label='Seuil esquive')
        ax1.add_patch(circle1)
        ax1.legend()
        
        # Subplot 2: Vue cartésienne (waypoints + position)
        ax2.set_aspect('equal')
        ax2.set_xlim(-PATROL_SIZE-5, PATROL_SIZE+5)
        ax2.set_ylim(-PATROL_SIZE-5, PATROL_SIZE+5)
        ax2.set_title('Patrouille')
        ax2.grid(True, alpha=0.3)
        
        # Tracer les waypoints
        waypoint_x = [w[0] for w in WAYPOINTS] + [WAYPOINTS[0][0]]
        waypoint_y = [w[1] for w in WAYPOINTS] + [WAYPOINTS[0][1]]
        ax2.plot(waypoint_x, waypoint_y, 'b-', linewidth=2, label='Patrouille')
        ax2.scatter([w[0] for w in WAYPOINTS], [w[1] for w in WAYPOINTS], c='blue', s=100, marker='s')
        
        scatter2 = ax2.scatter([], [], c='green', s=200, marker='^', label='Drone')
        target_point = ax2.scatter([], [], c='red', s=100, marker='*', label='Cible')
        ax2.legend()
        
        last_draw_time = 0
        
        while True:
            try:
                # Récupérer l'état du drone
                drone_state = client.getMultirotorState(vehicle_name=drone_name)
                drone_pos = [
                    drone_state.kinematics_estimated.position.x_val,
                    drone_state.kinematics_estimated.position.y_val,
                    drone_state.kinematics_estimated.position.z_val
                ]
                
                # Récupérer LIDAR 3D et projeter en 2D (XY) avec z-gating
                pts_2d = get_lidar_points(client, drone_name, lidar_name="Lidar")
                
                # Calculer la vélocité vers le waypoint avec évitement par champ de répulsion
                target = WAYPOINTS[current_waypoint]
                vx, vy, waypoint_reached = get_velocity_to_waypoint(drone_pos, target)

                # Direction attractive (vers la cible)
                to_target = np.array([vx, vy])
                if np.linalg.norm(to_target) > 1e-6:
                    att_dir = to_target / (np.linalg.norm(to_target) + 1e-6)
                else:
                    att_dir = np.array([0.0, 0.0])

                # Paramètres dynamiques en fonction de la vitesse et de la densité
                dyn_thresh, dyn_avoid, near_count, kR = compute_dynamic_params(SPEED, pts_2d)

                # Champ de répulsion depuis les points LIDAR dans le rayon de sécurité
                repulse = np.array([0.0, 0.0])
                dist_min = 0.0
                if pts_2d.size > 0:
                    dists = np.linalg.norm(pts_2d, axis=1)
                    dist_min = float(np.min(dists))
                    safe_mask = dists <= dyn_avoid
                    close_pts = pts_2d[safe_mask]
                    close_d = dists[safe_mask]
                    for p, d in zip(close_pts, close_d):
                        if d < 1e-6:
                            continue
                        away = -p / d  # direction opposée à l'obstacle
                        weight = (AVOID_DISTANCE - d) / AVOID_DISTANCE
                        weight *= 1.0 / (d + 1e-3)  # plus fort quand proche
                        repulse += away * weight

                # Normaliser et combiner
                if np.linalg.norm(repulse) > 1e-6:
                    repulse = repulse / np.linalg.norm(repulse)

                # Gain répulsif dynamique (plus fort si proche) déjà calculé
                kA = 1.0
                comb = att_dir * kA + repulse * kR

                # Limiter la norme et appliquer
                norm = np.linalg.norm(comb)
                if norm > 1e-6:
                    comb = comb / norm * SPEED
                vx, vy = float(comb[0]), float(comb[1])

                if pts_2d.size > 0 and iteration % 15 == 0:
                    print(f"⚠️  Évitement: min={dist_min:.2f}m | pts={len(pts_2d)} | dens={near_count} | kR={kR:.2f} | th={dyn_thresh:.2f}")

                # Détection de blocage: peu de progrès pendant un certain temps dans zone dense
                now = time.time()
                if last_progress_pos is None:
                    last_progress_pos = np.array(drone_pos[:2])
                    last_progress_check_time = now
                else:
                    if now - last_progress_check_time >= 1.5:
                        moved = np.linalg.norm(np.array(drone_pos[:2]) - last_progress_pos)
                        surrounded = (near_count > 100) or (dist_min < dyn_thresh * 0.6)
                        if moved < 0.25 and surrounded and now > stuck_cooldown_until:
                            # Essayer de prendre de l'altitude si l'ultrason au-dessus est libre
                            up_d = get_ultra_up_distance(client, drone_name, sensor_name="UltraUp")
                            if up_d is not None and up_d > 1.0:
                                try:
                                    new_z = drone_pos[2] - 1.0  # NED: plus négatif = plus haut
                                    new_z = max(new_z, -6.0)    # limite à -6m
                                    print(f"⤴️  Bloqué: montée de dégagement vers z={new_z:.1f}m")
                                    client.moveToZAsync(new_z, max(0.8, SPEED), vehicle_name=drone_name).join()
                                    stuck_cooldown_until = now + 2.0
                                except Exception as e:
                                    print(f"⚠️  Échec montée: {str(e)[:40]}")
                            else:
                                # Pas de place au-dessus: petit pas latéral tangentiel
                                side = np.array([att_dir[1], -att_dir[0]])  # 90° droite
                                if np.linalg.norm(side) > 1e-6:
                                    side = side / np.linalg.norm(side)
                                vx, vy = float(side[0]) * 0.7, float(side[1]) * 0.7
                                stuck_cooldown_until = now + 1.0
                                print("↪️  Pas latéral (climb impossible)")
                        last_progress_pos = np.array(drone_pos[:2])
                        last_progress_check_time = now
                
                # Changer de waypoint
                if waypoint_reached:
                    current_waypoint = (current_waypoint + 1) % len(WAYPOINTS)
                    target = WAYPOINTS[current_waypoint]
                    print(f"✓ Waypoint {current_waypoint} ! Cible: {target}")
                
                # Affichage stats + visualisation LIDAR
                if iteration % 20 == 0:
                    dist_min = np.min(np.linalg.norm(pts_2d, axis=1)) if pts_2d.size > 0 else 0
                    print(f"📍 Pos: ({drone_pos[0]:.1f}, {drone_pos[1]:.1f}) | "
                          f"🎯 Cible: {WAYPOINTS[current_waypoint]} | "
                          f"📡 LIDAR: {len(pts_2d)} points | Min: {dist_min:.2f}m")
                    
                    # Mettre à jour le graphique
                    if time.time() - last_draw_time > 0.1:
                        # Subplot 1: LIDAR
                        if pts_2d.size > 0:
                            scatter1.set_offsets(pts_2d)
                        else:
                            scatter1.set_offsets(np.empty((0, 2)))
                        # Mettre à jour rayon du seuil dynamique
                        circle1.set_radius(dyn_thresh)
                        
                        # Subplot 2: Patrouille
                        scatter2.set_offsets([[drone_pos[0], drone_pos[1]]])
                        target_point.set_offsets([[target[0], target[1]]])
                        
                        fig.canvas.draw_idle()
                        plt.pause(0.01)
                        last_draw_time = time.time()
                
                # Envoyer commande avec throttle (max 1 cmd/100ms)
                current_time = time.time()
                if current_time - last_command_time >= 0.1:
                    client.moveByVelocityAsync(vx, vy, 0, 0.1,
                                              drivetrain=airsim.DrivetrainType.ForwardOnly,
                                              yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                                              vehicle_name=drone_name)
                    last_command_time = current_time
                
                iteration += 1
                time.sleep(0.02)
            
            except KeyboardInterrupt:
                print("\n✓ Arrêt manuel...")
                break
            except Exception as e:
                print(f"⚠️ Erreur boucle: {str(e)[:60]}")
                time.sleep(0.2)
    
    except Exception as e:
        print(f"✗ Erreur fatale: {e}")
    
    finally:
        try:
            print("⏳ Atterrissage...")
            client.hoverAsync(vehicle_name=drone_name).join()
            time.sleep(1)
            client.landAsync(vehicle_name=drone_name).join()
            time.sleep(2)
            client.armDisarm(False, drone_name)
            client.enableApiControl(False, drone_name)
            print("✓ Drone désarmé")
        except:
            pass
        print("✓ Mission terminée")

if __name__ == "__main__":
    main()
