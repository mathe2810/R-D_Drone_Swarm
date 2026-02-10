import json
import time
import numpy as np
import matplotlib.pyplot as plt
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
DRONE_COUNT = 1
TARGET_ALTITUDE = -10.0  # hauteur de vol
SPEED = 3.0
ALT_SPEED = 1.5  # vitesse verticale

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

LIDAR_RADIUS = 5.0
LIDAR_POINTS = 360
LIDAR_ROT_PER_SEC = 5

MIN_DISTANCE = 0.2
MAX_DISTANCE = 50.0
OBSTACLE_THRESHOLD = 1.5  # distance minimale avant esquive

# PATROUILLE AUTONOME
PATROL_SIZE = 50.0  # taille du carré de patrouille (en mètres)
CURRENT_WAYPOINT = 0
WAYPOINTS = [
    (PATROL_SIZE/2, PATROL_SIZE/2),
    (PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, PATROL_SIZE/2)
]
WAYPOINT_TOLERANCE = 1.0  # distance pour considérer un waypoint atteint
# ---------------------------------------- #

def update_settings_json(settings_path):
    settings = {
        "SettingsVersion": 2.0,
        "SimMode": "Multirotor",
        "Vehicles": {}
    }
    settings["Vehicles"]["Drone0"] = {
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
                "X": 0, "Y": 0, "Z": -0.5,
                "Pitch": -10,
                "Roll": 0,
                "Yaw": 0,
                "DrawDebugPoints": True
            }
        }
    }
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"settings.json mis à jour avec {DRONE_COUNT} drone à {settings_path}")

def get_lidar_points(client, drone_name):
    lidar_data = client.getLidarData(vehicle_name=drone_name)
    if len(lidar_data.point_cloud) < 3:
        return np.empty((0,2))
    pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
    dists = np.linalg.norm(pts[:, :2], axis=1)
    mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
    pts_filtered = pts[mask]
    return pts_filtered[:, :2]

def check_obstacle_and_avoid(pts_2d, current_heading):
    """
    Détecte les obstacles et retourne un vecteur d'esquive si nécessaire.
    Retourne (has_obstacle, avoid_vx, avoid_vy)
    """
    if pts_2d.size == 0:
        return False, 0, 0
    
    distances = np.linalg.norm(pts_2d, axis=1)
    min_dist = np.min(distances)
    
    if min_dist < OBSTACLE_THRESHOLD:
        # Trouver la direction de l'obstacle le plus proche
        min_idx = np.argmin(distances)
        obstacle_dir = pts_2d[min_idx]
        
        # Direction d'esquive : perpendiculaire à l'obstacle
        # Rotation de 90 degrés pour esquiver
        avoid_dir = np.array([-obstacle_dir[1], obstacle_dir[0]])
        avoid_dir = avoid_dir / (np.linalg.norm(avoid_dir) + 1e-6)
        
        avoid_vx = avoid_dir[0] * SPEED
        avoid_vy = avoid_dir[1] * SPEED
        
        return True, avoid_vx, avoid_vy
    
    return False, 0, 0

def get_velocity_to_waypoint(drone_pos, target_pos):
    """
    Calcule la vélocité pour atteindre le waypoint cible.
    """
    diff = np.array(target_pos) - np.array(drone_pos[:2])
    distance = np.linalg.norm(diff)
    
    if distance < WAYPOINT_TOLERANCE:
        return 0, 0, True  # waypoint atteint
    
    direction = diff / distance
    vx = direction[0] * SPEED
    vy = direction[1] * SPEED
    
    return vx, vy, False

def main():
    global CURRENT_WAYPOINT
    
    print("=== PATROUILLE AUTONOME AVEC LIDAR - ESQUIVE D'OBSTACLES ===")
    update_settings_json(SETTINGS_PATH)
    input("Lance AirSim puis appuie sur entrée...")

    client = airsim.MultirotorClient()
    client.confirmConnection()
    drone_name = "Drone0"
    client.enableApiControl(True, drone_name)
    client.armDisarm(True, drone_name)
    client.takeoffAsync(vehicle_name=drone_name).join()
    client.moveToZAsync(TARGET_ALTITUDE, SPEED, vehicle_name=drone_name).join()

    # --- RADAR ---
    plt.ion()
    fig, ax = plt.subplots(subplot_kw={'projection':'polar'})
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_rlim(0, LIDAR_RADIUS)

    try:
        iteration = 0
        while True:
            # Récupérer la position et les données LIDAR
            drone_state = client.getMultirotorState(vehicle_name=drone_name)
            drone_pos = [drone_state.kinematics_estimated.position.x_val,
                        drone_state.kinematics_estimated.position.y_val,
                        drone_state.kinematics_estimated.position.z_val]
            
            pts_2d = get_lidar_points(client, drone_name)
            
            # Calculer la vélocité vers le waypoint actuel
            target = WAYPOINTS[CURRENT_WAYPOINT]
            vx, vy, waypoint_reached = get_velocity_to_waypoint(drone_pos, target)
            
            # Vérifier les obstacles et esquiver si nécessaire
            has_obstacle, avoid_vx, avoid_vy = check_obstacle_and_avoid(pts_2d, 0)
            
            if has_obstacle:
                # Priorité à l'esquive, mais garder une composante vers le waypoint
                vx = avoid_vx * 0.7 + vx * 0.3
                vy = avoid_vy * 0.7 + vy * 0.3
                print(f"⚠️  ESQUIVE ! Obstacle détecté")
            
            # Changer de waypoint si atteint
            if waypoint_reached:
                CURRENT_WAYPOINT = (CURRENT_WAYPOINT + 1) % len(WAYPOINTS)
                target = WAYPOINTS[CURRENT_WAYPOINT]
                print(f"✓ Waypoint atteint ! Passage au point {CURRENT_WAYPOINT}: {target}")
            
            # Affichage des données LIDAR
            iteration += 1
            if iteration % 5 == 0:  # Affichage tous les 5 cycles
                ax.clear()
                ax.set_theta_zero_location('N')
                ax.set_theta_direction(-1)
                ax.set_rlim(0, LIDAR_RADIUS)
                ax.plot([0,0], [0,LIDAR_RADIUS], 'b', lw=2)
                
                if pts_2d.size > 0:
                    angles = np.arctan2(pts_2d[:,1], pts_2d[:,0])
                    distances = np.linalg.norm(pts_2d, axis=1)
                    ax.scatter(angles, distances, c='r', s=5)
                    dist_min = np.min(distances)
                    print(f"Position: ({drone_pos[0]:.1f}, {drone_pos[1]:.1f}), "
                          f"Cible: {WAYPOINTS[CURRENT_WAYPOINT]}, "
                          f"Points LIDAR: {len(pts_2d)}, Distance min: {dist_min:.2f}m")
                
                plt.pause(0.05)
            
            # Envoyer la commande de mouvement
            client.moveByVelocityAsync(vx, vy, 0, 0.1,
                                      drivetrain=airsim.DrivetrainType.ForwardOnly,
                                      yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                                      vehicle_name=drone_name)
            
            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nArrêt de la patrouille...")

    client.hoverAsync(vehicle_name=drone_name).join()
    client.landAsync(vehicle_name=drone_name).join()
    client.armDisarm(False, drone_name)
    client.enableApiControl(False, drone_name)
    print("Mission autonome terminée")

if __name__ == "__main__":
    main()
