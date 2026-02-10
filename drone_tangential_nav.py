"""
NAVIGATION TANGENTIELLE AVEC VFH-LIKE
======================================
Algorithme: Champ de vecteurs avec sélection d'angle tangentiel
- Analyse polaire du LIDAR (histogramme d'obstacles par secteur angulaire)
- Sélection d'angles libres dans un cône devant le drone
- Navigation tangentielle : toujours garder 6m+ de distance des obstacles
- Pas de recul : contournement proactif permanent

Principe: Le drone "glisse" le long des zones d'obstacles au lieu d'osciller
"""

import json
import time
import numpy as np
import matplotlib.pyplot as plt
import cosysairsim as airsim

# ============ CONFIGURATION ============
SPEED_CRUISE = 1.0          # Vitesse de croisière (fluide et contrôlée)
SPEED_TURNING = 0.7         # Vitesse en virage serré

# Distances de sécurité BEAUCOUP PLUS GRANDES
SAFETY_DISTANCE = 6.0       # Distance minimale absolue des obstacles
DETECTION_RANGE = 15.0      # Portée de détection pour anticipation
TANGENT_MARGIN = 2.0        # Marge supplémentaire en mode tangentiel

# Analyse polaire
SECTORS = 36                # Nombre de secteurs angulaires (10° chacun)
SECTOR_ANGLE = 360.0 / SECTORS

# Altitude
TARGET_ALTITUDE = -3.0
ALTITUDE_MARGIN = 0.5

# LIDAR
MIN_DISTANCE = 0.3
MAX_DISTANCE = 40.0
LIDAR_Z_OFFSET = 0.8

# Patrouille
PATROL_SIZE = 50.0
WAYPOINTS_3D = [
    (PATROL_SIZE/2, PATROL_SIZE/2, -3.0),
    (PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, PATROL_SIZE/2, -3.0)
]

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

# =======================================

def update_settings_json():
    """Configure settings.json avec LIDAR haute densité"""
    settings = {
        "SettingsVersion": 1.2,
        "SimMode": "Multirotor",
        "ViewMode": "SpringArmChase",
        "ClockSpeed": 1.0,
        "Vehicles": {
            "Drone0": {
                "VehicleType": "SimpleFlight",
                "X": 0.0, "Y": 0.0, "Z": 0.0,
                "Sensors": {
                    "Lidar3D": {
                        "SensorType": 6,
                        "Enabled": True,
                        "NumberOfChannels": 16,
                        "VerticalFOVUpper": 25,
                        "VerticalFOVLower": -35,
                        "RotationsPerSecond": 10,
                        "PointsPerSecond": 200000,
                        "X": 0, "Y": 0, "Z": 0.8,
                        "DrawDebugPoints": True
                    }
                }
            }
        }
    }
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    print("✓ Settings.json configuré")

def get_lidar_3d(client, drone_name):
    """Récupère points LIDAR 3D"""
    try:
        lidar_data = client.getLidarData(lidar_name="Lidar3D", vehicle_name=drone_name)
        if len(lidar_data.point_cloud) < 3:
            return np.empty((0, 3))
        
        pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
        dists = np.linalg.norm(pts, axis=1)
        mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
        return pts[mask]
    except:
        return np.empty((0, 3))

class TangentialNavigator:
    """Navigateur tangentiel - glisse le long des obstacles"""
    
    def __init__(self):
        self.last_chosen_angle = None  # Angle choisi précédemment
        self.smoothing_alpha = 0.3     # Lissage des changements d'angle
        
    def analyze_polar_histogram(self, pts_3d_world, drone_pos):
        """
        Crée un histogramme polaire des obstacles (Vue XY)
        Retourne: tableau de densités par secteur angulaire
        """
        if pts_3d_world.size == 0:
            return np.zeros(SECTORS), np.full(SECTORS, DETECTION_RANGE)
        
        obstacles_rel = pts_3d_world - drone_pos
        
        # Distances XY uniquement
        dists_xy = np.sqrt(obstacles_rel[:, 0]**2 + obstacles_rel[:, 1]**2)
        
        # Angles en degrés [0, 360)
        angles = np.degrees(np.arctan2(obstacles_rel[:, 1], obstacles_rel[:, 0])) % 360
        
        # Histogramme: densité d'obstacles par secteur
        sector_density = np.zeros(SECTORS)
        sector_min_dist = np.full(SECTORS, DETECTION_RANGE)
        
        for i in range(SECTORS):
            angle_min = i * SECTOR_ANGLE
            angle_max = (i + 1) * SECTOR_ANGLE
            
            mask = (angles >= angle_min) & (angles < angle_max)
            if np.any(mask):
                # Pondérer par proximité: obstacles proches = danger élevé
                sector_dists = dists_xy[mask]
                weights = 1.0 / (sector_dists + 0.5)  # Plus proche = poids plus élevé
                sector_density[i] = np.sum(weights)
                sector_min_dist[i] = np.min(sector_dists)
        
        return sector_density, sector_min_dist
    
    def find_safe_direction(self, drone_pos, target_pos, sector_density, sector_min_dist):
        """
        Trouve la meilleure direction de navigation:
        1. Privilégier les secteurs vers la cible
        2. Éviter les secteurs denses
        3. Garder distance > SAFETY_DISTANCE
        
        Retourne: angle en degrés [0, 360)
        """
        # Direction vers la cible
        to_target = target_pos - drone_pos
        target_angle = np.degrees(np.arctan2(to_target[1], to_target[0])) % 360
        target_sector = int(target_angle / SECTOR_ANGLE) % SECTORS
        
        # Coût par secteur: combine densité d'obstacles + déviation de la cible
        cost = np.zeros(SECTORS)
        
        for i in range(SECTORS):
            sector_angle = i * SECTOR_ANGLE + SECTOR_ANGLE / 2
            
            # 1. Pénalité pour obstacles proches
            if sector_min_dist[i] < SAFETY_DISTANCE:
                cost[i] += 1000.0  # INTERDIT
            elif sector_min_dist[i] < SAFETY_DISTANCE + TANGENT_MARGIN:
                cost[i] += 100.0 * (1.0 - (sector_min_dist[i] - SAFETY_DISTANCE) / TANGENT_MARGIN)
            
            # 2. Pénalité densité
            cost[i] += sector_density[i] * 10.0
            
            # 3. Pénalité déviation de la cible (circulaire)
            angle_diff = abs((sector_angle - target_angle + 180) % 360 - 180)
            cost[i] += angle_diff / 10.0
        
        # Lisser avec l'angle précédent si disponible
        if self.last_chosen_angle is not None:
            last_sector = int(self.last_chosen_angle / SECTOR_ANGLE) % SECTORS
            for i in range(SECTORS):
                angle_diff_from_last = abs((i - last_sector + SECTORS // 2) % SECTORS - SECTORS // 2)
                cost[i] += angle_diff_from_last * 0.5  # Pénalité changement brutal
        
        # Sélectionner secteur avec coût minimum
        best_sector = np.argmin(cost)
        chosen_angle = best_sector * SECTOR_ANGLE + SECTOR_ANGLE / 2
        
        # Lisser progressivement
        if self.last_chosen_angle is not None:
            # Interpolation circulaire
            angle_diff = (chosen_angle - self.last_chosen_angle + 180) % 360 - 180
            chosen_angle = (self.last_chosen_angle + self.smoothing_alpha * angle_diff) % 360
        
        self.last_chosen_angle = chosen_angle
        
        return chosen_angle, sector_min_dist[best_sector], cost[best_sector]
    
    def compute_velocity(self, drone_pos, target_pos, pts_3d_world):
        """
        Calcule vélocité tangentielle
        Retourne: (velocity, status, min_dist)
        """
        # Distance à la cible
        to_target = target_pos - drone_pos
        dist_to_target = np.linalg.norm(to_target)
        
        if dist_to_target < 0.5:
            return np.zeros(3), "ARRIVED", 0.0, True
        
        # Analyse polaire
        sector_density, sector_min_dist = self.analyze_polar_histogram(pts_3d_world, drone_pos)
        
        # Distance minimale globale
        min_dist = np.min(sector_min_dist)
        
        # Trouver direction sûre
        chosen_angle, closest_in_direction, cost = self.find_safe_direction(
            drone_pos, target_pos, sector_density, sector_min_dist
        )
        
        # Convertir angle en vecteur de direction
        direction = np.array([
            np.cos(np.radians(chosen_angle)),
            np.sin(np.radians(chosen_angle)),
            0.0
        ])
        
        # Vitesse adaptative
        if min_dist < SAFETY_DISTANCE + 1.0:
            speed = SPEED_TURNING
            status = "TANGENT"
        else:
            speed = SPEED_CRUISE
            status = "CRUISE"
        
        velocity = direction * speed
        
        # Correction d'altitude
        alt_error = (TARGET_ALTITUDE - drone_pos[2])
        if abs(alt_error) > ALTITUDE_MARGIN:
            velocity[2] = 0.3 * np.sign(alt_error)
        
        return velocity, status, min_dist, False

def main():
    """Main"""
    update_settings_json()
    
    print("⏳ Connexion AirSim...")
    client = airsim.MultirotorClient()
    client.confirmConnection()
    drone_name = "Drone0"
    
    print("✓ Connexion établie")
    client.enableApiControl(True, drone_name)
    client.armDisarm(True, drone_name)
    
    print("⏳ Décollage...")
    client.takeoffAsync(vehicle_name=drone_name).join()
    time.sleep(2)
    
    # Position initiale
    first_wp = WAYPOINTS_3D[0]
    client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], 
                               SPEED_CRUISE, vehicle_name=drone_name).join()
    print(f"✓ Position initiale: {first_wp}")
    time.sleep(1)
    
    print("\n=== NAVIGATION TANGENTIELLE LANCÉE ===\n")
    
    # Initialisation
    navigator = TangentialNavigator()
    current_waypoint = 0
    iteration = 0
    
    # Logs
    log_records = []
    start_time = time.time()
    
    # Matplotlib
    plt.ion()
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    
    try:
        fig.canvas.manager.window.wm_geometry("+2400+20")
    except:
        try:
            fig.canvas.manager.window.wm_geometry("+2000+20")
        except:
            pass
    
    last_print_time = time.time()
    
    while True:
        iteration += 1
        
        # Position actuelle
        state = client.getMultirotorState(vehicle_name=drone_name)
        drone_pos = np.array([state.kinematics_estimated.position.x_val,
                             state.kinematics_estimated.position.y_val,
                             state.kinematics_estimated.position.z_val])
        
        # LIDAR
        pts_3d_local = get_lidar_3d(client, drone_name)
        
        # Conversion monde
        if pts_3d_local.size > 0:
            orientation = state.kinematics_estimated.orientation
            q = np.array([orientation.w_val, orientation.x_val, 
                         orientation.y_val, orientation.z_val])
            R = np.array([
                [1 - 2*(q[2]**2 + q[3]**2), 2*(q[1]*q[2] - q[0]*q[3]), 2*(q[1]*q[3] + q[0]*q[2])],
                [2*(q[1]*q[2] + q[0]*q[3]), 1 - 2*(q[1]**2 + q[3]**2), 2*(q[2]*q[3] - q[0]*q[1])],
                [2*(q[1]*q[3] - q[0]*q[2]), 2*(q[2]*q[3] + q[0]*q[1]), 1 - 2*(q[1]**2 + q[2]**2)]
            ])
            pts_3d_world = (R @ pts_3d_local.T).T + drone_pos
        else:
            pts_3d_world = np.empty((0, 3))
        
        # Waypoint cible
        target_pos = np.array(WAYPOINTS_3D[current_waypoint])
        
        # Calculer vélocité tangentielle
        velocity, status, min_dist, arrived = navigator.compute_velocity(
            drone_pos, target_pos, pts_3d_world
        )
        
        # Appliquer
        client.moveByVelocityAsync(
            velocity[0], velocity[1], velocity[2],
            duration=0.2,
            vehicle_name=drone_name
        )
        
        # Logs
        log_records.append({
            'time': time.time(),
            'x': drone_pos[0], 'y': drone_pos[1], 'z': drone_pos[2],
            'vx': velocity[0], 'vy': velocity[1], 'vz': velocity[2],
            'min_dist': min_dist,
            'pts_count': len(pts_3d_world),
            'status': status,
            'target_x': target_pos[0], 'target_y': target_pos[1], 'target_z': target_pos[2],
            'dist_to_target': np.linalg.norm(target_pos - drone_pos),
            'waypoint': current_waypoint
        })
        
        # Visualisation
        if iteration % 3 == 0:
            ax.clear()
            ax.set_xlim(-PATROL_SIZE, PATROL_SIZE)
            ax.set_ylim(-PATROL_SIZE, PATROL_SIZE)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
            # Obstacles
            if pts_3d_world.size > 0:
                ax.scatter(pts_3d_world[:, 0], pts_3d_world[:, 1], 
                          c='red', s=1, alpha=0.3, label='Obstacles')
            
            # Drone
            ax.plot(drone_pos[0], drone_pos[1], 'bo', markersize=10, label='Drone')
            
            # Cible
            ax.plot(target_pos[0], target_pos[1], 'g*', markersize=15, label='Target')
            
            # Direction
            if navigator.last_chosen_angle is not None:
                angle_rad = np.radians(navigator.last_chosen_angle)
                ax.arrow(drone_pos[0], drone_pos[1],
                        5 * np.cos(angle_rad), 5 * np.sin(angle_rad),
                        head_width=1, head_length=1, fc='blue', ec='blue', alpha=0.5)
            
            # Zone de sécurité
            circle = plt.Circle((drone_pos[0], drone_pos[1]), SAFETY_DISTANCE, 
                               color='orange', fill=False, linestyle='--', linewidth=2)
            ax.add_patch(circle)
            
            ax.legend(loc='upper right')
            ax.set_title(f"Navigation Tangentielle - {status} - min:{min_dist:.1f}m")
            plt.pause(0.01)
        
        # Console
        if time.time() - last_print_time > 1.0:
            print(f"[{iteration}] {status} | min_dist={min_dist:.2f}m | WP{current_waypoint} dist={np.linalg.norm(target_pos - drone_pos):.1f}m")
            last_print_time = time.time()
        
        # Waypoint atteint
        if arrived:
            print(f"✓ Waypoint {current_waypoint} atteint")
            current_waypoint = (current_waypoint + 1) % len(WAYPOINTS_3D)
            time.sleep(0.5)
        
        time.sleep(0.02)
    
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()
