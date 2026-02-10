import json
import time
import numpy as np
import threading
from queue import Queue
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
TARGET_ALTITUDE = -1.0
SPEED = 2.0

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
# ---------------------------------------- #

class DroneController:
    def __init__(self):
        self.client = None
        self.drone_name = "Drone0"
        self.current_waypoint = 0
        self.drone_pos = [0, 0, TARGET_ALTITUDE]
        self.lidar_data = np.empty((0, 2))
        self.running = True
        self.lidar_queue = Queue(maxsize=1)
        self.state_queue = Queue(maxsize=1)
        self.last_lidar_time = 0
        self.last_state_time = 0
        
    def update_settings_json(self):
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
                            "X": 0, "Y": 0, "Z": -0.5,
                            "Pitch": -10,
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

    def connect(self):
        try:
            self.client = airsim.MultirotorClient()
            self.client.confirmConnection()
            self.client.enableApiControl(True, self.drone_name)
            self.client.armDisarm(True, self.drone_name)
            print("✓ Drone connecté")
            return True
        except Exception as e:
            print(f"✗ Erreur connexion: {e}")
            return False

    def get_lidar_points(self):
        try:
            current_time = time.time()
            # Limiter à 1 appel LIDAR par 100ms pour éviter les débordements
            if current_time - self.last_lidar_time < 0.1:
                return None
            
            self.last_lidar_time = current_time
            lidar_data = self.client.getLidarData(vehicle_name=self.drone_name)
            if len(lidar_data.point_cloud) < 3:
                return np.empty((0, 2))
            pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
            dists = np.linalg.norm(pts[:, :2], axis=1)
            mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
            # Copier les données pour éviter les erreurs de buffer
            result = np.array(pts[mask, :2], copy=True)
            return result
        except Exception as e:
            return None

    def get_drone_state(self):
        try:
            current_time = time.time()
            # Limiter à 1 appel état par 50ms
            if current_time - self.last_state_time < 0.05:
                return None
                
            self.last_state_time = current_time
            state = self.client.getMultirotorState(vehicle_name=self.drone_name)
            pos = state.kinematics_estimated.position
            return [pos.x_val, pos.y_val, pos.z_val]
        except Exception as e:
            return None

    def lidar_thread(self):
        """Thread pour mettre à jour les données LIDAR sans bloquer"""
        while self.running:
            try:
                data = self.get_lidar_points()
                if data is not None:
                    try:
                        self.lidar_queue.put_nowait(data)
                    except:
                        pass
            except Exception as e:
                pass
            time.sleep(0.05)

    def state_thread(self):
        """Thread pour mettre à jour la position sans bloquer"""
        while self.running:
            try:
                pos = self.get_drone_state()
                if pos is not None:
                    try:
                        self.state_queue.put_nowait(pos)
                    except:
                        pass
            except Exception as e:
                pass
            time.sleep(0.05)

    def check_obstacle_and_avoid(self):
        if self.lidar_data.size == 0:
            return False, 0, 0
        
        distances = np.linalg.norm(self.lidar_data, axis=1)
        min_dist = np.min(distances)
        
        if min_dist < OBSTACLE_THRESHOLD:
            min_idx = np.argmin(distances)
            obstacle_dir = self.lidar_data[min_idx]
            
            # Esquive perpendiculaire
            avoid_dir = np.array([-obstacle_dir[1], obstacle_dir[0]])
            norm = np.linalg.norm(avoid_dir)
            if norm > 1e-6:
                avoid_dir = avoid_dir / norm
            
            return True, avoid_dir[0] * SPEED, avoid_dir[1] * SPEED
        
        return False, 0, 0

    def get_velocity_to_waypoint(self):
        target = WAYPOINTS[self.current_waypoint]
        diff = np.array(target) - np.array(self.drone_pos[:2])
        distance = np.linalg.norm(diff)
        
        if distance < WAYPOINT_TOLERANCE:
            return 0, 0, True
        
        if distance > 1e-6:
            direction = diff / distance
            return direction[0] * SPEED, direction[1] * SPEED, False
        
        return 0, 0, False

    def run(self):
        self.update_settings_json()
        input("Lance AirSim puis appuie sur Entrée...")
        
        if not self.connect():
            return

        print("⏳ Décollage...")
        try:
            self.client.takeoffAsync(vehicle_name=self.drone_name).join()
            print("✓ Drone en l'air")
            time.sleep(2)
            
            self.client.moveToZAsync(TARGET_ALTITUDE, SPEED, vehicle_name=self.drone_name).join()
            print(f"✓ Altitude atteinte: {TARGET_ALTITUDE}m")
            time.sleep(2)
        except Exception as e:
            print(f"✗ Erreur décollage: {e}")
            return

        # Lancer les threads
        t_lidar = threading.Thread(target=self.lidar_thread, daemon=True)
        t_state = threading.Thread(target=self.state_thread, daemon=True)
        t_lidar.start()
        t_state.start()
        
        time.sleep(1)  # Laisser les threads démarrer

        print("=== PATROUILLE AUTONOME LANCÉE ===")
        iteration = 0
        command_count = 0

        try:
            while self.running:
                # Récupérer les données des queues (non-bloquant)
                try:
                    self.lidar_data = self.lidar_queue.get_nowait()
                except:
                    pass
                
                try:
                    self.drone_pos = self.state_queue.get_nowait()
                except:
                    pass
                
                # Calculer la vélocité
                vx, vy, waypoint_reached = self.get_velocity_to_waypoint()
                has_obstacle, avoid_vx, avoid_vy = self.check_obstacle_and_avoid()
                
                if has_obstacle:
                    vx = avoid_vx * 0.6 + vx * 0.4
                    vy = avoid_vy * 0.6 + vy * 0.4
                    if iteration % 15 == 0:
                        dist_min = np.min(np.linalg.norm(self.lidar_data, axis=1)) if self.lidar_data.size > 0 else 0
                        print(f"⚠️  ESQUIVE ! Distance min: {dist_min:.2f}m")
                
                if waypoint_reached:
                    self.current_waypoint = (self.current_waypoint + 1) % len(WAYPOINTS)
                    target = WAYPOINTS[self.current_waypoint]
                    print(f"✓ Waypoint {self.current_waypoint} atteint! Cible: {target}")
                
                # Affichage statistiques
                if iteration % 30 == 0:
                    dist_min = np.min(np.linalg.norm(self.lidar_data, axis=1)) if self.lidar_data.size > 0 else 0
                    print(f"📍 Pos: ({self.drone_pos[0]:.1f}, {self.drone_pos[1]:.1f}) | "
                          f"🎯 Cible: {WAYPOINTS[self.current_waypoint]} | "
                          f"📡 Points: {len(self.lidar_data)} | Min: {dist_min:.2f}m")
                
                # Envoyer commande (espacées de 100ms)
                if command_count % 5 == 0:
                    try:
                        self.client.moveByVelocityAsync(vx, vy, 0, 0.1,
                                                       drivetrain=airsim.DrivetrainType.ForwardOnly,
                                                       yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                                                       vehicle_name=self.drone_name)
                    except Exception as e:
                        print(f"  [Command Error] {str(e)[:50]}")
                
                iteration += 1
                command_count += 1
                time.sleep(0.02)  # Boucle à 50Hz max

        except KeyboardInterrupt:
            print("\n✓ Arrêt...")
        finally:
            self.running = False
            time.sleep(0.5)
            
            try:
                print("⏳ Atterrissage...")
                self.client.hoverAsync(vehicle_name=self.drone_name).join()
                time.sleep(1)
                self.client.landAsync(vehicle_name=self.drone_name).join()
                time.sleep(2)
                self.client.armDisarm(False, self.drone_name)
                self.client.enableApiControl(False, self.drone_name)
            except Exception as e:
                print(f"✗ Erreur arrêt: {e}")
            
            print("✓ Mission terminée")

if __name__ == "__main__":
    controller = DroneController()
    controller.run()
