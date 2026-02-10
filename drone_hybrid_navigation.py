import json
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import cKDTree
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
SPEED = 2.0
YAW_RATE = 30  # deg/s

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

MIN_DISTANCE = 0.3
MAX_DISTANCE = 40.0

# PATROUILLE
PATROL_SIZE = 50.0
WAYPOINTS_3D = [
    (PATROL_SIZE/2, PATROL_SIZE/2, -3.0),
    (PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, PATROL_SIZE/2, -3.0)
]

# CHAMP DE POTENTIEL ADAPTATIF
ATTRACTIVE_GAIN = 2.0  # augmenté pour contrebalancer répulsion
REPULSIVE_GAIN_BASE = 2.0  # réduit pour moins de paralysie
REPULSIVE_RANGE = 5.0
OBSTACLE_THRESHOLD = 3.0
DANGER_ZONE = 2.5
FRONT_CHECK_DIST = 5.0
FRONT_CONE_COS = 0.5  # ~60° cône avant (plus large)

# RRT LOCAL
RRT_ITERATIONS = 300
RRT_STEP_SIZE = 1.5
RRT_GOAL_SAMPLE_RATE = 0.3
# ---------------------------------------- #

def update_settings_json():
    settings = {
        "SettingsVersion": 2.0,
        "SimMode": "Multirotor",
        "Vehicles": {
            "Drone0": {
                "VehicleType": "SimpleFlight",
                "X": 0.0, "Y": 0.0, "Z": 0.0,
                "EnableCollisionPassthrough": False,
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
                        "Pitch": 0,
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
    print("✓ Settings.json configuré avec Lidar3D haute densité")

def get_lidar_3d(client, drone_name):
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

class AdaptivePotentialField:
    """Champ de potentiel adaptatif avec évitement d'obstacles dynamique"""
    
    def __init__(self):
        self.kdtree = None
        self.obstacles = None
        
    def update_obstacles(self, pts_3d_world):
        """Mise à jour du KD-Tree pour recherche rapide de voisins"""
        if pts_3d_world.size > 0:
            self.obstacles = pts_3d_world
            self.kdtree = cKDTree(pts_3d_world)
        else:
            self.obstacles = None
            self.kdtree = None
    
    def compute_velocity(self, current_pos, target_pos):
        """Calcule vitesse optimale avec forces attractive + répulsive"""
        
        # Force attractive vers la cible
        diff = target_pos - current_pos
        dist_to_goal = np.linalg.norm(diff)
        
        if dist_to_goal < 0.1:
            return np.zeros(3), 0.0, np.zeros(3), np.zeros(3)
        
        # Normaliser et scale
        att_force = (diff / dist_to_goal) * ATTRACTIVE_GAIN * min(dist_to_goal, 3.0)
        
        # Force répulsive des obstacles
        rep_force = np.zeros(3)
        min_obstacle_dist = float('inf')
        
        if self.kdtree is not None and len(self.obstacles) > 0:
            # Trouver obstacles proches
            indices = self.kdtree.query_ball_point(current_pos, REPULSIVE_RANGE)
            
            if len(indices) > 0:
                close_obstacles = self.obstacles[indices]
                
                for obs in close_obstacles:
                    vec = current_pos - obs
                    dist = np.linalg.norm(vec)
                    
                    if dist < MIN_DISTANCE:
                        dist = MIN_DISTANCE
                    
                    min_obstacle_dist = min(min_obstacle_dist, dist)
                    
                    # Force répulsive proportionnelle à 1/distance²
                    if dist < REPULSIVE_RANGE:
                        magnitude = REPULSIVE_GAIN_BASE * (1.0/dist - 1.0/REPULSIVE_RANGE) * (1.0/(dist**2))
                        
                        # Amplifier si dans zone de danger
                        if dist < DANGER_ZONE:
                            magnitude *= 2.0  # réduit de 3x à 2x
                        
                        rep_force += (vec / dist) * magnitude
        
        # Combiner forces
        total_force = att_force + rep_force
        
        # Limiter vitesse
        speed = np.linalg.norm(total_force)
        if speed > SPEED:
            total_force = (total_force / speed) * SPEED
        
        return total_force, min_obstacle_dist, att_force, rep_force

class RRTLocal:
    """RRT* local pour planification dans environnement complexe"""
    
    def __init__(self, start, goal, obstacles):
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.obstacles = obstacles
        self.kdtree = cKDTree(obstacles) if len(obstacles) > 0 else None
        self.nodes = [self.start]
        self.parent = {0: None}
        self.cost = {0: 0.0}
        
    def is_collision_free(self, p1, p2):
        """Vérifie si segment p1-p2 est libre d'obstacles"""
        if self.kdtree is None:
            return True
        
        # Échantillonner le segment
        dist = np.linalg.norm(p2 - p1)
        num_checks = int(dist / 0.3) + 1
        
        for i in range(num_checks):
            t = i / max(num_checks - 1, 1)
            point = p1 + t * (p2 - p1)
            
            # Vérifier distance aux obstacles
            d, _ = self.kdtree.query(point)
            if d < DANGER_ZONE:
                return False
        
        return True
    
    def sample(self):
        """Échantillonne un point aléatoire (biaisé vers le goal)"""
        if np.random.random() < RRT_GOAL_SAMPLE_RATE:
            return self.goal.copy()
        
        # Échantillonnage dans sphère autour du goal
        radius = np.linalg.norm(self.goal - self.start) * 1.5
        direction = np.random.randn(3)
        direction = direction / np.linalg.norm(direction)
        distance = np.random.uniform(0, radius)
        return self.start + direction * distance
    
    def nearest(self, point):
        """Trouve le nœud le plus proche"""
        dists = [np.linalg.norm(point - node) for node in self.nodes]
        return int(np.argmin(dists))
    
    def steer(self, from_node, to_point):
        """Étend depuis from_node vers to_point avec step_size max"""
        vec = to_point - self.nodes[from_node]
        dist = np.linalg.norm(vec)
        
        if dist < RRT_STEP_SIZE:
            return to_point
        
        return self.nodes[from_node] + (vec / dist) * RRT_STEP_SIZE
    
    def plan(self):
        """Exécute RRT* pour trouver un chemin"""
        for i in range(RRT_ITERATIONS):
            # Échantillonner
            rand_point = self.sample()
            
            # Nœud le plus proche
            nearest_idx = self.nearest(rand_point)
            
            # Étendre
            new_point = self.steer(nearest_idx, rand_point)
            
            # Vérifier collision
            if not self.is_collision_free(self.nodes[nearest_idx], new_point):
                continue
            
            # Ajouter nouveau nœud
            new_idx = len(self.nodes)
            self.nodes.append(new_point)
            self.parent[new_idx] = nearest_idx
            self.cost[new_idx] = self.cost[nearest_idx] + np.linalg.norm(new_point - self.nodes[nearest_idx])
            
            # Vérifier si goal atteint
            if np.linalg.norm(new_point - self.goal) < 2.0:
                # Reconstruire chemin
                path = []
                current = new_idx
                while current is not None:
                    path.append(self.nodes[current])
                    current = self.parent[current]
                return path[::-1]
        
        return None

def main():
    print("=== PATROUILLE HYBRIDE RRT* + POTENTIEL ===")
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
        time.sleep(1)
        
        first_wp = WAYPOINTS_3D[0]
        client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], SPEED, vehicle_name=drone_name).join()
        print(f"✓ Position initiale atteinte")
        time.sleep(1)
        
        print("=== NAVIGATION LANCÉE ===\n")
        
        current_waypoint = 0
        iteration = 0
        last_replan_time = 0
        use_rrt = False
        rrt_path = []
        rrt_index = 0
        waypoint_rrt_failures = 0  # compteur échecs RRT par waypoint
        last_stuck_check_time = time.time()
        last_stuck_pos = None
        prev_velocity = np.zeros(3)
        
        potential_field = AdaptivePotentialField()
        
        # Historique
        trajectory_history = []
        planned_paths_history = []
        log_records = []  # pour analyse offline
        lidar_points_sample = []  # points LIDAR pour visualisation finale
        
        while True:
            try:
                # Position drone
                drone_state = client.getMultirotorState(vehicle_name=drone_name)
                pos = drone_state.kinematics_estimated.position
                drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
                trajectory_history.append(drone_pos.copy())
                
                # LIDAR
                pts_3d_local = get_lidar_3d(client, drone_name)
                pts_3d_world = pts_3d_local + drone_pos if pts_3d_local.size > 0 else np.empty((0, 3))
                
                # Enregistrer échantillon LIDAR pour affichage final
                if iteration % 50 == 0 and pts_3d_world.size > 0:
                    sample_size = min(len(pts_3d_world), 500)
                    sample_idx = np.random.choice(len(pts_3d_world), sample_size, replace=False)
                    lidar_points_sample.extend(pts_3d_world[sample_idx].tolist())
                
                # Mettre à jour champ de potentiel
                potential_field.update_obstacles(pts_3d_world)
                
                # Cible actuelle
                target_world = np.array(WAYPOINTS_3D[current_waypoint])
                dist_to_waypoint = np.linalg.norm(target_world - drone_pos)
                
                # Vérifier si waypoint atteint
                if dist_to_waypoint < 2.0:
                    current_waypoint = (current_waypoint + 1) % len(WAYPOINTS_3D)
                    print(f"✓ Waypoint {current_waypoint} atteint!")
                    use_rrt = False
                    rrt_path = []
                    waypoint_rrt_failures = 0  # reset compteur
                    continue
                
                # Si waypoint inaccessible (RRT échoue trop souvent), skip
                if waypoint_rrt_failures >= 3:
                    print(f"⚠️ Waypoint {current_waypoint} INACCESSIBLE (obstacle?), passage au suivant")
                    current_waypoint = (current_waypoint + 1) % len(WAYPOINTS_3D)
                    use_rrt = False
                    rrt_path = []
                    waypoint_rrt_failures = 0
                    continue
                    rrt_path = []
                    waypoint_rrt_failures = 0
                    continue
                
                # Décider stratégie: Potentiel vs RRT
                now = time.time()
                velocity, min_obs_dist, att_force, rep_force = potential_field.compute_velocity(drone_pos, target_world)

                # Détection obstacle frontal (cône vers la cible)
                front_min_dist = float('inf')
                if pts_3d_world.size > 0:
                    target_dir = target_world - drone_pos
                    if np.linalg.norm(target_dir) > 1e-3:
                        target_dir = target_dir / np.linalg.norm(target_dir)
                        vecs = pts_3d_world - drone_pos
                        dists = np.linalg.norm(vecs, axis=1)
                        mask = dists < FRONT_CHECK_DIST
                        if np.any(mask):
                            vecs = vecs[mask]
                            dists = dists[mask]
                            dots = np.einsum('ij,j->i', vecs, target_dir) / (dists + 1e-6)
                            front_mask = dots > FRONT_CONE_COS
                            if np.any(front_mask):
                                front_min_dist = float(np.min(dists[front_mask]))

                # Si obstacle juste devant, forcer une manœuvre d'évitement douce
                if front_min_dist < 2.5:
                    # vecteur latéral pour s'écarter
                    if np.linalg.norm(target_world - drone_pos) > 1e-3:
                        tdir = target_world - drone_pos
                        tdir_xy = np.array([tdir[0], tdir[1]])
                        if np.linalg.norm(tdir_xy) > 1e-3:
                            lat = np.array([-tdir_xy[1], tdir_xy[0]])
                            lat = lat / np.linalg.norm(lat)
                            lateral = np.array([lat[0], lat[1], 0.3])  # léger lift
                            velocity = lateral * (SPEED * 0.7)
                    # renforcer la répulsion immédiate
                    if np.linalg.norm(rep_force) > 1e-3:
                        velocity += (rep_force / np.linalg.norm(rep_force)) * (SPEED * 0.5)
                
                # Si obstacles proches ou danger frontal, passer en RRT (RÉACTIF)
                time_since_replan = now - last_replan_time
                should_replan = False
                
                # Déclencheurs RRT:
                if min_obs_dist < 3.0:  # anticipation obstacle proche
                    should_replan = True
                    print(f"⚡ RRT: obstacle proche {min_obs_dist:.2f}m")
                elif front_min_dist < 4.0:  # danger frontal
                    should_replan = True
                    print(f"⚡ RRT: frontal {front_min_dist:.2f}m")
                elif use_rrt and min_obs_dist < 2.0:  # déjà en RRT et toujours critique
                    should_replan = True
                    print(f"⚡ RRT: recalcul critique {min_obs_dist:.2f}m")
                elif not use_rrt and time_since_replan > 3.0 and min_obs_dist < 5.0:  # scan seulement si obstacles détectés
                    should_replan = True
                
                if should_replan and pts_3d_world.size > 250:
                    print(f"🌳 RRT local (obstacles: {len(pts_3d_world)}, min_dist: {min_obs_dist:.2f}m)")
                    rrt = RRTLocal(drone_pos, target_world, pts_3d_world)
                    rrt_path = rrt.plan()
                    
                    if rrt_path:
                        use_rrt = True
                        rrt_index = 0
                        waypoint_rrt_failures = 0  # reset si succès
                        planned_paths_history.append(rrt_path.copy())
                        print(f"   ✓ Chemin RRT: {len(rrt_path)} points")
                    else:
                        use_rrt = False
                        waypoint_rrt_failures += 1  # incrémenter si échec
                        print(f"   ⚠️ RRT échoué ({waypoint_rrt_failures}/3), mode potentiel")
                    
                    last_replan_time = now
                
                # Calcul commande
                if use_rrt and rrt_path:
                    # Suivre chemin RRT
                    if rrt_index < len(rrt_path):
                        rrt_target = rrt_path[rrt_index]
                        diff = rrt_target - drone_pos
                        dist = np.linalg.norm(diff)
                        
                        if dist < 1.0:
                            rrt_index += 1
                        
                        if dist > 0.1:
                            velocity = (diff / dist) * SPEED
                        else:
                            velocity = np.zeros(3)
                    else:
                        use_rrt = False
                        rrt_path = []

                # Log runtime pour analyse
                log_records.append([
                    now,
                    drone_pos[0], drone_pos[1], drone_pos[2],
                    velocity[0], velocity[1], velocity[2],
                    att_force[0], att_force[1], att_force[2],
                    rep_force[0], rep_force[1], rep_force[2],
                    min_obs_dist,
                    front_min_dist if 'front_min_dist' in locals() else float('inf'),
                    len(pts_3d_world),
                    1 if use_rrt else 0
                ])
                
                # Freinage d'urgence si obstacle très proche
                safety_override = False
                if min_obs_dist < 1.5 or front_min_dist < 2.0:
                    safety_override = True
                    # Forcer abandon RRT en urgence pour recalcul immédiat
                    if use_rrt:
                        use_rrt = False
                        rrt_path = []
                        last_replan_time = 0  # forcer recalcul immédiat
                        print("   🚨 Abandon RRT → recalcul urgent")
                    
                    escape_vec = None
                    if np.linalg.norm(rep_force) > 1e-3:
                        escape_vec = rep_force
                    elif np.linalg.norm(att_force) > 1e-3:
                        escape_vec = -att_force  # reculer de la cible pour se dégager
                    else:
                        escape_vec = np.array([1.0, 0.0, 0.5])
                    escape_vec = escape_vec / np.linalg.norm(escape_vec)
                    velocity = escape_vec * (SPEED * 1.0)
                    velocity[2] = min(velocity[2] + 0.4, 0.6)  # montée plus importante
                    prev_velocity = np.zeros(3)
                    print(f"⚠️ URGENCE: min_obs={min_obs_dist:.2f} front={front_min_dist:.2f}")

                # Lissage de vitesse (évite les à-coups)
                smooth_alpha = 0.3  # 0.0 = pas de lissage, 1.0 = 100% ancien
                velocity = smooth_alpha * prev_velocity + (1.0 - smooth_alpha) * velocity
                prev_velocity = velocity.copy()

                # Appliquer vélocité
                if np.linalg.norm(velocity) > 0.1:
                    vx, vy, vz = velocity
                    target_yaw = np.degrees(np.arctan2(vy, vx))
                    
                    client.moveByVelocityAsync(float(vx), float(vy), float(vz), 0.12,
                                              drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                              yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(target_yaw)),
                                              vehicle_name=drone_name)
                
                # Console
                if iteration % 20 == 0:
                    mode = "RRT" if use_rrt else "POT"
                    vel_mag = np.linalg.norm(velocity)
                    att_mag = np.linalg.norm(att_force)
                    rep_mag = np.linalg.norm(rep_force)
                    print(f"📍 [{mode}] Pos: ({drone_pos[0]:.1f}, {drone_pos[1]:.1f}, {drone_pos[2]:.1f}) → "
                          f"Target: ({target_world[0]:.1f}, {target_world[1]:.1f}, {target_world[2]:.1f}) | "
                          f"WP{current_waypoint} Dist: {dist_to_waypoint:.1f}m | "
                          f"MinObs: {min_obs_dist:.2f}m | Pts: {len(pts_3d_world)} | "
                          f"Vel: {vel_mag:.2f} (Att:{att_mag:.2f} Rep:{rep_mag:.2f})")
                
                # Détection de blocage (toutes les 2s)
                if now - last_stuck_check_time > 2.0:
                    if last_stuck_pos is None:
                        last_stuck_pos = drone_pos.copy()
                    else:
                        moved = np.linalg.norm(drone_pos - last_stuck_pos)
                        if moved < 0.4:
                            # Étape 1 : poussée vers la cible si possible
                            did_unstuck = False
                            if np.linalg.norm(att_force) > 1e-3:
                                forced = (att_force / np.linalg.norm(att_force)) * (SPEED * 0.7)
                                vx, vy, vz = forced
                                target_yaw = np.degrees(np.arctan2(vy, vx))
                                client.moveByVelocityAsync(float(vx), float(vy), float(vz), 0.6,
                                                          drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                          yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(target_yaw)),
                                                          vehicle_name=drone_name)
                                did_unstuck = True
                                print("🔄 Déblocage 1: poussée vers la cible (0.6s)")

                            # Étape 2 : si toujours collé, reculer du mur + monter
                            time.sleep(0.1)
                            if moved < 0.4 and not did_unstuck:
                                escape_dir = rep_force if np.linalg.norm(rep_force) > 1e-3 else np.random.randn(3)
                                escape_dir = escape_dir / np.linalg.norm(escape_dir)
                                escape = escape_dir * (SPEED * 0.8)
                                escape[2] = min(escape[2] + 0.6, 0.5)  # un peu vers le haut
                                vx, vy, vz = escape
                                target_yaw = np.degrees(np.arctan2(vy, vx))
                                client.moveByVelocityAsync(float(vx), float(vy), float(vz), 0.8,
                                                          drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                          yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(target_yaw)),
                                                          vehicle_name=drone_name)
                                print("🧱 Déblocage 2: recul + montée (0.8s)")

                            # Étape 3 : petite rotation + avance lente
                            time.sleep(0.1)
                            turn_angle = np.random.uniform(-90, 90)
                            client.rotateByYawRateAsync(turn_angle, 0.6, vehicle_name=drone_name)
                            forward = (att_force / np.linalg.norm(att_force)) * (SPEED * 0.4) if np.linalg.norm(att_force) > 1e-3 else np.array([0.5, 0, 0])
                            client.moveByVelocityAsync(float(forward[0]), float(forward[1]), float(forward[2]), 0.6,
                                                      drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                      yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(turn_angle)),
                                                      vehicle_name=drone_name)
                            print("↪️ Déblocage 3: rotation + avance lente")

                            use_rrt = False  # suspendre RRT le temps de se dégager
                            last_replan_time = now
                            prev_velocity = np.zeros(3)  # reset lissage

                        last_stuck_pos = drone_pos.copy()
                    last_stuck_check_time = now

                iteration += 1
                time.sleep(0.05)
            
            except KeyboardInterrupt:
                print("\n✓ Arrêt...")
                break
            except Exception as e:
                print(f"⚠️ Erreur: {str(e)[:70]}")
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
        except:
            pass
        
        # AFFICHAGE FINAL
        print("\n" + "="*60)
        print("GÉNÉRATION DE L'AFFICHAGE FINAL...")
        print("="*60)
        
        if len(trajectory_history) > 0:
            trajectory_array = np.array(trajectory_history)

            # Sauvegarde des logs pour analyse
            if len(log_records) > 0:
                log_path = f"nav_log_{int(time.time())}.csv"
                header = "time,x,y,z,vx,vy,vz,att_x,att_y,att_z,rep_x,rep_y,rep_z,min_obs,front_min,pts_count,is_rrt"
                np.savetxt(log_path, np.array(log_records), delimiter=",", header=header, comments="")
                print(f"   • Log enregistré: {log_path} ({len(log_records)} lignes)")
            
            plt.ioff()
            fig = plt.figure(figsize=(16, 8))
            
            # Vue 3D
            ax1 = fig.add_subplot(121, projection='3d')
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title('Trajectoire Hybride RRT* + Potentiel')
            
            # Points LIDAR (obstacles détectés)
            if len(lidar_points_sample) > 0:
                lidar_array = np.array(lidar_points_sample)
                ax1.scatter(lidar_array[:, 0], lidar_array[:, 1], lidar_array[:, 2],
                           c='gray', s=0.5, alpha=0.2, label=f'Obstacles LIDAR ({len(lidar_array)} pts)')
            
            wp_x = [w[0] for w in WAYPOINTS_3D]
            wp_y = [w[1] for w in WAYPOINTS_3D]
            wp_z = [w[2] for w in WAYPOINTS_3D]
            ax1.scatter(wp_x, wp_y, wp_z, c='blue', s=150, marker='s', label='Waypoints', edgecolors='black')
            
            ax1.plot(trajectory_array[:, 0], trajectory_array[:, 1], trajectory_array[:, 2], 
                    'r-', linewidth=2, alpha=0.8, label='Trajectoire réelle')
            
            for i, path in enumerate(planned_paths_history):
                px = [p[0] for p in path]
                py = [p[1] for p in path]
                pz = [p[2] for p in path]
                label = 'Chemins RRT*' if i == 0 else None
                ax1.plot(px, py, pz, 'g-', linewidth=1, alpha=0.4, label=label)
            
            ax1.scatter([trajectory_array[0, 0]], [trajectory_array[0, 1]], [trajectory_array[0, 2]], 
                       c='lime', s=200, marker='o', edgecolors='black', label='Départ')
            ax1.scatter([trajectory_array[-1, 0]], [trajectory_array[-1, 1]], [trajectory_array[-1, 2]], 
                       c='red', s=200, marker='X', edgecolors='black', label='Arrivée')
            
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Vue 2D
            ax2 = fig.add_subplot(122)
            ax2.set_aspect('equal')
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title('Vue XY')
            ax2.grid(True, alpha=0.3)
            
            ax2.scatter(wp_x, wp_y, c='blue', s=150, marker='s', label='Waypoints', edgecolors='black')
            
            points = trajectory_array[:, :2].reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            from matplotlib.collections import LineCollection
            lc = LineCollection(segments, cmap='plasma', linewidth=2)
            lc.set_array(np.linspace(0, 1, len(segments)))
            ax2.add_collection(lc)
            
            for path in planned_paths_history:
                px = [p[0] for p in path]
                py = [p[1] for p in path]
                ax2.plot(px, py, 'g-', linewidth=1, alpha=0.3)
            
            ax2.scatter([trajectory_array[0, 0]], [trajectory_array[0, 1]], 
                       c='lime', s=200, marker='o', edgecolors='black', label='Départ')
            ax2.scatter([trajectory_array[-1, 0]], [trajectory_array[-1, 1]], 
                       c='red', s=200, marker='X', edgecolors='black', label='Arrivée')
            
            ax2.legend()
            plt.colorbar(lc, ax=ax2, label='Temps')
            
            plt.tight_layout()
            
            total_distance = np.sum(np.linalg.norm(np.diff(trajectory_array, axis=0), axis=1))
            duration = len(trajectory_history) * 0.05
            
            print(f"\n📊 STATISTIQUES:")
            print(f"   • Distance: {total_distance:.1f} m")
            print(f"   • Durée: {duration:.1f} s")
            print(f"   • Vitesse moy: {total_distance/duration:.2f} m/s")
            print(f"   • Planifications RRT: {len(planned_paths_history)}")
            
            plt.show()
        
        print("✓ Mission terminée")

if __name__ == "__main__":
    main()
