import json
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import heapq
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
SPEED = 2.5

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

MIN_DISTANCE = 0.2
MAX_DISTANCE = 50.0

# PATROUILLE AUTONOME
PATROL_SIZE = 50.0
WAYPOINTS_3D = [
    (PATROL_SIZE/2, PATROL_SIZE/2, -3.0),
    (PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, -PATROL_SIZE/2, -3.0),
    (-PATROL_SIZE/2, PATROL_SIZE/2, -3.0)
]

# RRT* + A* HYBRID
VOXEL_SIZE = 0.6
WORLD_SIZE = PATROL_SIZE * 2 + 30
GRID_SIZE = int(WORLD_SIZE / VOXEL_SIZE)
WORLD_OFFSET = WORLD_SIZE / 2
Z_LAYERS = 18
Z_MIN = -12.0
Z_MAX = -1.0
OBSTACLE_INFLATION = 0.8

# Déblocage
STUCK_THRESHOLD = 0.3  # distance min pour considérer bloqué
STUCK_TIME = 2.0  # secondes avant déblocage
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
                    "Lidar3D": {
                        "SensorType": 6,
                        "Enabled": True,
                        "NumberOfChannels": 16,
                        "VerticalFOVUpper": 20,
                        "VerticalFOVLower": -30,
                        "RotationsPerSecond": 5,
                        "PointsPerSecond": 150000,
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
    print("✓ Settings.json configuré avec Lidar3D complet")

def get_lidar_3d(client, drone_name):
    try:
        lidar_data = client.getLidarData(lidar_name="Lidar3D", vehicle_name=drone_name)
        if len(lidar_data.point_cloud) < 3:
            return np.empty((0, 3))
        pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
        # Filtrer distance
        dists = np.linalg.norm(pts, axis=1)
        mask = (dists >= MIN_DISTANCE) & (dists <= MAX_DISTANCE)
        return pts[mask]
    except:
        return np.empty((0, 3))

def world_to_voxel(x, y, z):
    vx = int((x + WORLD_OFFSET) / VOXEL_SIZE)
    vy = int((y + WORLD_OFFSET) / VOXEL_SIZE)
    vz = int((z - Z_MIN) / ((Z_MAX - Z_MIN) / Z_LAYERS))
    return vx, vy, vz

def voxel_to_world(vx, vy, vz):
    x = vx * VOXEL_SIZE - WORLD_OFFSET
    y = vy * VOXEL_SIZE - WORLD_OFFSET
    z = Z_MIN + vz * (Z_MAX - Z_MIN) / Z_LAYERS
    return x, y, z

def build_voxel_grid(pts_3d_world):
    """Construit une grille 3D voxelisée depuis le nuage de points"""
    grid = np.zeros((GRID_SIZE, GRID_SIZE, Z_LAYERS), dtype=np.uint8)
    
    if pts_3d_world.size == 0:
        return grid
    
    # Marquer voxels occupés
    for pt in pts_3d_world:
        vx, vy, vz = world_to_voxel(pt[0], pt[1], pt[2])
        if 0 <= vx < GRID_SIZE and 0 <= vy < GRID_SIZE and 0 <= vz < Z_LAYERS:
            grid[vx, vy, vz] = 1
    
    # Inflation 3D
    inflate = int(OBSTACLE_INFLATION / VOXEL_SIZE)
    inflated = np.copy(grid)
    occupied = np.argwhere(grid == 1)
    
    for ox, oy, oz in occupied:
        for dx in range(-inflate, inflate + 1):
            for dy in range(-inflate, inflate + 1):
                for dz in range(-inflate, inflate + 1):
                    if dx*dx + dy*dy + dz*dz <= inflate*inflate:
                        nx, ny, nz = ox + dx, oy + dy, oz + dz
                        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and 0 <= nz < Z_LAYERS:
                            inflated[nx, ny, nz] = 1
    
    return inflated

def astar_3d(grid, start, goal):
    """A* 3D optimisé avec heuristique améliorée"""
    sx, sy, sz = start
    gx, gy, gz = goal
    
    if not (0 <= sx < GRID_SIZE and 0 <= sy < GRID_SIZE and 0 <= sz < Z_LAYERS):
        return None
    if not (0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE and 0 <= gz < Z_LAYERS):
        return None
    if grid[sx, sy, sz] == 1 or grid[gx, gy, gz] == 1:
        return None
    
    def heuristic(a, b):
        # Heuristique Euclidienne avec bonus pour maintenir altitude
        dx, dy, dz = abs(a[0]-b[0]), abs(a[1]-b[1]), abs(a[2]-b[2])
        return np.sqrt(dx*dx + dy*dy + dz*dz * 0.5)  # Réduire poids vertical
    
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    # Directions prioritaires : horizontal d'abord
    directions_horizontal = [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)
    ]
    directions_vertical = [
        (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
        (1, 0, -1), (-1, 0, -1), (0, 1, -1), (0, -1, -1),
        (0, 0, 1), (0, 0, -1)
    ]
    directions = directions_horizontal + directions_vertical
    
    iterations = 0
    max_iterations = 30000
    
    while open_set and iterations < max_iterations:
        iterations += 1
        current = heapq.heappop(open_set)[1]
        
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        for dx, dy, dz in directions:
            neighbor = (current[0] + dx, current[1] + dy, current[2] + dz)
            nx, ny, nz = neighbor
            
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and 0 <= nz < Z_LAYERS):
                continue
            if grid[nx, ny, nz] == 1:
                continue
            
            # Coût adaptatif
            move_cost = np.sqrt(dx*dx + dy*dy + dz*dz)
            if dz != 0:
                move_cost *= 2.0  # Pénalité forte pour changement altitude
            
            tentative_g = g_score[current] + move_cost
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    
    return None

def smooth_path_3d(path, grid):
    """Lisse le chemin 3D"""
    if not path or len(path) < 3:
        return path
    
    smoothed = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if line_of_sight_3d(smoothed[-1], path[j], grid):
                smoothed.append(path[j])
                i = j
                break
            j -= 1
        else:
            i += 1
            if i < len(path):
                smoothed.append(path[i])
    
    return smoothed

def line_of_sight_3d(p1, p2, grid):
    """Vérifie ligne de vue 3D entre deux voxels"""
    x0, y0, z0 = p1
    x1, y1, z1 = p2
    
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    dz = abs(z1 - z0)
    
    xs = 1 if x1 > x0 else -1
    ys = 1 if y1 > y0 else -1
    zs = 1 if z1 > z0 else -1
    
    # Bresenham 3D
    if dx >= dy and dx >= dz:
        p1, p2 = dy - dx, dz - dx
        while x0 != x1:
            if not (0 <= x0 < GRID_SIZE and 0 <= y0 < GRID_SIZE and 0 <= z0 < Z_LAYERS):
                return False
            if grid[x0, y0, z0] == 1:
                return False
            if p1 >= 0:
                y0 += ys
                p1 -= dx
            if p2 >= 0:
                z0 += zs
                p2 -= dx
            p1 += dy
            p2 += dz
            x0 += xs
    elif dy >= dx and dy >= dz:
        p1, p2 = dx - dy, dz - dy
        while y0 != y1:
            if not (0 <= x0 < GRID_SIZE and 0 <= y0 < GRID_SIZE and 0 <= z0 < Z_LAYERS):
                return False
            if grid[x0, y0, z0] == 1:
                return False
            if p1 >= 0:
                x0 += xs
                p1 -= dy
            if p2 >= 0:
                z0 += zs
                p2 -= dy
            p1 += dx
            p2 += dz
            y0 += ys
    else:
        p1, p2 = dy - dz, dx - dz
        while z0 != z1:
            if not (0 <= x0 < GRID_SIZE and 0 <= y0 < GRID_SIZE and 0 <= z0 < Z_LAYERS):
                return False
            if grid[x0, y0, z0] == 1:
                return False
            if p1 >= 0:
                y0 += ys
                p1 -= dz
            if p2 >= 0:
                x0 += xs
                p2 -= dz
            p1 += dy
            p2 += dx
            z0 += zs
    
    return True

def main():
    print("=== PATROUILLE A* 3D AUTONOME ===")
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
        
        # Départ vers premier waypoint
        first_wp = WAYPOINTS_3D[0]
        client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], SPEED, vehicle_name=drone_name).join()
        print(f"✓ Position initiale atteinte")
        time.sleep(1)
        
        print("=== PATROUILLE 3D LANCÉE ===\n")
        
        current_waypoint = 0
        current_path = []
        path_index = 0
        iteration = 0
        last_replan_time = 0
        
        # Historique pour affichage final
        trajectory_history = []
        planned_paths_history = []
        
        # Position initiale
        drone_state = client.getMultirotorState(vehicle_name=drone_name)
        pos = drone_state.kinematics_estimated.position
        drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
        
        # Déblocage
        last_position_check = drone_pos.copy()
        last_movement_time = time.time()
        stuck_count = 0
        
        while True:
            try:
                # État drone
                drone_state = client.getMultirotorState(vehicle_name=drone_name)
                pos = drone_state.kinematics_estimated.position
                drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
                
                # Enregistrer trajectoire
                trajectory_history.append(drone_pos.copy())
                
                # LIDAR 3D (en coordonnées monde)
                pts_3d_local = get_lidar_3d(client, drone_name)
                pts_3d_world = pts_3d_local + drone_pos if pts_3d_local.size > 0 else np.empty((0, 3))
                
                # Replanifier
                now = time.time()
                if not current_path or now - last_replan_time > 1.5:
                    print("🗺️  Replanification...")
                    
                    # Construire voxel grid
                    grid = build_voxel_grid(pts_3d_world)
                    
                    # Position et cible en voxels
                    start_voxel = world_to_voxel(drone_pos[0], drone_pos[1], drone_pos[2])
                    target_world = WAYPOINTS_3D[current_waypoint]
                    goal_voxel = world_to_voxel(target_world[0], target_world[1], target_world[2])
                    
                    # A* 3D
                    path_voxel = astar_3d(grid, start_voxel, goal_voxel)
                    
                    if path_voxel:
                        path_voxel = smooth_path_3d(path_voxel, grid)
                        current_path = [voxel_to_world(v[0], v[1], v[2]) for v in path_voxel]
                        path_index = 0
                        last_replan_time = now
                        print(f"✓ Chemin 3D trouvé: {len(current_path)} points")
                        
                        # Enregistrer le chemin planifié
                        planned_paths_history.append(current_path.copy())
                    else:
                        print("⚠️ Aucun chemin trouvé!")
                        current_path = []
                
                # Suivre le chemin 3D
                if current_path and path_index < len(current_path):
                    target_pt = current_path[path_index]
                    diff = np.array(target_pt) - drone_pos
                    dist = np.linalg.norm(diff)
                    
                    if dist < 1.5:
                        path_index += 1
                        if path_index >= len(current_path):
                            current_waypoint = (current_waypoint + 1) % len(WAYPOINTS_3D)
                            print(f"✓ Waypoint {current_waypoint} atteint!")
                            current_path = []
                    else:
                        direction = diff / (dist + 1e-6)
                        vx, vy, vz = direction * SPEED
                        
                        # Calculer yaw pour orienter drone vers la cible
                        target_yaw = np.degrees(np.arctan2(vy, vx))
                        
                        # Détection de blocage
                        moved = np.linalg.norm(drone_pos - last_position_check)
                        if time.time() - last_movement_time > STUCK_TIME:
                            if moved < STUCK_THRESHOLD:
                                stuck_count += 1
                                print(f"⚠️ BLOQUÉ ! Tentative {stuck_count}")
                                
                                if stuck_count == 1:
                                    # Montée de dégagement
                                    print("   → Montée de 2m")
                                    new_z = drone_pos[2] - 2.0
                                    new_z = max(new_z, Z_MIN)
                                    client.moveToZAsync(new_z, SPEED, vehicle_name=drone_name).join()
                                    time.sleep(0.5)
                                elif stuck_count == 2:
                                    # Force avancement
                                    print("   → Force avancement")
                                    client.moveByVelocityAsync(vx * 1.5, vy * 1.5, -0.5, 1.0,
                                                              drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                              yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=target_yaw),
                                                              vehicle_name=drone_name).join()
                                    time.sleep(1.0)
                                else:
                                    # Rotation + recul
                                    print("   → Rotation + recul")
                                    client.moveByVelocityAsync(-vx, -vy, -1.0, 1.0,
                                                              drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                              yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=target_yaw + 90),
                                                              vehicle_name=drone_name).join()
                                    time.sleep(1.0)
                                    stuck_count = 0
                                
                                current_path = []  # Replanifier après déblocage
                            else:
                                stuck_count = 0
                            
                            last_position_check = drone_pos.copy()
                            last_movement_time = time.time()
                        
                        client.moveByVelocityAsync(float(vx), float(vy), float(vz), 0.1,
                                                  drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                                  yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(target_yaw)),
                                                  vehicle_name=drone_name)
                
                # Affichage console simple
                if iteration % 20 == 0:
                    print(f"📍 Pos: ({drone_pos[0]:.1f}, {drone_pos[1]:.1f}, {drone_pos[2]:.1f}) | "
                          f"WP: {current_waypoint} | Points: {len(pts_3d_world)} | "
                          f"Chemin: {len(current_path)}")
                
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
        
        # AFFICHAGE FINAL DE LA MISSION
        print("\n" + "="*60)
        print("GÉNÉRATION DE L'AFFICHAGE FINAL...")
        print("="*60)
        
        if len(trajectory_history) > 0:
            trajectory_array = np.array(trajectory_history)
            
            plt.ioff()
            fig = plt.figure(figsize=(16, 8))
            
            # Vue 3D de la trajectoire complète
            ax1 = fig.add_subplot(121, projection='3d')
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title('Trajectoire Complète 3D')
            
            # Waypoints
            wp_x = [w[0] for w in WAYPOINTS_3D]
            wp_y = [w[1] for w in WAYPOINTS_3D]
            wp_z = [w[2] for w in WAYPOINTS_3D]
            ax1.scatter(wp_x, wp_y, wp_z, c='blue', s=150, marker='s', label='Waypoints', edgecolors='black')
            
            # Trajectoire réelle
            ax1.plot(trajectory_array[:, 0], trajectory_array[:, 1], trajectory_array[:, 2], 
                    'r-', linewidth=2, alpha=0.8, label='Trajectoire réelle')
            
            # Chemins planifiés (en vert transparent)
            for i, path in enumerate(planned_paths_history):
                px = [p[0] for p in path]
                py = [p[1] for p in path]
                pz = [p[2] for p in path]
                label = 'Chemins A*' if i == 0 else None
                ax1.plot(px, py, pz, 'g-', linewidth=1, alpha=0.3, label=label)
            
            # Point de départ et arrivée
            ax1.scatter([trajectory_array[0, 0]], [trajectory_array[0, 1]], [trajectory_array[0, 2]], 
                       c='lime', s=200, marker='o', edgecolors='black', label='Départ')
            ax1.scatter([trajectory_array[-1, 0]], [trajectory_array[-1, 1]], [trajectory_array[-1, 2]], 
                       c='red', s=200, marker='X', edgecolors='black', label='Arrivée')
            
            ax1.legend()
            ax1.set_xlim(-PATROL_SIZE-10, PATROL_SIZE+10)
            ax1.set_ylim(-PATROL_SIZE-10, PATROL_SIZE+10)
            ax1.set_zlim(Z_MIN, Z_MAX)
            ax1.grid(True, alpha=0.3)
            
            # Vue 2D XY de la trajectoire
            ax2 = fig.add_subplot(122)
            ax2.set_aspect('equal')
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title('Vue XY - Trajectoire')
            ax2.grid(True, alpha=0.3)
            
            # Waypoints
            ax2.scatter(wp_x, wp_y, c='blue', s=150, marker='s', label='Waypoints', edgecolors='black')
            
            # Trajectoire avec gradient de couleur (temps)
            points = trajectory_array[:, :2].reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            from matplotlib.collections import LineCollection
            lc = LineCollection(segments, cmap='viridis', linewidth=2)
            lc.set_array(np.linspace(0, 1, len(segments)))
            ax2.add_collection(lc)
            
            # Chemins planifiés
            for path in planned_paths_history:
                px = [p[0] for p in path]
                py = [p[1] for p in path]
                ax2.plot(px, py, 'g-', linewidth=1, alpha=0.2)
            
            # Départ/Arrivée
            ax2.scatter([trajectory_array[0, 0]], [trajectory_array[0, 1]], 
                       c='lime', s=200, marker='o', edgecolors='black', label='Départ')
            ax2.scatter([trajectory_array[-1, 0]], [trajectory_array[-1, 1]], 
                       c='red', s=200, marker='X', edgecolors='black', label='Arrivée')
            
            ax2.legend()
            cbar = plt.colorbar(lc, ax=ax2, label='Temps (progression)')
            
            plt.tight_layout()
            
            # Statistiques
            total_distance = np.sum(np.linalg.norm(np.diff(trajectory_array, axis=0), axis=1))
            duration = len(trajectory_history) * 0.05  # 20Hz
            
            print(f"\n📊 STATISTIQUES DE LA MISSION:")
            print(f"   • Distance parcourue: {total_distance:.1f} m")
            print(f"   • Durée: {duration:.1f} s")
            print(f"   • Vitesse moyenne: {total_distance/duration:.2f} m/s")
            print(f"   • Points de trajectoire: {len(trajectory_history)}")
            print(f"   • Replanifications: {len(planned_paths_history)}")
            print(f"   • Altitude min/max: {trajectory_array[:, 2].min():.1f} / {trajectory_array[:, 2].max():.1f} m")
            
            plt.show()
            print("\n✓ Ferme la fenêtre pour terminer")
        
        print("✓ Mission terminée")

if __name__ == "__main__":
    main()
