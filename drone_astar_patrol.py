import json
import time
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import heapq
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
TARGET_ALTITUDE = -2.0
SPEED = 1.2

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

LIDAR_RADIUS = 10.0
LIDAR_POINTS = 360
LIDAR_ROT_PER_SEC = 5

MIN_DISTANCE = 0.2
MAX_DISTANCE = 50.0

# PATROUILLE AUTONOME
PATROL_SIZE = 50.0
WAYPOINTS = [
    (PATROL_SIZE/2, PATROL_SIZE/2),
    (PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, -PATROL_SIZE/2),
    (-PATROL_SIZE/2, PATROL_SIZE/2)
]

# A* GRID
GRID_RESOLUTION = 0.5  # mètres par cellule
GRID_SIZE = int((PATROL_SIZE * 2 + 20) / GRID_RESOLUTION)
GRID_OFFSET = (PATROL_SIZE + 10)
OBSTACLE_INFLATION = 1.5  # mètres d'inflation autour des obstacles

# Altitudes
MIN_ALTITUDE = -2.0
MAX_ALTITUDE = -8.0
ALTITUDE_STEP = 1.5
DENSITY_THRESHOLD = 150  # Si plus de N points proches, on monte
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
                        "VerticalFOVUpper": 15,
                        "VerticalFOVLower": -25,
                        "RotationsPerSecond": 5,
                        "PointsPerSecond": 120000,
                        "X": 0, "Y": 0, "Z": 0.7,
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
    print("✓ Settings.json configuré avec Lidar3D")

def get_lidar_3d(client, drone_name):
    try:
        lidar_data = client.getLidarData(lidar_name="Lidar3D", vehicle_name=drone_name)
        if len(lidar_data.point_cloud) < 3:
            return np.empty((0, 3))
        pts = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
        return pts
    except:
        return np.empty((0, 3))

def world_to_grid(x, y):
    gx = int((x + GRID_OFFSET) / GRID_RESOLUTION)
    gy = int((y + GRID_OFFSET) / GRID_RESOLUTION)
    return gx, gy

def grid_to_world(gx, gy):
    x = gx * GRID_RESOLUTION - GRID_OFFSET
    y = gy * GRID_RESOLUTION - GRID_OFFSET
    return x, y

def build_occupancy_grid(pts_3d, drone_z):
    """Construit une grille d'occupation 2D à partir du nuage 3D"""
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    
    if pts_3d.size == 0:
        return grid
    
    # Filtrer les points proches de l'altitude du drone (±1m)
    z_mask = np.abs(pts_3d[:, 2] - drone_z) < 1.0
    pts_plane = pts_3d[z_mask]
    
    if pts_plane.size == 0:
        return grid
    
    # Marquer les cellules occupées
    for pt in pts_plane:
        x, y = pt[0], pt[1]
        dist = np.sqrt(x**2 + y**2)
        if dist < MIN_DISTANCE or dist > MAX_DISTANCE:
            continue
        gx, gy = world_to_grid(x, y)
        if 0 <= gx < GRID_SIZE and 0 <= gy < GRID_SIZE:
            grid[gx, gy] = 1.0
    
    # Inflation des obstacles
    inflate_cells = int(OBSTACLE_INFLATION / GRID_RESOLUTION)
    inflated = np.copy(grid)
    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            if grid[i, j] > 0.5:
                for di in range(-inflate_cells, inflate_cells + 1):
                    for dj in range(-inflate_cells, inflate_cells + 1):
                        ni, nj = i + di, j + dj
                        if 0 <= ni < GRID_SIZE and 0 <= nj < GRID_SIZE:
                            inflated[ni, nj] = 1.0
    
    return inflated

def astar(grid, start, goal):
    """A* pathfinding sur grille 2D"""
    if grid[start[0], start[1]] > 0.5 or grid[goal[0], goal[1]] > 0.5:
        return None
    
    def heuristic(a, b):
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}
    
    directions = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
    
    while open_set:
        current = heapq.heappop(open_set)[1]
        
        if current == goal:
            # Reconstruire le chemin
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]
        
        for dx, dy in directions:
            neighbor = (current[0] + dx, current[1] + dy)
            
            if not (0 <= neighbor[0] < GRID_SIZE and 0 <= neighbor[1] < GRID_SIZE):
                continue
            if grid[neighbor[0], neighbor[1]] > 0.5:
                continue
            
            tentative_g = g_score[current] + np.sqrt(dx**2 + dy**2)
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
    
    return None

def smooth_path(path, grid):
    """Lisse le chemin en supprimant les points inutiles"""
    if not path or len(path) < 3:
        return path
    
    smoothed = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if line_of_sight(smoothed[-1], path[j], grid):
                smoothed.append(path[j])
                i = j
                break
            j -= 1
        else:
            i += 1
            if i < len(path):
                smoothed.append(path[i])
    
    return smoothed

def line_of_sight(p1, p2, grid):
    """Vérifie si une ligne droite entre deux points est libre"""
    x0, y0 = p1
    x1, y1 = p2
    
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    
    n = 1 + dx + dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    error = dx - dy
    dx *= 2
    dy *= 2
    
    for _ in range(n):
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            return False
        if grid[x, y] > 0.5:
            return False
        
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    
    return True

def main():
    print("=== PATROUILLE A* AUTONOME ===")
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
        
        current_altitude = TARGET_ALTITUDE
        client.moveToZAsync(current_altitude, SPEED, vehicle_name=drone_name).join()
        print(f"✓ Altitude {current_altitude}m atteinte")
        time.sleep(1)
        
        print("=== PATROUILLE LANCÉE ===\n")
        
        current_waypoint = 0
        current_path = []
        path_index = 0
        iteration = 0
        last_replan_time = 0
        
        # Visualisation
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        fig.canvas.manager.window.geometry("+1200+50")
        
        # Subplot 1: Grille d'occupation + chemin A*
        ax1.set_aspect('equal')
        ax1.set_xlim(-GRID_OFFSET, GRID_OFFSET)
        ax1.set_ylim(-GRID_OFFSET, GRID_OFFSET)
        ax1.set_title('Carte + Chemin A*')
        ax1.grid(True, alpha=0.3)
        
        grid_img = ax1.imshow(np.zeros((GRID_SIZE, GRID_SIZE)), 
                              extent=(-GRID_OFFSET, GRID_OFFSET, -GRID_OFFSET, GRID_OFFSET),
                              origin='lower', cmap='binary', alpha=0.5, vmin=0, vmax=1)
        
        path_line, = ax1.plot([], [], 'g-', linewidth=2, label='Chemin A*')
        waypoint_scatter = ax1.scatter([w[0] for w in WAYPOINTS], [w[1] for w in WAYPOINTS], 
                                       c='blue', s=100, marker='s', label='Waypoints')
        drone_marker = ax1.scatter([], [], c='red', s=200, marker='^', label='Drone')
        target_marker = ax1.scatter([], [], c='cyan', s=150, marker='*', label='Cible')
        ax1.legend()
        
        # Subplot 2: Vue 3D des points LIDAR
        ax2.set_aspect('equal')
        ax2.set_xlim(-10, 10)
        ax2.set_ylim(-10, 10)
        ax2.set_title('Vue LIDAR 2D')
        ax2.grid(True, alpha=0.3)
        lidar_scatter = ax2.scatter([], [], c='red', s=3, alpha=0.6)
        
        while True:
            try:
                # État du drone
                drone_state = client.getMultirotorState(vehicle_name=drone_name)
                drone_pos = np.array([
                    drone_state.kinematics_estimated.position.x_val,
                    drone_state.kinematics_estimated.position.y_val,
                    drone_state.kinematics_estimated.position.z_val
                ])
                
                # LIDAR 3D
                pts_3d = get_lidar_3d(client, drone_name)
                
                # Vérifier densité d'obstacles
                if pts_3d.size > 0:
                    dists = np.linalg.norm(pts_3d[:, :2], axis=1)
                    close_mask = dists < 5.0
                    density = np.sum(close_mask)
                    
                    if density > DENSITY_THRESHOLD and current_altitude > MAX_ALTITUDE:
                        print(f"⚠️ Zone dense ({density} pts) ! Montée...")
                        current_altitude -= ALTITUDE_STEP
                        current_altitude = max(current_altitude, MAX_ALTITUDE)
                        client.moveToZAsync(current_altitude, SPEED, vehicle_name=drone_name).join()
                        time.sleep(1)
                        print(f"✓ Nouvelle altitude: {current_altitude}m")
                
                # Replanifier toutes les 1 secondes ou si on n'a pas de chemin
                now = time.time()
                if not current_path or now - last_replan_time > 1.0:
                    # Construire grille d'occupation
                    grid = build_occupancy_grid(pts_3d, drone_pos[2])
                    
                    # Position actuelle et cible
                    start_grid = world_to_grid(drone_pos[0], drone_pos[1])
                    target_world = WAYPOINTS[current_waypoint]
                    goal_grid = world_to_grid(target_world[0], target_world[1])
                    
                    # A*
                    path = astar(grid, start_grid, goal_grid)
                    
                    if path:
                        path = smooth_path(path, grid)
                        current_path = [grid_to_world(p[0], p[1]) for p in path]
                        path_index = 0
                        last_replan_time = now
                        print(f"🗺️  Chemin replanifié: {len(current_path)} points")
                    else:
                        print("⚠️ Pas de chemin trouvé ! Montée...")
                        if current_altitude > MAX_ALTITUDE:
                            current_altitude -= ALTITUDE_STEP
                            current_altitude = max(current_altitude, MAX_ALTITUDE)
                            client.moveToZAsync(current_altitude, SPEED, vehicle_name=drone_name).join()
                            time.sleep(1)
                        current_path = []
                
                # Suivre le chemin
                if current_path and path_index < len(current_path):
                    target_pt = current_path[path_index]
                    diff = np.array(target_pt) - drone_pos[:2]
                    dist = np.linalg.norm(diff)
                    
                    if dist < 1.0:
                        path_index += 1
                        if path_index >= len(current_path):
                            # Waypoint atteint
                            current_waypoint = (current_waypoint + 1) % len(WAYPOINTS)
                            print(f"✓ Waypoint {current_waypoint} atteint!")
                            current_path = []
                    else:
                        direction = diff / (dist + 1e-6)
                        vx, vy = direction[0] * SPEED, direction[1] * SPEED
                        
                        client.moveByVelocityAsync(vx, vy, 0, 0.1,
                                                  drivetrain=airsim.DrivetrainType.ForwardOnly,
                                                  yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                                                  vehicle_name=drone_name)
                
                # Mise à jour visualisation
                if iteration % 10 == 0:
                    # Grille
                    grid = build_occupancy_grid(pts_3d, drone_pos[2])
                    grid_img.set_data(grid.T)
                    
                    # Chemin
                    if current_path:
                        path_x = [p[0] for p in current_path]
                        path_y = [p[1] for p in current_path]
                        path_line.set_data(path_x, path_y)
                    
                    # Drone
                    drone_marker.set_offsets([[drone_pos[0], drone_pos[1]]])
                    target_marker.set_offsets([WAYPOINTS[current_waypoint]])
                    
                    # LIDAR 2D
                    if pts_3d.size > 0:
                        z_mask = np.abs(pts_3d[:, 2]) < 0.8
                        pts_2d = pts_3d[z_mask, :2]
                        if pts_2d.size > 0:
                            lidar_scatter.set_offsets(pts_2d)
                    
                    fig.canvas.draw_idle()
                    plt.pause(0.01)
                    
                    print(f"📍 Pos: ({drone_pos[0]:.1f}, {drone_pos[1]:.1f}, {drone_pos[2]:.1f}) | "
                          f"Waypoint: {current_waypoint} | Alt: {current_altitude:.1f}m | "
                          f"Points: {len(pts_3d)}")
                
                iteration += 1
                time.sleep(0.05)
            
            except KeyboardInterrupt:
                print("\n✓ Arrêt...")
                break
            except Exception as e:
                print(f"⚠️ Erreur: {str(e)[:60]}")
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
        print("✓ Mission terminée")

if __name__ == "__main__":
    main()
