import json
import math
import os
import cosysairsim as airsim
import time
from typing import List, Tuple, Dict

#--------------CONFIG----------------#
DRONE_COUNT = 6
SPACING = 2.0
TARGET_ALTITUDE = -15.0
SPEED = 5.0
SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

AREA_BOUNDS = {'x_min': -40, 'x_max': 40, 'y_min': -25, 'y_max': 25, 'z': -15}
PATROL_SPEED = 4.0
PATROL_STEP = 8.0
#------------------------------------#

def generate_flock_positions(n_drones, spacing):
    positions = []
    if n_drones <= 0:
        return positions
    positions.append((0.0, 0.0, 0.0))
    if n_drones == 1:
        return positions

    drones_placed = 1
    circle_level = 0
    radius = spacing

    while drones_placed < n_drones:
        circle_level += 1
        current_radius = radius * circle_level
        drones_on_circle = min(6 * circle_level, n_drones - drones_placed)
        for i in range(drones_on_circle):
            angle = (2 * math.pi * i) / drones_on_circle
            x = current_radius * math.cos(angle)
            y = current_radius * math.sin(angle)
            positions.append((round(x, 1), round(y, 1), 0.0))
            drones_placed += 1
            if drones_placed >= n_drones:
                break
    return positions

def update_settings_json(drone_count, spacing, settings_path):
    if os.path.exists(settings_path):
        with open(settings_path, "r") as f:
            settings = json.load(f)
    else:
        settings = {
            "SettingsVersion": 2.0,
            "SimMode": "Multirotor",
            "MoveWorldOrigin": True,
            "Vehicles": {}
        }
    settings["Vehicles"].clear()
    positions = generate_flock_positions(drone_count, spacing)
    for i, (x, y, z) in enumerate(positions):
        name = f"Drone{i}"
        settings["Vehicles"][name] = {
            "VehicleType": "SimpleFlight",
            "X": x,
            "Y": y,
            "Z": z,
            "EnableCollisionPassthrough": True
        }
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"settings.json mis à jour avec {drone_count} drones à {settings_path}")

def record_start_positions(client, drone_names):
    start_positions = {}
    for name in drone_names:
        try:
            pose = client.simGetVehiclePose(name)
            if pose:
                pos = pose.position
                start_positions[name] = (float(pos.x_val), float(pos.y_val), float(pos.z_val))
                print(f"Position de départ {name}: {start_positions[name]}")
        except Exception as e:
            print(f"Erreur lecture position {name}: {e}")
    return start_positions

def move_all_simultaneous(client, drone_names, targets, speed):
    if len(targets) != len(drone_names):
        print(f"Erreur: {len(targets)} cibles pour {len(drone_names)} drones")
        return
    move_futures = [client.moveToPositionAsync(x, y, z, speed, vehicle_name=name)
                    for name, (x, y, z) in zip(drone_names, targets)]
    for f in move_futures:
        f.join()

def patrol_zones_synchronized(client, drone_names, area_bounds, speed, step):
    print("Exploration synchronisée")
    num = len(drone_names)
    x_total = area_bounds['x_max'] - area_bounds['x_min']
    x_step = x_total / num
    zone_bounds = []
    for i in range(num):
        x_min = area_bounds['x_min'] + i * x_step
        x_max = area_bounds['x_min'] + (i + 1) * x_step
        zone_bounds.append({'x_min': x_min, 'x_max': x_max,
                            'y_min': area_bounds['y_min'], 'y_max': area_bounds['y_max'], 'z': area_bounds['z']})

    all_waypoints = {}
    for i, name in enumerate(drone_names):
        bounds = zone_bounds[i]
        waypoints = []
        y = bounds['y_min']
        toggle = True
        while y <= bounds['y_max']:
            x_start = bounds['x_min'] if toggle else bounds['x_max']
            x_end = bounds['x_max'] if toggle else bounds['x_min']
            waypoints.append((x_start, y, bounds['z']))
            waypoints.append((x_end, y, bounds['z']))
            y += step
            toggle = not toggle
        all_waypoints[name] = waypoints
        print(f"[{name}] {len(waypoints)} waypoints générés")

    max_waypoints = max(len(wps) for wps in all_waypoints.values())
    for wp_index in range(max_waypoints):
        futures = []
        for name in drone_names:
            wps = all_waypoints[name]
            if wp_index < len(wps):
                x, y, z = wps[wp_index]
                futures.append(client.moveToPositionAsync(x, y, z, speed, vehicle_name=name))
            else:
                futures.append(client.hoverAsync(vehicle_name=name))
        for f in futures:
            f.join()
        if (wp_index + 1) % 5 == 0:
            print(f"Progression: {wp_index + 1}/{max_waypoints} waypoints")

def return_to_start_and_land(client, drone_names, start_positions, timeout=30):
    print("Retour aux positions de départ")
    return_targets = [(start_positions.get(name, (0, 0, 0))[0],
                       start_positions.get(name, (0, 0, 0))[1],
                       -3) for name in drone_names]
    move_all_simultaneous(client, drone_names, return_targets, 3.0)
    hover_futures = [client.hoverAsync(vehicle_name=name) for name in drone_names]
    for f in hover_futures:
        f.join()
    print("Stabilisation avant atterrissage")
    landing_futures = [client.landAsync(vehicle_name=name) for name in drone_names]
    
    start_time = time.time()
    for f in landing_futures:
        while True:
            try:
                f.join(timeout=1)
                break
            except:
                if time.time() - start_time > timeout:
                    print("Timeout atterrissage, forçage terminé")
                    break
    print("Tous les drones ont atterri (ou timeout dépassé)")

def backup_original_settings(settings_path):
    backup_path = settings_path.replace(".json", "_backup.json")
    if os.path.exists(settings_path) and not os.path.exists(backup_path):
        import shutil
        shutil.copy2(settings_path, backup_path)
        print(f"Backup original sauvé: {backup_path}")
    return backup_path

def restore_original_settings(settings_path, backup_path):
    try:
        if os.path.exists(backup_path):
            import shutil
            shutil.copy2(backup_path, settings_path)
            print(f"Settings.json restauré depuis {backup_path}")
        else:
            minimal_settings = {"SettingsVersion": 2.0, "SimMode": "Multirotor",
                                "MoveWorldOrigin": True, "Vehicles": {}}
            with open(settings_path, "w") as f:
                json.dump(minimal_settings, f, indent=2)
            print("Settings.json nettoyé")
    except Exception as e:
        print(f"Erreur restauration: {e}")

def disconnect_all(client, drone_names):
    for name in drone_names:
        try:
            client.armDisarm(False, name)
            client.enableApiControl(False, name)
        except:
            pass

def main():
    backup_path = backup_original_settings(SETTINGS_PATH)
    update_settings_json(DRONE_COUNT, SPACING, SETTINGS_PATH)
    input("Lance AirSim puis appuie sur entrée")
    client = airsim.MultirotorClient()
    client.confirmConnection()
    names = client.listVehicles()
    start_positions = record_start_positions(client, names)
    for n in names:
        client.enableApiControl(True, n)
        client.armDisarm(True, n)
    takeoff_futures = [client.takeoffAsync(vehicle_name=n) for n in names]
    for f in takeoff_futures: f.join()
    positions = generate_flock_positions(len(names), SPACING)
    altitude_targets = [(x, y, TARGET_ALTITUDE) for x, y, _ in positions]
    move_all_simultaneous(client, names, altitude_targets, SPEED)
    patrol_zones_synchronized(client, names, AREA_BOUNDS, PATROL_SPEED, PATROL_STEP)
    return_to_start_and_land(client, names, start_positions)
    disconnect_all(client, names)
    if backup_path:
        restore_original_settings(SETTINGS_PATH, backup_path)
    print("MISSION TERMINÉE")

if __name__ == "__main__":
    main()
