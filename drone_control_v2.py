import json
import time
import numpy as np
import matplotlib.pyplot as plt
from pynput import keyboard
import cosysairsim as airsim

# ---------------- CONFIG ---------------- #
DRONE_COUNT = 1
TARGET_ALTITUDE = -1.0
SPEED = 3.0
ALT_SPEED = 1.5  # vitesse verticale

SETTINGS_PATH = r"C:/Users/mathe/OneDrive/Documents/AirSim/settings.json"

LIDAR_RADIUS = 5.0
LIDAR_POINTS = 360
LIDAR_ROT_PER_SEC = 5

MIN_DISTANCE = 0.2
MAX_DISTANCE = 50.0
OBSTACLE_THRESHOLD = 1.0
# ---------------------------------------- #

vx = 0
vy = 0
vz = 0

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

def on_press(key):
    global vx, vy, vz
    try:
        if key == keyboard.Key.up:
            vx = SPEED
        elif key == keyboard.Key.down:
            vx = -SPEED
        elif key == keyboard.Key.left:
            vy = -SPEED
        elif key == keyboard.Key.right:
            vy = SPEED
        elif key == keyboard.Key.page_up:
            vz = -ALT_SPEED
        elif key == keyboard.Key.page_down:
            vz = ALT_SPEED
        elif key == keyboard.Key.esc:
            return False
    except AttributeError:
        pass

def on_release(key):
    global vx, vy, vz
    if key in [keyboard.Key.up, keyboard.Key.down]:
        vx = 0
    if key in [keyboard.Key.left, keyboard.Key.right]:
        vy = 0
    if key in [keyboard.Key.page_up, keyboard.Key.page_down]:
        vz = 0

def main():
    global vx, vy, vz
    print("=== MISSION DRONE LIDAR EN TEMPS RÉEL ===")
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
    scatter = ax.scatter([], [], c='r', s=5)
    line_front, = ax.plot([0,0], [0,LIDAR_RADIUS], 'b', lw=2)

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    try:
        while True:
            pts_2d = get_lidar_points(client, drone_name)

            ax.clear()
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_rlim(0, LIDAR_RADIUS)

            # flèche avant
            ax.plot([0,0], [0,LIDAR_RADIUS], 'b', lw=2)

            if pts_2d.size > 0:
                angles = np.arctan2(pts_2d[:,1], pts_2d[:,0])
                distances = np.linalg.norm(pts_2d, axis=1)
                ax.scatter(angles, distances, c='r', s=5)
                dist_min = np.min(distances)
                print(f"Points LIDAR: {len(pts_2d)}, Distance min obstacle: {dist_min:.2f} m")
                if dist_min < OBSTACLE_THRESHOLD:
                    print("⚠️ Obstacle trop proche !")

            client.moveByVelocityAsync(vx, vy, vz, 0.1,
                                      drivetrain=airsim.DrivetrainType.ForwardOnly,
                                      yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                                      vehicle_name=drone_name)

            plt.pause(0.05)  # mise à jour live

    except KeyboardInterrupt:
        print("Arrêt manuel...")

    client.hoverAsync(vehicle_name=drone_name).join()
    client.landAsync(vehicle_name=drone_name).join()
    client.armDisarm(False, drone_name)
    client.enableApiControl(False, drone_name)
    listener.stop()
    print("Mission terminée")

if __name__ == "__main__":
    main()
