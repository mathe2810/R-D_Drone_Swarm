"""
SYSTÈME D'ÉVITEMENT RÉACTIF ABSOLU
===================================
Principe: Détection LIDAR en temps réel avec zones de sécurité strictes
- Zone CRITIQUE < 1.0m : STOP + RECUL immédiat
- Zone DANGER < 2.0m : Évitement latéral fort
- Zone ATTENTION < 3.5m : Évitement latéral doux

Pas de pathfinding complexe, juste réaction instantanée aux obstacles
"""

import json
import time
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cosysairsim as airsim

# ============ CONFIGURATION ============
SPEED_NORMAL = 1.2          # Vitesse normale (réduite pour meilleur contrôle)
SPEED_SLOW = 0.7            # Vitesse en zone d'attention
SPEED_EMERGENCY = -1.0      # Vitesse de recul d'urgence

# Zones de sécurité (XY principalement) - ANTICIPATION MAXIMALE
CRITICAL_ZONE = 3.0         # < 3m : RECUL OBLIGATOIRE
DANGER_ZONE = 6.0           # < 6m : Évitement fort + arc IMMÉDIAT
ATTENTION_ZONE = 9.0        # < 9m : Anticipation très précoce

# Détection de gros obstacles (arbres, murs)
BIG_OBSTACLE_THRESHOLD = 20  # Nombre de points dans rayon 3m = gros obstacle
BIG_OBSTACLE_RADIUS = 3.0    # Rayon pour compter les points groupés

# Altitude de vol (fixe)
TARGET_ALTITUDE = -3.0      # Z = -3m (négatif en AirSim)
ALTITUDE_MARGIN = 0.3       # Tolérance ±0.3m autour de l'altitude cible (strict)

# Waypoint acceptance radius
WAYPOINT_ARRIVAL_RADIUS = 6.0  # Zone circulaire de 6m (rayon XY) pour accepter l'arrivée

# LIDAR
MIN_DISTANCE = 0.3
MAX_DISTANCE = 40.0
LIDAR_Z_OFFSET = 0.8        # LIDAR est à +0.8m du centre du drone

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
    """Récupère points LIDAR 3D (garde sol en pente comme obstacle)"""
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

class ReactiveAvoidanceController:
    """Contrôleur d'évitement réactif pur - pas de planification"""
    
    def __init__(self):
        self.last_emergency_time = 0
        self.emergency_cooldown = 1.0  # Cooldown entre manœuvres d'urgence
        self.bypass_direction = None  # Direction de contournement mémorisée
        self.bypass_start_time = 0
        self.bypass_duration = 6.0  # Durée minimale du contournement (arc très large)
        self.critical_count = 0  # Compteur frames CRITICAL consécutives
        self.danger_count = 0  # Compteur frames DANGER consécutives
        self.attention_count = 0  # Compteur frames ATTENTION consécutives
        self.escape_vertical_mode = False  # Mode fuite verticale active
        self.escape_vertical_direction = 1  # +1 monter, -1 descendre
        self.big_obstacle_detected = False  # Gros obstacle devant
    
    def detect_big_obstacles(self, pts_3d_world, drone_pos, target_vec_norm):
        """
        Détecte les gros obstacles (arbres, murs) devant le drone
        Retourne: True si gros obstacle dans la direction de vol
        """
        if pts_3d_world.size == 0:
            return False
        
        obstacles_rel = pts_3d_world - drone_pos
        
        # Obstacles dans un cône devant (±45°)
        dots = np.dot(obstacles_rel[:, :2], target_vec_norm[:2])
        forward_mask = dots > 0.7  # cos(45°) ≈ 0.7
        
        if not np.any(forward_mask):
            return False
        
        forward_obs = pts_3d_world[forward_mask]
        
        # Chercher clusters denses (groupes de points proches)
        for obs in forward_obs:
            distances = np.linalg.norm(forward_obs - obs, axis=1)
            cluster_size = np.sum(distances < BIG_OBSTACLE_RADIUS)
            
            if cluster_size >= BIG_OBSTACLE_THRESHOLD:
                return True
        
        return False
        
    def analyze_obstacles_xy(self, drone_pos, pts_3d_world, target_pos):
        """
        Analyse les obstacles en XY principalement
        Retourne: (status, avoidance_vector, min_dist_xy)
        status: 'CRITICAL', 'DANGER', 'ATTENTION', 'CLEAR'
        """
        if pts_3d_world.size == 0:
            return 'CLEAR', np.zeros(3), float('inf')
        
        # Distances XY (principalement) et 3D complète
        obstacles_rel = pts_3d_world - drone_pos
        dists_xy = np.sqrt(obstacles_rel[:, 0]**2 + obstacles_rel[:, 1]**2)
        dists_3d = np.linalg.norm(obstacles_rel, axis=1)
        
        min_dist_xy = np.min(dists_xy)
        min_dist_3d = np.min(dists_3d)
        
        # Direction vers la cible (XY)
        target_dir_xy = target_pos[:2] - drone_pos[:2]
        target_dir_xy_norm = target_dir_xy / (np.linalg.norm(target_dir_xy) + 1e-6)
        
        # Vecteur d'évitement cumulé
        avoidance_vec = np.zeros(3)
        
        # === ZONE CRITIQUE < 1m ===
        critical_mask = dists_xy < CRITICAL_ZONE
        if np.any(critical_mask):
            # Obstacles TRÈS proches en XY
            critical_obs = obstacles_rel[critical_mask]
            
            for obs in critical_obs:
                # Vecteur de fuite (opposé à l'obstacle)
                flee_vec = -obs
                flee_vec[2] *= 0.3  # Moins d'importance sur Z
                
                dist_xy = np.sqrt(obs[0]**2 + obs[1]**2)
                if dist_xy < 1e-3:
                    dist_xy = 1e-3
                
                # Force inversement proportionnelle à distance²
                magnitude = 1.0 / (dist_xy**2 + 0.1)
                avoidance_vec += (flee_vec / np.linalg.norm(flee_vec + 1e-6)) * magnitude
            
            return 'CRITICAL', avoidance_vec, min_dist_xy
        
        # === ZONE DANGER < 2m ===
        danger_mask = dists_xy < DANGER_ZONE
        if np.any(danger_mask):
            danger_obs = obstacles_rel[danger_mask]
            
            # Vérifier si on avance VERS ces obstacles
            for obs in danger_obs:
                obs_dir_xy = obs[:2] / (np.linalg.norm(obs[:2]) + 1e-6)
                
                # Dot product: si > 0.5, on va vers l'obstacle
                heading_toward = np.dot(target_dir_xy_norm, obs_dir_xy)
                
                flee_vec = -obs
                flee_vec[2] *= 0.2
                
                dist_xy = np.sqrt(obs[0]**2 + obs[1]**2)
                magnitude = 1.5 / (dist_xy + 0.5)
                
                # Amplifier si on se dirige vers l'obstacle
                if heading_toward > 0.3:
                    magnitude *= 2.0
                
                avoidance_vec += (flee_vec / np.linalg.norm(flee_vec + 1e-6)) * magnitude
            
            return 'DANGER', avoidance_vec, min_dist_xy
        
        # === ZONE ATTENTION < 3.5m ===
        attention_mask = dists_xy < ATTENTION_ZONE
        if np.any(attention_mask):
            attention_obs = obstacles_rel[attention_mask]
            
            for obs in attention_obs:
                obs_dir_xy = obs[:2] / (np.linalg.norm(obs[:2]) + 1e-6)
                heading_toward = np.dot(target_dir_xy_norm, obs_dir_xy)
                
                # Seulement éviter si on va vers l'obstacle
                if heading_toward > 0.5:
                    flee_vec = -obs
                    flee_vec[2] *= 0.1
                    
                    dist_xy = np.sqrt(obs[0]**2 + obs[1]**2)
                    magnitude = 0.5 / (dist_xy + 1.0)
                    
                    avoidance_vec += (flee_vec / np.linalg.norm(flee_vec + 1e-6)) * magnitude
            
            if np.linalg.norm(avoidance_vec) > 1e-3:
                return 'ATTENTION', avoidance_vec, min_dist_xy
        
        return 'CLEAR', np.zeros(3), min_dist_xy
    
    def compute_velocity(self, drone_pos, target_pos, pts_3d_world):
        """
        Calcule la vélocité en combinant:
        1. Attraction vers target
        2. Répulsion des obstacles (XY principalement)
        3. Contournement latéral si obstacle bloque le chemin
        """
        now = time.time()
        
        # Analyse des obstacles
        status, avoidance_vec, min_dist_xy = self.analyze_obstacles_xy(
            drone_pos, pts_3d_world, target_pos
        )
        
        # Vecteur vers la cible
        target_vec = target_pos - drone_pos
        dist_to_target = np.linalg.norm(target_vec)
        
        # Waypoint atteint: zone circulaire de 3m au lieu d'un point précis
        if dist_to_target < WAYPOINT_ARRIVAL_RADIUS:
            self.bypass_direction = None  # Reset contournement
            print(f"✓ Waypoint atteint: {dist_to_target:.2f}m < {WAYPOINT_ARRIVAL_RADIUS}m")
            return np.zeros(3), status, min_dist_xy, True  # Arrivé
        
        target_vec_norm = target_vec / dist_to_target
        
        # Vérifier si on est en mode contournement actif
        in_bypass_mode = (self.bypass_direction is not None and 
                         now - self.bypass_start_time < self.bypass_duration)
        
        # === GESTION PAR ZONE ===
        
        if status == 'CRITICAL':
            # URGENCE: RECUL IMMÉDIAT + MONTÉE
            print(f"🚨 CRITIQUE: {min_dist_xy:.2f}m - RECUL URGENT")
            
            # Incrémenter compteur CRITICAL consécutives
            self.critical_count += 1
            
            # Réinitialiser compteur attention
            self.attention_count = 0
            
            # Si trop de CRITICAL d'affilée → FUITE VERTICALE RAPIDE
            if self.critical_count > 30:  # 1.5s de CRITICAL (réduit de 50)
                # Choisir direction verticale avec le moins d'obstacles (haut ou bas)
                escape_dir = 1
                if pts_3d_world.size > 0:
                    obstacles_rel = pts_3d_world - drone_pos
                    near_mask = np.linalg.norm(obstacles_rel, axis=1) < 5.0
                    # Z > 0 = obstacles AU-DESSUS, Z < 0 = obstacles EN-DESSOUS
                    obstacles_above = np.sum(near_mask & (obstacles_rel[:, 2] > 0))
                    obstacles_below = np.sum(near_mask & (obstacles_rel[:, 2] < 0))
                    # Aller HAUT (+1) si MOINS d'obstacles au-dessus, sinon BAS (-1)
                    escape_dir = 1 if obstacles_above < obstacles_below else -1
                self.escape_vertical_direction = escape_dir
                print(f"🔺 FUITE VERTICALE RAPIDE ({self.critical_count} frames) dir={'HAUT' if escape_dir==1 else 'BAS'}")
                self.escape_vertical_mode = True

            back_override = None
            # Si CRITICAL très long (>100 frames), ajouter recul fort + déviation latérale
            if self.critical_count > 100:
                back_vec = -target_vec_norm
                lateral = np.array([-back_vec[1], back_vec[0], 0.0])
                lateral = lateral / (np.linalg.norm(lateral) + 1e-6)
                back_vec = 0.6 * back_vec + 0.4 * lateral  # plus de latéral pour contourner
                back_vec = back_vec / (np.linalg.norm(back_vec) + 1e-6)
                back_override = back_vec * (SPEED_NORMAL * 1.5)  # recul plus franc
            
            # Normaliser vecteur d'évitement
            if np.linalg.norm(avoidance_vec) > 1e-3:
                avoidance_norm = avoidance_vec / np.linalg.norm(avoidance_vec)
            else:
                avoidance_norm = -target_vec_norm
            
            # Recul + montée
            velocity = avoidance_norm * abs(SPEED_EMERGENCY)

            # Appliquer back_override si présent (pour casser le blocage)
            if back_override is not None:
                velocity[:2] = back_override[:2]
            
            # Mode fuite verticale: MONTER/DESCENDRE TRÈS RAPIDEMENT
            if self.escape_vertical_mode:
                velocity[2] = 1.2 * self.escape_vertical_direction  # Vitesse verticale maximale
            else:
                velocity[2] = min(velocity[2] + 0.3, 0.5)
            
            self.last_emergency_time = now
            self.bypass_direction = None
            return velocity, status, min_dist_xy, False
        
        elif status == 'DANGER':
            # Réinitialiser compteur CRITICAL
            self.critical_count = 0
            
            # Réinitialiser compteur attention
            self.attention_count = 0
            
            # Incrémenter compteur DANGER
            self.danger_count += 1
            
            # DÉSACTIVÉ: détection gros obstacles mais sans fuite verticale
            self.big_obstacle_detected = self.detect_big_obstacles(pts_3d_world, drone_pos, target_vec_norm)
            if self.big_obstacle_detected and not self.escape_vertical_mode:
                escape_dir = 1
                if pts_3d_world.size > 0:
                    obstacles_rel = pts_3d_world - drone_pos
                    near_mask = np.linalg.norm(obstacles_rel, axis=1) < 5.0
                    obstacles_above = np.sum(near_mask & (obstacles_rel[:, 2] > 0))
                    obstacles_below = np.sum(near_mask & (obstacles_rel[:, 2] < 0))
                    escape_dir = 1 if obstacles_above < obstacles_below else -1
                self.escape_vertical_direction = escape_dir
                print(f"🌲 GROS OBSTACLE DÉTECTÉ → Fuite verticale {'HAUT' if escape_dir==1 else 'BAS'} (obs_dessus:{obstacles_above}, obs_dessous:{obstacles_below})")
                self.escape_vertical_mode = True
            
            # Si DANGER prolongé (>100 frames = 5s), activer fuite verticale aussi
            if self.danger_count > 60:
                escape_dir = 1
                if pts_3d_world.size > 0:
                    obstacles_rel = pts_3d_world - drone_pos
                    near_mask = np.linalg.norm(obstacles_rel, axis=1) < 5.0
                    obstacles_above = np.sum(near_mask & (obstacles_rel[:, 2] > 0))
                    obstacles_below = np.sum(near_mask & (obstacles_rel[:, 2] < 0))
                    escape_dir = 1 if obstacles_above < obstacles_below else -1
                self.escape_vertical_direction = escape_dir
                print(f"🔺 FUITE VERTICALE ACTIVÉE (DANGER prolongé {self.danger_count} frames) dir={'HAUT' if escape_dir==1 else 'BAS'}")
                self.escape_vertical_mode = True
            
            # Si fuite verticale était active, essayer de terminer
            if self.escape_vertical_mode and min_dist_xy > 7.0:
                print("✓ FUITE VERTICALE terminée - Retour contournement XY")
                self.escape_vertical_mode = False
                self.big_obstacle_detected = False
            
            # Déclencher mode contournement si pas déjà actif
            if not in_bypass_mode:
                # Calculer direction de contournement (perpendiculaire à la cible)
                target_xy = target_vec_norm[:2]
                # Vecteur perpendiculaire (rotation 90°)
                perp_left = np.array([-target_xy[1], target_xy[0], 0.0])
                perp_right = np.array([target_xy[1], -target_xy[0], 0.0])
                
                # Choisir le côté avec moins d'obstacles
                # Compter obstacles à gauche vs droite
                if pts_3d_world.size > 0:
                    obstacles_rel = pts_3d_world - drone_pos
                    dots_left = np.dot(obstacles_rel[:, :2], perp_left[:2])
                    dots_right = np.dot(obstacles_rel[:, :2], perp_right[:2])
                    
                    obs_left = np.sum((dots_left > 0) & (np.linalg.norm(obstacles_rel[:, :2], axis=1) < 12.0))
                    obs_right = np.sum((dots_right > 0) & (np.linalg.norm(obstacles_rel[:, :2], axis=1) < 12.0))
                    
                    # Choisir côté le moins encombré
                    self.bypass_direction = perp_right if obs_right < obs_left else perp_left
                else:
                    self.bypass_direction = perp_left
                
                self.bypass_start_time = now
                print(f"🔄 CONTOURNEMENT activé vers {'GAUCHE' if np.array_equal(self.bypass_direction, perp_left) else 'DROITE'}")
            
            # Mode contournement: arc de cercle progressif
            avoidance_norm = avoidance_vec / (np.linalg.norm(avoidance_vec) + 1e-6)
            
            # Vérifier que bypass_direction est valide
            if self.bypass_direction is not None:
                bypass_norm = self.bypass_direction / (np.linalg.norm(self.bypass_direction) + 1e-6)
            else:
                # Fallback: utiliser perpendiculaire à target
                target_xy = target_vec_norm[:2]
                bypass_norm = np.array([-target_xy[1], target_xy[0], 0.0])
            
            # Interpolation pour arc de cercle: début TRÈS latéral, fin vers cible
            time_in_bypass = now - self.bypass_start_time
            arc_progress = min(time_in_bypass / self.bypass_duration, 1.0)
            
            # Au début: 90% latéral, à la fin: 45% latéral (arc très large)
            lateral_weight = 0.90 - (arc_progress * 0.45)
            target_weight = 0.08 + (arc_progress * 0.52)
            avoid_weight = 0.02
            
            velocity = (lateral_weight * bypass_norm * SPEED_SLOW + 
                       target_weight * target_vec_norm * SPEED_SLOW + 
                       avoid_weight * avoidance_norm * SPEED_SLOW)
            
            # Pas de fuite verticale, altitude maintenue strictement
            # (correction altitude appliquée après)
            
            # Limiter vitesse
            vel_mag = np.linalg.norm(velocity)
            if vel_mag > SPEED_SLOW:
                velocity = (velocity / vel_mag) * SPEED_SLOW
            
            return velocity, status, min_dist_xy, False
        
        elif status == 'ATTENTION':
            # Réinitialiser compteurs
            self.danger_count = 0
            
            # Incrémenter compteur ATTENTION
            self.attention_count += 1
            
            # Si ATTENTION prolongé (>150 frames = 7.5s), activer fuite verticale
            if self.attention_count > 150:
                escape_dir = 1
                if pts_3d_world.size > 0:
                    obstacles_rel = pts_3d_world - drone_pos
                    near_mask = np.linalg.norm(obstacles_rel, axis=1) < 5.0
                    obstacles_above = np.sum(near_mask & (obstacles_rel[:, 2] > 0))
                    obstacles_below = np.sum(near_mask & (obstacles_rel[:, 2] < 0))
                    escape_dir = 1 if obstacles_above < obstacles_below else -1
                self.escape_vertical_direction = escape_dir
                print(f"🔺 FUITE VERTICALE ACTIVÉE (ATTENTION prolongé {self.attention_count} frames) dir={'HAUT' if escape_dir==1 else 'BAS'}")
                self.escape_vertical_mode = True
            
            # Si en mode contournement, continuer en arc
            if in_bypass_mode:
                print(f"⚡ ATTENTION - Contournement arc de cercle")
                bypass_norm = self.bypass_direction / (np.linalg.norm(self.bypass_direction) + 1e-6)
                avoidance_norm = avoidance_vec / (np.linalg.norm(avoidance_vec) + 1e-6)
                
                # Arc de cercle progressif en ATTENTION
                time_in_bypass = now - self.bypass_start_time
                arc_progress = min(time_in_bypass / self.bypass_duration, 1.0)
                
                # Vérifier que bypass_direction est valide
                if self.bypass_direction is not None:
                    bypass_norm = self.bypass_direction / (np.linalg.norm(self.bypass_direction) + 1e-6)
                else:
                    # Fallback: utiliser perpendiculaire
                    target_xy = target_vec_norm[:2]
                    bypass_norm = np.array([-target_xy[1], target_xy[0], 0.0])
                
                # Début: 80% latéral, fin: 35% latéral
                lateral_weight = 0.80 - (arc_progress * 0.45)
                target_weight = 0.18 + (arc_progress * 0.62)
                avoid_weight = 0.02
                
                velocity = (lateral_weight * bypass_norm * SPEED_NORMAL + 
                           target_weight * target_vec_norm * SPEED_NORMAL + 
                           avoid_weight * avoidance_norm * SPEED_SLOW)
                
                # Ajouter composante verticale si mode fuite verticale
                if self.escape_vertical_mode:
                    velocity[2] = 0.6 * self.escape_vertical_direction
            else:
                # Évitement doux standard
                print(f"⚡ ATTENTION: {min_dist_xy:.2f}m - Évitement doux")
                avoidance_norm = avoidance_vec / (np.linalg.norm(avoidance_vec) + 1e-6)
                
                # Combiner: 60% vers cible, 40% évitement
                velocity = 0.6 * target_vec_norm * SPEED_NORMAL + 0.4 * avoidance_norm * SPEED_SLOW
                
                # Ajouter composante verticale si mode fuite verticale
                if self.escape_vertical_mode:
                    velocity[2] = 0.6 * self.escape_vertical_direction
            
            vel_mag = np.linalg.norm(velocity)
            if vel_mag > SPEED_NORMAL:
                velocity = (velocity / vel_mag) * SPEED_NORMAL
            
            return velocity, status, min_dist_xy, False
        
        else:  # CLEAR
            # Réinitialiser compteurs
            self.critical_count = 0
            self.danger_count = 0
            self.attention_count = 0
            
            # Sortir du mode contournement si zone claire (après arc complet)
            if in_bypass_mode and now - self.bypass_start_time > 3.5:
                self.bypass_direction = None
                print("✓ CONTOURNEMENT terminé - Retour navigation directe")
            
            # Sortir de fuite verticale
            if self.escape_vertical_mode:
                print("✓ FUITE VERTICALE terminée - Zone claire")
                self.escape_vertical_mode = False
            
            # Si contournement encore actif (début), continuer un peu
            if in_bypass_mode and self.bypass_direction is not None:
                bypass_norm = self.bypass_direction / (np.linalg.norm(self.bypass_direction) + 1e-6)
                velocity = 0.7 * target_vec_norm * SPEED_NORMAL + 0.3 * bypass_norm * SPEED_NORMAL

                # === RETOUR ALTITUDE WAYPOINT EN CLEAR ===
                z_error = drone_pos[2] - target_pos[2]
                if abs(z_error) > 0.5:
                    velocity[2] = -z_error * 0.6
                    if abs(velocity[2]) > 0.8:
                        velocity[2] = 0.8 if velocity[2] > 0 else -0.8
            else:
                # Aucun obstacle proche, avancer normalement
                velocity = target_vec_norm * SPEED_NORMAL

                # === RETOUR ALTITUDE WAYPOINT EN CLEAR ===
                z_error = drone_pos[2] - target_pos[2]
                if abs(z_error) > 0.5:
                    velocity[2] = -z_error * 0.6
                    if abs(velocity[2]) > 0.8:
                        velocity[2] = 0.8 if velocity[2] > 0 else -0.8
            
            return velocity, status, min_dist_xy, False

def main():
    print("=" * 60)
    print("SYSTÈME D'ÉVITEMENT RÉACTIF ABSOLU")
    print("Zones: CRITIQUE <1m | DANGER <2m | ATTENTION <3.5m")
    print("=" * 60)
    
    update_settings_json()
    input("\nLance AirSim puis appuie sur Entrée...")
    
    try:
        client = airsim.MultirotorClient()
        client.confirmConnection()
        drone_name = "Drone0"
        
        print("✓ Connexion établie")
        client.enableApiControl(True, drone_name)
        client.armDisarm(True, drone_name)
        
        print("⏳ Décollage...")
        client.takeoffAsync(vehicle_name=drone_name).join()
        time.sleep(2)

        # Monter à l'altitude de croisière avant de bouger
        client.moveToZAsync(TARGET_ALTITUDE, 1.0, vehicle_name=drone_name).join()
        time.sleep(1)
        
        # Position initiale
        first_wp = WAYPOINTS_3D[0]
        client.moveToPositionAsync(first_wp[0], first_wp[1], first_wp[2], 
                                   SPEED_NORMAL, vehicle_name=drone_name).join()
        print(f"✓ Position initiale: {first_wp}")
        time.sleep(1)
        
        print("\n=== NAVIGATION RÉACTIVE LANCÉE ===\n")
        
        # Initialisation
        controller = ReactiveAvoidanceController()
        current_waypoint = 0
        iteration = 0
        
        # Historique
        trajectory_history = []
        log_records = []
        collision_count = 0
        emergency_count = 0
        
        # Lissage vélocité
        prev_velocity = np.zeros(3)
        smooth_alpha = 0.25  # Lissage plus réactif
        
        # Visualisation temps réel LIDAR XY + Waypoints (petite fenêtre en haut à droite)
        plt.ion()
        fig_live = plt.figure(figsize=(6, 3))  # Réduit de 14x6 à 6x3
        
        # Positionner en haut à droite EXTRÊME de l'écran
        mngr = plt.get_current_fig_manager()
        try:
            # Pour Windows - pousser encore plus à droite
            mngr.window.wm_geometry("+2400+20")  # x=2400, y=20 (coin haut droite)
        except Exception:
            try:
                mngr.window.wm_geometry("+2000+20")
            except Exception:
                pass
        
        # Sous-plot 1: LIDAR centré sur drone
        ax_live = fig_live.add_subplot(121)
        ax_live.set_xlim(-20, 20)  # Réduit de 30 à 20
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
        # Cercles de zones (plus fins)
        circle_critical = plt.Circle((0, 0), CRITICAL_ZONE, color='red', fill=False, linestyle='--', linewidth=1, alpha=0.6)
        circle_danger = plt.Circle((0, 0), DANGER_ZONE, color='orange', fill=False, linestyle='--', linewidth=0.8, alpha=0.4)
        ax_live.add_patch(circle_critical)
        ax_live.add_patch(circle_danger)
        
        # Sous-plot 2: Vue globale avec tous les waypoints
        ax_global = fig_live.add_subplot(122)
        ax_global.set_xlim(-PATROL_SIZE, PATROL_SIZE)
        ax_global.set_ylim(-PATROL_SIZE, PATROL_SIZE)
        ax_global.set_xlabel('X (m)', fontsize=7)
        ax_global.set_ylabel('Y (m)', fontsize=7)
        ax_global.set_title('Waypoints', fontsize=8)
        ax_global.set_aspect('equal')
        ax_global.grid(True, alpha=0.3)
        ax_global.tick_params(labelsize=6)
        
        # Tous les waypoints
        wp_x = [w[0] for w in WAYPOINTS_3D]
        wp_y = [w[1] for w in WAYPOINTS_3D]
        scatter_waypoints = ax_global.scatter(wp_x, wp_y, c='gray', s=60, marker='s', 
                                             alpha=0.4, edgecolors='black', linewidths=0.5)
        scatter_current_wp = ax_global.scatter([], [], c='green', s=100, marker='s', 
                                              edgecolors='black', linewidths=2)
        scatter_drone_global = ax_global.scatter([], [], c='blue', s=60, marker='o', 
                                                edgecolors='black', linewidths=1)
        trajectory_line, = ax_global.plot([], [], 'b-', alpha=0.5, linewidth=0.8)
        
        # Numéros des waypoints (plus petits)
        for i, (x, y) in enumerate(zip(wp_x, wp_y)):
            ax_global.text(x, y+3, f'{i}', ha='center', fontsize=7, fontweight='bold')
        
        plt.tight_layout(pad=0.5)
        plt.draw()
        plt.pause(0.001)
        
        while True:
            try:
                # Position actuelle
                drone_state = client.getMultirotorState(vehicle_name=drone_name)
                pos = drone_state.kinematics_estimated.position
                drone_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
                trajectory_history.append(drone_pos.copy())
                
                # LIDAR
                pts_3d_local = get_lidar_3d(client, drone_name)
                pts_3d_world = pts_3d_local + drone_pos if pts_3d_local.size > 0 else np.empty((0, 3))
                
                # Cible actuelle
                target_pos = np.array(WAYPOINTS_3D[current_waypoint])
                dist_to_target = np.linalg.norm(target_pos - drone_pos)
                
                # Vérifier si waypoint atteint (utiliser même radius que compute_velocity)
                if dist_to_target < WAYPOINT_ARRIVAL_RADIUS:
                    current_waypoint = (current_waypoint + 1) % len(WAYPOINTS_3D)
                    print(f"\n✓ Waypoint {current_waypoint} atteint! Distance: {dist_to_target:.2f}m < {WAYPOINT_ARRIVAL_RADIUS}m\n")
                    prev_velocity = np.zeros(3)  # Reset lissage
                    continue
                
                # Calculer vélocité avec évitement réactif
                velocity, status, min_dist_xy, arrived = controller.compute_velocity(
                    drone_pos, target_pos, pts_3d_world
                )
                
                # === CORRECTION ALTITUDE FORCÉE ===
                # TOUJOURS maintenir l'altitude cible
                z_error = drone_pos[2] - TARGET_ALTITUDE
                if abs(z_error) > ALTITUDE_MARGIN:
                    # Corriger Z: remonter si trop bas, descendre si trop haut
                    velocity[2] = -z_error * 1.2  # PID très fort pour forcer altitude
                    # Limiter vitesse verticale
                    if abs(velocity[2]) > 1.5:
                        velocity[2] = 1.5 if velocity[2] > 0 else -1.5
                    if abs(z_error) > 3.0:  # Erreur importante
                        print(f"   ⚠️ ALTITUDE CORRECTION: Z_error={z_error:.2f}m → vz={velocity[2]:.2f}m/s")
                else:
                    # Maintenir altitude même si dans marge
                    velocity[2] = -z_error * 0.5

                # Filet de sécurité sol: si on est proche/au-dessus du sol (z > -0.5 en NED), forcer une remontée
                if drone_pos[2] > -0.5:
                    velocity[:2] = 0.0
                    velocity[2] = -1.0
                    print("   ⬆️ RECUP SOL: remontée forcée (z > -0.5m)")
                
                # Statistiques
                if status == 'CRITICAL':
                    collision_count += 1
                if status in ['CRITICAL', 'DANGER']:
                    emergency_count += 1
                
                # Lissage (plus léger en urgence)
                if status == 'CRITICAL':
                    smooth_alpha = 0.05  # Ultra réactif
                elif status == 'DANGER':
                    smooth_alpha = 0.15
                else:
                    smooth_alpha = 0.25
                
                velocity = smooth_alpha * prev_velocity + (1.0 - smooth_alpha) * velocity
                prev_velocity = velocity.copy()
                
                # Appliquer vélocité
                vel_mag = np.linalg.norm(velocity)
                if vel_mag > 0.1:
                    vx, vy, vz = velocity
                    target_yaw = np.degrees(np.arctan2(vy, vx))
                    
                    client.moveByVelocityAsync(
                        float(vx), float(vy), float(vz), 0.1,
                        drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                        yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=float(target_yaw)),
                        vehicle_name=drone_name
                    )
                
                # Log
                log_records.append([
                    time.time(),
                    drone_pos[0], drone_pos[1], drone_pos[2],
                    velocity[0], velocity[1], velocity[2],
                    min_dist_xy,
                    len(pts_3d_world),
                    1 if status == 'CRITICAL' else 0,
                    1 if status == 'DANGER' else 0,
                    1 if status == 'ATTENTION' else 0,
                    target_pos[0], target_pos[1], target_pos[2],
                    dist_to_target,
                    current_waypoint,
                    1 if controller.bypass_direction is not None else 0,
                    np.min(pts_3d_world[:, 2]) if pts_3d_world.size > 0 else 999  # Z min obstacle
                ])
                
                # Console
                if iteration % 15 == 0:
                    status_icon = {'CRITICAL': '🚨', 'DANGER': '⚠️', 'ATTENTION': '⚡', 'CLEAR': '✓'}
                    icon = status_icon.get(status, '?')
                    print(f"{icon} [{status:9s}] WP{current_waypoint} Dist:{dist_to_target:5.1f}m | "
                          f"MinXY:{min_dist_xy:5.2f}m | Pts:{len(pts_3d_world):4d} | "
                          f"Vel:{vel_mag:4.2f}m/s | Pos:({drone_pos[0]:5.1f},{drone_pos[1]:5.1f},{drone_pos[2]:5.1f})")
                
                # Mise à jour visualisation LIDAR XY en temps réel
                if iteration % 3 == 0:  # Tous les 3 frames pour fluidité
                    # === SUBPLOT 1: LIDAR centré sur drone ===
                    # Points LIDAR en coordonnées relatives au drone (XY uniquement)
                    if pts_3d_local.size > 0:
                        lidar_xy = pts_3d_local[:, :2]  # Seulement X et Y
                        scatter_lidar.set_offsets(lidar_xy)
                        
                        # Coloration par distance
                        dists_xy = np.sqrt(lidar_xy[:, 0]**2 + lidar_xy[:, 1]**2)
                        colors = np.where(dists_xy < CRITICAL_ZONE, 'red',
                                 np.where(dists_xy < DANGER_ZONE, 'orange',
                                 np.where(dists_xy < ATTENTION_ZONE, 'yellow', 'green')))
                        scatter_lidar.set_color(colors)
                    else:
                        scatter_lidar.set_offsets(np.empty((0, 2)))
                    
                    # Position cible relative
                    target_rel = target_pos[:2] - drone_pos[:2]
                    scatter_target.set_offsets([target_rel])
                    
                    # Titre avec statut (plus compact)
                    status_short = {'CRITICAL': '🚨', 'DANGER': '⚠️', 'ATTENTION': '⚡', 'CLEAR': '✓'}
                    ax_live.set_title(f'{status_short.get(status, "?")} {min_dist_xy:.1f}m', fontsize=8)
                    
                    # === SUBPLOT 2: Vue globale waypoints ===
                    # Position drone dans monde
                    scatter_drone_global.set_offsets([drone_pos[:2]])
                    
                    # Waypoint actuel en vert
                    current_wp_pos = WAYPOINTS_3D[current_waypoint]
                    scatter_current_wp.set_offsets([current_wp_pos[:2]])
                    
                    # Trajectoire
                    if len(trajectory_history) > 1:
                        traj_array = np.array(trajectory_history)
                        trajectory_line.set_data(traj_array[:, 0], traj_array[:, 1])
                    
                    # Titre avec info waypoint (compact)
                    ax_global.set_title(f'WP{current_waypoint} {dist_to_target:.0f}m', fontsize=8)
                    
                    fig_live.canvas.draw_idle()
                    fig_live.canvas.flush_events()
                
                iteration += 1
                time.sleep(0.05)
            
            except KeyboardInterrupt:
                print("\n✓ Arrêt demandé")
                break
            except Exception as e:
                print(f"⚠️ Erreur: {str(e)[:80]}")
                time.sleep(0.2)
    
    except Exception as e:
        print(f"✗ Erreur fatale: {e}")
    
    finally:
        try:
            # Fermer fenêtre temps réel
            plt.ioff()
            plt.close(fig_live)
            
            print("\n⏳ Atterrissage...")
            client.hoverAsync(vehicle_name=drone_name).join()
            time.sleep(1)
            client.landAsync(vehicle_name=drone_name).join()
            time.sleep(2)
            client.armDisarm(False, drone_name)
            client.enableApiControl(False, drone_name)
        except:
            pass
        
        # SAUVEGARDE & AFFICHAGE
        print("\n" + "=" * 60)
        print("GÉNÉRATION DES RÉSULTATS")
        print("=" * 60)
        
        if len(log_records) > 0:
            # CSV
            log_path = f"reactive_log_{int(time.time())}.csv"
            header = "time,x,y,z,vx,vy,vz,min_dist_xy,pts_count,is_critical,is_danger,is_attention,target_x,target_y,target_z,dist_to_target,waypoint,in_bypass,z_min_obstacle"
            np.savetxt(log_path, np.array(log_records), delimiter=",", header=header, comments="")
            print(f"✓ Log sauvegardé: {log_path}")
            
            # Statistiques
            logs = np.array(log_records)
            duration = logs[-1, 0] - logs[0, 0]
            critical_frames = int(np.sum(logs[:, 9]))
            danger_frames = int(np.sum(logs[:, 10]))
            attention_frames = int(np.sum(logs[:, 11]))
            
            print(f"\n📊 STATISTIQUES:")
            print(f"   • Durée: {duration:.1f}s ({len(logs)} frames)")
            print(f"   • Distance parcourue: {np.sum(np.linalg.norm(np.diff(np.array(trajectory_history), axis=0), axis=1)):.1f}m")
            print(f"   • Frames CRITIQUE (<1m): {critical_frames} ({100*critical_frames/len(logs):.1f}%)")
            print(f"   • Frames DANGER (<2m): {danger_frames} ({100*danger_frames/len(logs):.1f}%)")
            print(f"   • Frames ATTENTION (<3.5m): {attention_frames} ({100*attention_frames/len(logs):.1f}%)")
            print(f"   • Distance min XY: {np.min(logs[:, 7]):.3f}m")
        
        # Visualisation
        if len(trajectory_history) > 10:
            traj = np.array(trajectory_history)
            
            fig = plt.figure(figsize=(14, 6))
            
            # Vue 3D
            ax1 = fig.add_subplot(121, projection='3d')
            ax1.set_xlabel('X (m)')
            ax1.set_ylabel('Y (m)')
            ax1.set_zlabel('Z (m)')
            ax1.set_title('Trajectoire - Évitement Réactif')
            
            # Waypoints
            wp_x = [w[0] for w in WAYPOINTS_3D]
            wp_y = [w[1] for w in WAYPOINTS_3D]
            wp_z = [w[2] for w in WAYPOINTS_3D]
            ax1.scatter(wp_x, wp_y, wp_z, c='blue', s=150, marker='s', 
                       label='Waypoints', edgecolors='black')
            
            # Trajectoire colorée par statut
            ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 
                    'r-', linewidth=2, alpha=0.7, label='Trajectoire')
            
            ax1.scatter([traj[0, 0]], [traj[0, 1]], [traj[0, 2]], 
                       c='lime', s=200, marker='o', label='Départ')
            ax1.scatter([traj[-1, 0]], [traj[-1, 1]], [traj[-1, 2]], 
                       c='red', s=200, marker='X', label='Arrivée')
            
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Vue 2D XY
            ax2 = fig.add_subplot(122)
            ax2.set_aspect('equal')
            ax2.set_xlabel('X (m)')
            ax2.set_ylabel('Y (m)')
            ax2.set_title('Vue XY - Trajectoire')
            ax2.grid(True, alpha=0.3)
            
            ax2.scatter(wp_x, wp_y, c='blue', s=150, marker='s', 
                       label='Waypoints', edgecolors='black')
            
            # Coloration par temps
            points = traj[:, :2].reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            from matplotlib.collections import LineCollection
            lc = LineCollection(segments, cmap='viridis', linewidth=2)
            lc.set_array(np.linspace(0, 1, len(segments)))
            ax2.add_collection(lc)
            
            ax2.scatter([traj[0, 0]], [traj[0, 1]], 
                       c='lime', s=200, marker='o', label='Départ')
            ax2.scatter([traj[-1, 0]], [traj[-1, 1]], 
                       c='red', s=200, marker='X', label='Arrivée')
            
            ax2.legend()
            plt.colorbar(lc, ax=ax2, label='Temps')
            
            plt.tight_layout()
            plt.show()
        
        print("\n✓ Mission terminée")

if __name__ == "__main__":
    main()
