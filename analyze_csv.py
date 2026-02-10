import numpy as np
import sys

csv_file = sys.argv[1] if len(sys.argv) > 1 else 'reactive_log_1766011012.csv'
data = np.genfromtxt(csv_file, delimiter=',', names=True, skip_header=0)
print(f'Analyzing: {csv_file}\n')

print('=== ANALYSE COMPORTEMENT ===')
print(f'Frames totales: {len(data)}')
print(f'CRITICAL: {np.sum(data["is_critical"]):.0f} ({100*np.mean(data["is_critical"]):.1f}%)')
print(f'DANGER: {np.sum(data["is_danger"]):.0f} ({100*np.mean(data["is_danger"]):.1f}%)')
print(f'ATTENTION: {np.sum(data["is_attention"]):.0f} ({100*np.mean(data["is_attention"]):.1f}%)')
print(f'CLEAR: {np.sum((data["is_critical"]==0) & (data["is_danger"]==0) & (data["is_attention"]==0)):.0f}')

print(f'\nDistance min XY: {np.min(data["min_dist_xy"]):.2f}m')
print(f'Distance min XY médiane: {np.median(data["min_dist_xy"]):.2f}m')
print(f'Distance min XY moyenne: {np.mean(data["min_dist_xy"]):.2f}m')

print(f'\nVitesse vx: min={np.min(data["vx"]):.3f}, max={np.max(data["vx"]):.3f}')
print(f'Vitesse vy: min={np.min(data["vy"]):.3f}, max={np.max(data["vy"]):.3f}')
print(f'Frames en recul (vy>0): {np.sum(data["vy"] > 0):.0f}')

print(f'\nBypass actif: {np.sum(data["in_bypass"]):.0f} frames ({100*np.mean(data["in_bypass"]):.1f}%)')

print(f'\nProgression Y: {data["y"][0]:.1f} → {data["y"][-1]:.1f} (delta: {data["y"][-1]-data["y"][0]:.1f}m)')
print(f'Distance parcourue: {np.sum(np.sqrt(np.diff(data["x"])**2 + np.diff(data["y"])**2)):.1f}m')

# Détecter oscillations
vy_changes = np.diff(np.sign(data["vy"]))
oscillations = np.sum(np.abs(vy_changes) > 0)
print(f'\nChangements de direction Y: {oscillations}')

# Vitesse moyenne par zone
print('\n=== VITESSE PAR ZONE ===')
crit_mask = data["is_critical"] == 1
dang_mask = data["is_danger"] == 1
att_mask = data["is_attention"] == 1
if np.any(crit_mask):
    print(f'CRITICAL - vy moyen: {np.mean(data["vy"][crit_mask]):.3f} m/s')
if np.any(dang_mask):
    print(f'DANGER - vy moyen: {np.mean(data["vy"][dang_mask]):.3f} m/s')
if np.any(att_mask):
    print(f'ATTENTION - vy moyen: {np.mean(data["vy"][att_mask]):.3f} m/s')
