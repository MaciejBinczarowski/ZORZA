import os
import matplotlib.pyplot as plt
import numpy as np
from sb3_contrib import RecurrentPPO
from env2 import SatelliteDockingEnv

# --- KONFIGURACJA ---
STEP_LIMIT = 60  # Tylko loty krótsze niż 150 kroków zostaną zwizualizowane

# --- FUNKCJE GRAFICZNE ---
def plot_visualization(trajectory, debris_positions, target_pos, steps, velocities, distances, status):
    """Rysuje kompletny dashboard: 3D + 2D wykresy"""
    # 1. Wykres 3D
    fig = plt.figure(figsize=(15, 6))
    ax = fig.add_subplot(121, projection='3d')
    ax.scatter(debris_positions[:, 0], debris_positions[:, 1], debris_positions[:, 2], c='red', marker='x', s=20)
    ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], c='blue', linewidth=2)
    ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2], c='green', s=100, label='Start')
    ax.scatter(target_pos[0], target_pos[1], target_pos[2], c='gold', s=150, marker='*', label='Stacja')
    ax.set_title(f"Trajektoria 3D ({status})")
    ax.legend()

    # 2. Wykres 2D
    ax2 = fig.add_subplot(122)
    ax2.plot(steps, velocities, color='tab:red', label='Prędkość [m/s]')
    ax2.set_ylabel('Prędkość')
    ax2_twin = ax2.twinx()
    ax2_twin.plot(steps, distances, color='tab:blue', linestyle='--', label='Dystans [m]')
    ax2_twin.set_ylabel('Dystans')
    ax2.set_title("Dynamika lotu")
    plt.tight_layout()
    plt.show()

# --- FUNKCJA REJESTRUJĄCA EPIZOD ---
def run_episode(model, env):
    obs, info = env.reset()
    done = False
    lstm_states = None
    episode_start = np.array([True])
    
    trajectory, velocities, distances, steps = [], [], [], []
    step_count = 0
    
    while not done:
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_start, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        trajectory.append(env.sat_pos.copy())
        velocities.append(np.linalg.norm(env.sat_vel))
        distances.append(np.linalg.norm(env.target_pos - env.sat_pos))
        steps.append(step_count)
        
        episode_start = np.array([False])
        done = terminated or truncated
        step_count += 1
        
    status = "SUKCES" if (terminated and reward > 500) else ("KOLIZJA" if terminated else "TIMEOUT")
    return {
        "trajectory": np.array(trajectory),
        "velocities": velocities,
        "distances": distances,
        "steps": steps,
        "status": status,
        "final_dist": distances[-1],
        "step_count": step_count,
        "debris": env.debris_positions,
        "target": env.target_pos
    }

# --- GŁÓWNY AUDYT ---
model = RecurrentPPO.load("satellite_docking_recurrent_ppo_v2_final")
env = SatelliteDockingEnv()

visualized = False # Flaga, żeby narysować tylko raz

for i in range(20):
    data = run_episode(model, env)
    
    # Warunek: Sukces + szybki lot (poniżej limitu)
    if not visualized and data['status'] == "SUKCES" and data['step_count'] < STEP_LIMIT:
        print(f"✅ Znaleziono optymalny lot (Epizod {i+1})! Rysuję wykres...")
        plot_visualization(data['trajectory'], data['debris'], data['target'], data['steps'], data['velocities'], data['distances'], data['status'])
        visualized = True
        
    print(f"Epizod {i+1:02d} | Status: {data['status']:<10} | Kroki: {data['step_count']}")

if not visualized:
    print("\n⚠️ Nie znaleziono udanego lotu spełniającego limit kroków.")