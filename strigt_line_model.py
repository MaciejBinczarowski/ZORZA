import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from stable_baselines3 import PPO
import numpy as np

# Importujemy Twoje oryginalne środowisko
from satellite_env import SpaceDebrisAvoidanceEnv  

# ==============================================================================
# 🛠️ ŚRODOWISKO Z ABSOLUTNIE NIERUCHOMĄ PRZESZKODĄ
# ==============================================================================
class StaticObstacleTestEnv(SpaceDebrisAvoidanceEnv):
    def reset(self, seed=None, options=None):
        # Wywołujemy oryginalny reset
        obs, info = super().reset(seed=seed, options=options)
        
        self.current_step = 0
        self.target_pos = np.array([600.0, 0.0, 0.0], dtype=np.float32)
        self.sat_vel = np.array([15.0, 0.0, 0.0], dtype=np.float32)
        
        # 1. Resztę śmieci (14 sztuk) wyrzucamy daleko w kosmos
        self.debris_pos = np.ones((self.num_total_debris, 3), dtype=np.float32) * 5000.0
        self.debris_vel = np.zeros((self.num_total_debris, 3), dtype=np.float32)
        self.debris_sizes = np.ones((self.num_total_debris, 3), dtype=np.float32) * 2.0
        
        # 2. Blokujemy śmieć nr 0 idealnie na 300. metrze osi X
        self.debris_pos[0] = np.array([300.0, 0.0, 0.0], dtype=np.float32)
        
        # Klucz: -15 m/s sprawia, że w układzie globalnym ten obiekt zamarza w miejscu!
        self.debris_vel[0] = np.array([-15.0, 0.0, 0.0], dtype=np.float32) 
        
        self.prev_dist_to_target = np.linalg.norm(self.target_pos)
        return self._get_obs(), {}

# ==============================================================================
# 🎮 URUCHOMIENIE TESTU ZDERZENIOWEGO
# ==============================================================================

env = StaticObstacleTestEnv()
MODEL_NAME = "satellite_lstm_pilot"

try:
    model = PPO.load(MODEL_NAME)
    print(f"✅ Model '{MODEL_NAME}' załadowany. Rozpoczynam test nieruchomej przeszkody...")
except FileNotFoundError:
    print(f"❌ BŁĄD: Nie znaleziono pliku '{MODEL_NAME}.zip'!")
    exit()

obs, info = env.reset()
sat_x, sat_y, sat_z = [], [], []
debris_x, debris_y, debris_z = [], [], []

done = False
while not done:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    
    # Rekonstrukcja pozycji globalnej satelity
    global_sat_pos = np.array([600.0, 0.0, 0.0], dtype=np.float32) - env.target_pos
    sat_x.append(global_sat_pos[0])
    sat_y.append(global_sat_pos[1])
    sat_z.append(global_sat_pos[2])
    
    # Rekonstrukcja pozycji globalnej śmiecia
    global_deb_pos = global_sat_pos + env.debris_pos[0]
    debris_x.append(global_deb_pos[0])
    debris_y.append(global_deb_pos[1])
    debris_z.append(global_deb_pos[2])

# ==============================================================================
# 📊 WYKRES 3D
# ==============================================================================
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Satelita (ruchomy)
ax.plot(sat_x, sat_y, sat_z, label='Trajektoria satelity', color='blue', linewidth=3)

# Śmieć (Nieruchomy punkt w przestrzeni globalnej)
ax.scatter(debris_x[0], debris_y[0], debris_z[0], color='red', s=120, edgecolors='black', label='Nieruchomy śmieć (300, 0, 0)', zorder=5)

# Punkty kluczowe
ax.scatter(0, 0, 0, color='green', s=150, label='Start satelity (0,0,0)')
ax.scatter(600, 0, 0, color='gold', s=200, marker='*', label='Stacja docelowa (600,0,0)')

ax.set_xlabel('Oś X (Kierunek lotu) [m]')
ax.set_ylabel('Oś Y (Odchylenie boczne) [m]')
ax.set_zlabel('Oś Z (Odchylenie pionowe) [m]')
ax.set_title('Test: Omijanie całkowicie nieruchomej przeszkody', fontsize=12, fontweight='bold')

ax.set_xlim(-50, 650)
ax.set_ylim(-20, 20)
ax.set_zlim(-20, 20)

ax.legend(loc='upper left')
ax.view_init(elev=20, azim=-60)
plt.tight_layout()
plt.show()