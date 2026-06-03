import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import RecurrentPPO 
from stable_baselines3.common.callbacks import CheckpointCallback

# --- KONFIGURACJA ---
# Zmieniamy na "scratch", bo zmieniliśmy całą logikę środowiska i rozmiar wejścia!
MODE = "scratch" 
SAVE_PATH = "satellite_orbit_maintenance_v1"
LOG_DIR = "./logs_orbit/"

class OrbitMaintenanceEnv(gym.Env):
    def __init__(self):
        super(OrbitMaintenanceEnv, self).__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        # POPRAWKA: Rozmiar to 27 (3 pozycje + 3 prędkości + 21 z debris)
        # To musi pasować idealnie do tego co zwraca _get_obs()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32)
        
        self.max_steps = 200
        self.num_debris = 15
        self.safety_radius = 6.0 
        self.max_delta_v_per_step = 0.5 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        # Satelita startuje z błędem pozycji (np. jest "wyrzucony" z orbity)
        self.sat_pos = np.array([0.0, self.np_random.uniform(-50, 50), self.np_random.uniform(-50, 50)], dtype=np.float32)
        self.sat_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        # Śmieci - jako przeszkody na drodze powrotnej
        self.debris_positions = self.np_random.uniform(-50.0, 50.0, size=(self.num_debris, 3)).astype(np.float32)
        self.debris_velocities = self.np_random.uniform(-0.3, 0.3, size=(self.num_debris, 3)).astype(np.float32)
        
        return self._get_obs(), {}
        
    def _get_obs(self):
        # Agent widzi swoje położenie i prędkość oraz najbliższe śmieci
        debris_rel = [d - self.sat_pos for d in self.debris_positions]
        # Sortowanie według odległości
        distances = [np.linalg.norm(d) for d in debris_rel]
        closest_indices = np.argsort(distances)[:7]
        closest_debris = [debris_rel[i] for i in closest_indices]
        
        # Obliczenia: 
        # self.sat_pos (3) + self.sat_vel (3) + 7 śmieci * 3 dane = 3 + 3 + 21 = 27
        return np.concatenate([self.sat_pos, self.sat_vel, np.concatenate(closest_debris)]).astype(np.float32)
        
    def step(self, action):
        self.current_step += 1
        action = np.clip(action, -self.max_delta_v_per_step, self.max_delta_v_per_step)
        
        # Ruch śmieci
        self.debris_positions += self.debris_velocities
        
        # Dynamika satelity
        self.sat_vel += action * 1.5
        self.sat_pos += self.sat_vel * 1.0
        
        # NAGRODA ZA TRAJEKTORIĘ (Cross-Track Error)
        error_y = self.sat_pos[1]
        error_z = self.sat_pos[2]
        dist_from_orbit = np.sqrt(error_y**2 + error_z**2)
        
        reward = -dist_from_orbit * 0.1  # Kara za bycie poza ścieżką
        reward -= 0.1 # Kara za czas
        reward -= np.linalg.norm(action) * 0.5 # Kara za zużycie paliwa
        
        terminated = False
        
        # Kara za kolizję ze śmieciami
        for d in self.debris_positions:
            if np.linalg.norm(d - self.sat_pos) < self.safety_radius:
                terminated = True
                reward -= 500.0
                break
                
        # Kara za "ucieknięcie" za daleko
        if abs(self.sat_pos[1]) > 100 or abs(self.sat_pos[2]) > 100:
            terminated = True
            reward -= 1000.0
            
        truncated = self.current_step >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, {}

# --- GŁÓWNA LOGIKA ---
if __name__ == "__main__":
    os.makedirs(LOG_DIR, exist_ok=True)
    env = OrbitMaintenanceEnv()
    
    # Trenujemy od zera (MODE = "scratch")
    print("🚀 Rozpoczynam trening od zera (nowa architektura 27 wejść)...")
    model = RecurrentPPO("MlpLstmPolicy", env, verbose=1, learning_rate=0.0003, tensorboard_log=LOG_DIR)
    
    model.learn(total_timesteps=500000)
    model.save(SAVE_PATH)
    print(f"✅ Zapisano model w: {SAVE_PATH}")