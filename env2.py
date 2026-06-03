import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from sb3_contrib import RecurrentPPO 
from stable_baselines3.common.callbacks import CheckpointCallback

class SatelliteDockingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    
    def __init__(self):
        super(SatelliteDockingEnv, self).__init__()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32)
        self.max_steps = 200
        self.num_debris = 15
        self.closest_debris_count = 7
        self.safety_radius = 6.0 
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.sat_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.sat_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        # [ZMIANA 1: CURRICULUM LEARNING] 
        # Losujemy dystans startowy, aby model nauczył się parkować z każdej odległości
        dist_start = np.random.uniform(100.0, 600.0)
        self.target_pos = np.array([dist_start, 0.0, 0.0], dtype=np.float32)
        
        self.debris_positions = []
        for _ in range(self.num_debris):
            x = self.np_random.uniform(50.0, 550.0)
            y = self.np_random.uniform(-40.0, 40.0)
            z = self.np_random.uniform(-40.0, 40.0)
            self.debris_positions.append(np.array([x, y, z], dtype=np.float32))
        self.debris_positions = np.array(self.debris_positions, dtype=np.float32)
        
        return self._get_obs(), {}
        
    def _get_obs(self):
        target_rel = self.target_pos - self.sat_pos
        debris_rel_list = [d_pos - self.sat_pos for d_pos in self.debris_positions]
        distances = [np.linalg.norm(rel) for rel in debris_rel_list]
        sorted_indices = np.argsort(distances)
        closest_obs = [debris_rel_list[idx] for idx in sorted_indices[:self.closest_debris_count]]
        return np.concatenate([target_rel, np.concatenate(closest_obs)]).astype(np.float32)
        
    def step(self, action):
        self.current_step += 1
        old_dist = np.linalg.norm(self.target_pos - self.sat_pos)
        self.sat_vel += action * 1.5
        speed = np.linalg.norm(self.sat_vel)
        if speed > 15.0: self.sat_vel = (self.sat_vel / speed) * 15.0
        self.sat_pos += self.sat_vel * 1.0
        new_dist = np.linalg.norm(self.target_pos - self.sat_pos)
        
        reward = 0.0
        terminated = False
        truncated = False
        
        reward += (old_dist - new_dist) * 2.0 
        reward -= 0.05 * np.sum(np.square(action))
        reward -= np.linalg.norm(self.sat_pos[1:]) * 0.02 
        
        # [KARA ZA UCIECZKĘ]
        if abs(self.sat_pos[1]) > 80.0 or abs(self.sat_pos[2]) > 80.0:
            terminated = True
            reward -= 2000.0 
            
        if new_dist < 15.0:
            terminated = True
            reward += 1000.0
            print("🏆 SUKCES: Dokowanie!")
            
        for d_pos in self.debris_positions:
            if np.linalg.norm(d_pos - self.sat_pos) < self.safety_radius:
                terminated = True
                reward -= 1000.0
                break
                
        if self.current_step >= self.max_steps: truncated = True
        return self._get_obs(), reward, terminated, truncated, {}

# --- SEKCJA URUCHOMIENIOWA ---
if __name__ == "__main__":
    log_dir = "./logs_v2/"
    os.makedirs(log_dir, exist_ok=True)
    
    # [CHECKPOINTY] - Zapisuje postęp co 50k kroków
    checkpoint_callback = CheckpointCallback(
        save_freq=50000, 
        save_path=log_dir,
        name_prefix='satellite_model'
    )
    
    env = SatelliteDockingEnv()
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        env, 
        verbose=1, 
        tensorboard_log=log_dir,
        learning_rate=0.0003,
        n_steps=128
    )
    
    print("🚀 Nocny trening v2 wystartował (z checkpointami)...")
    model.learn(total_timesteps=2000000, callback=checkpoint_callback)
    model.save("satellite_docking_recurrent_ppo_v2_final")
    print("💾 Trening v2 zakończony!")