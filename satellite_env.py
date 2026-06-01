import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
# Do obsługi LSTMPolicy używamy rozszerzenia sb3_contrib
from sb3_contrib import RecurrentPPO 

class SatelliteDockingEnv(gym.Env):
    """
    Środowisko 3D dla dokowania satelity z omijaniem 15 śmieci kosmicznych.
    Obserwacja (24 liczby): 3 dla celu + 21 dla 7 najbliższych obiektów.
    """
    metadata = {"render_modes": ["human"]}
    
    def __init__(self):
        super(SatelliteDockingEnv, self).__init__()
        
        # Akcje: Ciąg silników w osiach X, Y, Z (zakres od -1.0 do 1.0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        
        # Obserwacje: Wektor do celu (3) + wektory do 7 najbliższych śmieci (7 * 3 = 21) = 24
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32)
        
        # Konfiguracja symulacji
        self.max_steps = 200
        self.num_debris = 15
        self.closest_debris_count = 7
        self.safety_radius = 6.0  # Promień kolizji ze śmieciem (w metrach)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        
        # Satelita startuje w punkcie (0,0,0) z zerową prędkością
        self.sat_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.sat_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        
        # Cel (stacja) ustawiony na 600 metrach w osi X
        self.target_pos = np.array([600.0, 0.0, 0.0], dtype=np.float32)
        
        # Generowanie 15 śmieci kosmicznych losowo rozproszonych na trasie
        self.debris_positions = []
        for _ in range(self.num_debris):
            x = self.np_random.uniform(50.0, 550.0)
            y = self.np_random.uniform(-40.0, 40.0)
            z = self.np_random.uniform(-40.0, 40.0)
            self.debris_positions.append(np.array([x, y, z], dtype=np.float32))
            
        self.debris_positions = np.array(self.debris_positions, dtype=np.float32)
        
        return self._get_obs(), {}
        
    def _get_obs(self):
        # Relatywna pozycja celu względem satelity
        target_rel = self.target_pos - self.sat_pos
        
        # Obliczanie relatywnych pozycji i odległości do wszystkich 15 śmieci
        debris_rel_list = []
        distances = []
        for d_pos in self.debris_positions:
            rel = d_pos - self.sat_pos
            debris_rel_list.append(rel)
            distances.append(np.linalg.norm(rel))
            
        # Sortowanie indeksów od najbliższego śmiecia do najdalszego
        sorted_indices = np.argsort(distances)
        
        # Wybieramy dokładnie 7 najbliższych obiektów
        closest_obs = []
        for i in range(self.closest_debris_count):
            idx = sorted_indices[i]
            closest_obs.append(debris_rel_list[idx])
            
        # Spłaszczamy listę wektorów śmieci (7 * 3 = 21 liczb)
        closest_obs_flat = np.concatenate(closest_obs)
        
        # Łączymy w jeden wektor obserwacji (3 + 21 = 24 liczby)
        obs = np.concatenate([target_rel, closest_obs_flat]).astype(np.float32)
        return obs
        
    def step(self, action):
        self.current_step += 1
        
        # 1. Obliczamy stary dystans do stacji przed wykonaniem ruchu
        old_dist = np.linalg.norm(self.target_pos - self.sat_pos)
        
        # 2. Fizyka: Akcja modyfikuje prędkość (max zmiana o 1.5 m/s na krok)
        self.sat_vel += action * 1.5
        
        # Ograniczenie prędkości maksymalnej satelity do 15 m/s
        speed = np.linalg.norm(self.sat_vel)
        if speed > 15.0:
            self.sat_vel = (self.sat_vel / speed) * 15.0
            
        # Aktualizacja pozycji (dt = 1 sekunda)
        self.sat_pos += self.sat_vel * 1.0
        
        # 3. Obliczamy nowy dystans po wykonaniu ruchu
        new_dist = np.linalg.norm(self.target_pos - self.sat_pos)
        
        # 4. Kalkulacja Nagrody (Reward Engineering)
        reward = 0.0
        terminated = False
        truncated = False
        
        # A. MARCHEWKA: Nagroda za fizyczny postęp w locie do stacji
        progress = old_dist - new_dist
        reward += progress * 2.0  # Każdy metr bliżej stacji to +2 punkty
        
        # B. KONTROLOWANY BAT: Delikatna kara za zużycie paliwa
        reward -= 0.05 * np.sum(np.square(action))
        
        # C. ZREDUKOWANA KARA: Odchylenie boczne od osi idealnego lotu
        lateral_deviation = np.linalg.norm(self.sat_pos[1:])  # Dystans od osi X (Y i Z)
        reward -= lateral_deviation * 0.02  # Zmniejszone 7.5x w stosunku do poprzedniej wersji
        
        # D. ŚCIANA ŚMIERCI: Natychmiastowy reset, jeśli satelita ucieka w kosmos
        if abs(self.sat_pos[1]) > 80.0 or abs(self.sat_pos[2]) > 80.0:
            terminated = True
            reward -= 200.0  # Umiarkowana kara, brak zgody na fikołki
            
        # E. SUKCES: Bezpieczne dokowanie w stacji
        if new_dist < 15.0:
            terminated = True
            reward += 1000.0
            print("🏆 SUKCES: Dokowanie z zachowaniem bezpiecznej trajektorii i prędkości!")
            
        # F. KATASTROFA: Kolizja z dowolnym z 15 śmieci
        for d_pos in self.debris_positions:
            if np.linalg.norm(d_pos - self.sat_pos) < self.safety_radius:
                terminated = True
                reward -= 1000.0
                break
                
        # G. LIMIT CZASU: Epizod dobiegł końca (200 kroków)
        if self.current_step >= self.max_steps:
            truncated = True
            
        obs = self._get_obs()
        return obs, reward, terminated, truncated, {}

# --- SEKCJA URUCHOMIENIOWA I TRENINGOWA ---
if __name__ == "__main__":
    # Przygotowanie katalogu na logi TensorBoard
    log_dir = "./logs/"
    os.makedirs(log_dir, exist_ok=True)
    
    # Inicjalizacja nowego środowiska
    env = SatelliteDockingEnv()
    
    # Budowa modelu od zera z pamięcią LSTM (MlpLstmPolicy z sb3_contrib)
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        env, 
        verbose=1, 
        tensorboard_log=log_dir,
        learning_rate=0.0003,
        n_steps=128  # Długość sekwencji dopasowana pod LSTM
    )
    
    print("--------------------------------------------------")
    print("🚀 Rozpoczynam nowy, zbalansowany trening (1M kroków)...")
    print("📈 Aby śledzić postępy, wpisz w terminalu: tensorboard --logdir ./logs/")
    print("--------------------------------------------------")
    
    # Uruchomienie uczenia na rekomendowany 1 milion kroków
    model.learn(total_timesteps=1000000)
    
    # Zapisanie ostatecznego agenta
    model.save("satellite_docking_recurrent_ppo_final")
    print("💾 Trening zakończony pomyślnie. Model został zapisany!")