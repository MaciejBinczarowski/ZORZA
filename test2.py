import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time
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
            reward -= 200.0  # Umiarkowana kara, brak zgoda na fikołki
            
        # E. SUKCES: Bezpieczne dokowanie w stacji
        if new_dist < 15.0:
            terminated = True
            reward += 1000.0
            # Usunięto print z wnętrza step(), skrypt testowy obsłuży to ładniej
            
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

# --- ZMODYFIKOWANA SEKCJA TESTUJĄCA DLA ROZPOZNANIA STYLU LOTU AGENTA ---
if __name__ == "__main__":
    # 1. Inicjalizacja środowiska bazowego (bez wymuszania render_mode)
    env = SatelliteDockingEnv()
    
    # 2. Nazwa pliku z zapisanym modelem (podaj dokładnie taką, jak zapisało na dysku)
    MODEL_PATH = "satellite_docking_recurrent_ppo_final" 
    
    if not os.path.exists(MODEL_PATH + ".zip"):
        print(f"[BŁĄD] Nie znaleziono pliku {MODEL_PATH}.zip! Upewnij się, że plik modelu znajduje się w tym folderze.")
        exit()
        
    print(f"⏳ Ładowanie zaoszczędzonego modelu z: {MODEL_PATH}.zip...")
    model = RecurrentPPO.load(MODEL_PATH, env=env)
    print("✅ Model załadowany pomyślnie!")
    
    # 3. Pętla ewaluacyjna (20 epizodów, aby zebrać dobre dane statystyczne)
    NUM_EPISODES = 200
    print(f"\n🚀 Uruchamiam test symulacji konsolowej ({NUM_EPISODES} prób w trybie deterministycznym)...")
    
    success_count = 0
    collision_count = 0
    out_of_bounds_count = 0
    timeout_count = 0
    
    all_ep_steps = []
    all_ep_rewards = []

    for episode in range(NUM_EPISODES):
        obs, info = env.reset()
        done = False
        score = 0
        steps = 0
        
        # Pamięć ukryta dla sieci LSTM
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        
        while not done:
            # deterministic=True odcina losowość, testujemy wyuczoną rutynę
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_starts,
                deterministic=True
            )
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_starts = np.zeros((1,), dtype=bool)
            
            score += reward
            steps += 1
            
        # Analiza wyniku epizodu po jego zakończeniu
        dist_to_target = np.linalg.norm(env.target_pos - env.sat_pos)
        
        status = "Nieznany"
        if dist_to_target < 15.0:
            status = "🏆 SUKCES (Dokowanie)"
            success_count += 1
        elif abs(env.sat_pos[1]) > 80.0 or abs(env.sat_pos[2]) > 80.0:
            status = "🌌 UCIECZKA W KOSMOS (Wypadnięcie z korytarza)"
            out_of_bounds_count += 1
        elif steps >= env.max_steps:
            status = "⏱️ TIMEOUT (Zabrakło czasu)"
            timeout_count += 1
        else:
            status = "💥 KATASTROFA (Kolizja ze śmieciem)"
            collision_count += 1
            
        all_ep_steps.append(steps)
        all_ep_rewards.append(score)
        
        print(f"Epizod {episode+1:02d} | Status: {status:<45} | Kroki: {steps:<3} | Nagroda: {score:.1f}")
        
    # 4. Wyświetlenie końcowego raportu statystycznego dla sprawozdania
    print("\n========================================================")
    print("📊 PODSUMOWANIE STATYSTYCZNE AGENTA (DO SPRAWOZDANIA)")
    print("========================================================")
    print(f"Skuteczność dokowania (Accuracy): {success_count / NUM_EPISODES * 100:.1%}")
    print(f"Współczynnik kolizji (Failure Rate): {collision_count / NUM_EPISODES * 100:.1%}")
    print(f"Wypadnięcia z korytarza dolotowego: {out_of_bounds_count / NUM_EPISODES * 100:.1%}")
    print(f"Niedolot (brak czasu): {timeout_count / NUM_EPISODES * 100:.1%}")
    print(f"Średnia długość lotu: {np.mean(all_ep_steps):.1f} kroków")
    print(f"Średnia nagroda za epizod: {np.mean(all_ep_rewards):.1f} pkt")
    print("========================================================")