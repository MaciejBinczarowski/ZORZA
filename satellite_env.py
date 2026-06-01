import gymnasium as gym
from gymnasium import spaces
import numpy as np

class SpaceDebrisAvoidanceEnv(gym.Env):
    """
    Środowisko Gymnasium do unikania śmieci kosmicznych w 3D.
    Satelita znajduje się zawsze w punkcie (0,0,0).
    """
    def __init__(self, num_debris_tracked=3, max_steps=200):
        super().__init__()
        
        self.num_debris_tracked = num_debris_tracked # Top N najbliższych śmieci, które widzi AI
        self.max_steps = max_steps
        self.dt = 1.0 # Czas trwania jednego kroku (w sekundach)
        
        # --- OGRANICZENIA RUCHU (Delta V) ---
        self.max_dv = 2.0 # Maksymalna zmiana prędkości [m/s] na krok w jednej osi
        # Akcja: [dv_x, dv_y, dv_z]
        self.action_space = spaces.Box(
            low=-self.max_dv, high=self.max_dv, shape=(3,), dtype=np.float32
        )
        
        # --- WEKTOR OBSERWACJI (Stan dla AI) ---
        # 3 wartości: Względna pozycja celu (X, Y, Z)
        # N * 7 wartości: Dla każdego z N śmieci: [X, Y, Z, Szerokość, Wysokość, Głębokość, Flaga_Widoczności]
        obs_dim = 3 + self.num_debris_tracked * 7
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # --- GEOMETRIA SATELITY (Prostopadłościan) ---
        self.sat_w, self.sat_h, self.sat_d = 2.0, 2.0, 2.0 # Wymiary satelity
        
        # --- SENSORY (Pole widzenia kamery) ---
        # Kamera patrzy w osi +X. Kąt widzenia to stożek 60 stopni (30 stopni od osi X)
        self.fov_angle_rad = np.radians(30.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Cel (np. stacja kosmiczna) znajduje się daleko z przodu
        self.target_pos = np.array([600.0, 0.0, 0.0], dtype=np.float32)
        
        # Początkowa prędkość satelity w przestrzeni kosmicznej (nominalna w osi X)
        self.sat_vel = np.array([15.0, 0.0, 0.0], dtype=np.float32)
        
        # Generowanie śmieci kosmicznych (w przestrzeni przed satelitą)
        self.num_total_debris = 15
        self.debris_pos = self.np_random.uniform(low=[50, -40, -40], high=[550, 40, 40], size=(self.num_total_debris, 3)).astype(np.float32)
        
        # Prędkość śmieci (lecą z naprzeciwka, czyli ujemny X w układzie globalnym)
        self.debris_vel = self.np_random.uniform(low=[-5, -1, -1], high=[0, 1, 1], size=(self.num_total_debris, 3)).astype(np.float32)
        
        # Losowe wymiary prostopadłościanów śmieci [Szerokość, Wysokość, Głębokość]
        self.debris_sizes = self.np_random.uniform(low=1.0, high=5.0, size=(self.num_total_debris, 3)).astype(np.float32)
        
        self.prev_dist_to_target = np.linalg.norm(self.target_pos)
        
        return self._get_obs(), {}

    def _get_obs(self):
        # 1. Oblicz odległości do wszystkich śmieci, aby wybrać te najbliższe
        distances = np.linalg.norm(self.debris_pos, axis=1)
        nearest_indices = np.argsort(distances)[:self.num_debris_tracked]
        
        debris_obs = []
        for idx in nearest_indices:
            pos = self.debris_pos[idx]
            size = self.debris_sizes[idx]
            
            # 2. Sprawdzenie pola widzenia (Stożek wzdłuż osi +X)
            dist = np.linalg.norm(pos)
            if dist > 0 and pos[0] > 0:
                cos_theta = pos[0] / dist
                angle = np.arccos(np.clip(cos_theta, -1.0, 1.0))
                is_visible = 1.0 if angle <= self.fov_angle_rad else 0.0
            else:
                is_visible = 0.0
            
            # 3. CZĘŚCIOWA OBSERWOWALNOŚĆ (Maskowanie danych dla LSTM)
            if is_visible == 1.0:
                # Widzimy śmieć – podajemy realne współrzędne i flagę 1
                debris_obs.extend([pos[0], pos[1], pos[2], size[0], size[1], size[2], 1.0])
            else:
                # Śmieć jest poza polem widzenia – PODAJEMY ZERA. 
                # Model musi użyć pamięci LSTM, żeby pamiętać, gdzie ten śmieć był!
                debris_obs.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                
        # Łączymy pozycję celu oraz informacje o najbliższych śmieciach
        obs = np.concatenate([self.target_pos, np.array(debris_obs, dtype=np.float32)])
        return obs

    def step(self, action):
        self.current_step += 1
        
        # Ograniczenie i aplikacja Delta V do satelity
        dv = np.clip(action, -self.max_dv, self.max_dv)
        self.sat_vel += dv
        
        # --- ZABEZPIECZENIE PRZED LAWINOWYM PRZYSPIESZANIEM ---
        # Ograniczamy prędkość bezwzględną satelity, aby zapobiec ucieczce w głęboki kosmos
        self.sat_vel[0] = np.clip(self.sat_vel[0], 5.0, 25.0)    # Oś X (nominalnie 15 m/s)
        self.sat_vel[1] = np.clip(self.sat_vel[1], -10.0, 10.0)  # Oś Y (uniki boczne)
        self.sat_vel[2] = np.clip(self.sat_vel[2], -10.0, 10.0)  # Oś Z (uniki góra/dół)
        
        # --- FIZYKA W UKŁADZIE WZGLĘDNYM (Satelita stoi w 0,0,0) ---
        # Skoro satelita zmienił prędkość o `dv`, to z jego perspektywy 
        # wszystkie obiekty zmieniają prędkość o `-dv`
        self.debris_vel -= dv
        
        # Aktualizacja pozycji na podstawie prędkości względnych
        self.debris_pos += self.debris_vel * self.dt
        self.target_pos -= self.sat_vel * self.dt # Cel przybliża się z prędkością satelity
        
        # --- DETEKCJA KOLIZJI AABB (Prostopadłościany) ---
        collided = False
        sat_x_min, sat_x_max = -self.sat_w/2, self.sat_w/2
        sat_y_min, sat_y_max = -self.sat_h/2, self.sat_h/2
        sat_z_min, sat_z_max = -self.sat_d/2, self.sat_d/2
        
        for i in range(self.num_total_debris):
            dx, dy, dz = self.debris_pos[i]
            dw, dh, dd = self.debris_sizes[i]
            
            deb_x_min, deb_x_max = dx - dw/2, dx + dw/2
            deb_y_min, deb_y_max = dy - dh/2, dy + dh/2
            deb_z_min, deb_z_max = dz - dd/2, dz + dd/2
            
            col_x = (sat_x_min <= deb_x_max) and (sat_x_max >= deb_x_min)
            col_y = (sat_y_min <= deb_y_max) and (sat_y_max >= deb_y_min)
            col_z = (sat_z_min <= deb_z_max) and (sat_z_max >= deb_z_min)
            
            if col_x and col_y and col_z:
                collided = True
                break
                
        # --- NAGRODY I ZAKOŃCZENIE KROKU (KORYTARZ I TRAJEKTORIA) ---
        dist_to_target = np.linalg.norm(self.target_pos)
        
        terminated = False
        truncated = False
        reward = -0.1  # Kara bazowa za upływ czasu
        
        # 1. KOTWICA PRĘDKOŚCI NOMINALNEJ (Oś X)
        nominal_speed_x = 15.0
        speed_deviation = abs(self.sat_vel[0] - nominal_speed_x)
        reward -= speed_deviation * 0.05  # Zmniejszono mnożnik z 0.4 na 0.05 (stabilizacja straty)
        
        # 2. POWRÓT NA TRAJEKTORIĘ (Oś Y i Z)
        # Każda wartość różna od zera oznacza dewiację z optymalnej osi dolotu
        lateral_deviation = np.linalg.norm(self.target_pos[1:])
        reward -= lateral_deviation * 0.02  # Zmniejszono mnożnik z 0.3 na 0.02 (elastyczna smycz)
        
        # 3. NAGRODA ZA POSTĘP GEOMETRYCZNY (Zmniejszony wpływ, by nie prowokować pędu)
        reward += (self.prev_dist_to_target - dist_to_target) * 0.1
        self.prev_dist_to_target = dist_to_target
        
        # 4. WARUNKI ZAKOŃCZENIA MISJI
        if collided:
            reward = -1000.0  # Kara za zderzenie
            terminated = True
            
        elif dist_to_target < 15.0:
            # Sukces przyznajemy tylko, jeśli satelita doleciał i nie leci jak szalony
            current_speed = np.linalg.norm(self.sat_vel)
            if current_speed < 18.0:  # Dajemy małą tolerancję wokół naszych 15 m/s
                reward = 1000.0
                print("🏆 SUKCES: Dokowanie z zachowaniem bezpiecznej trajektorii i prędkości!")
            else:
                reward = -500.0  # Kara za przestrzelenie stacji z brawurą
                print("💥 PORAŻKA: Satelita przeleciał obok stacji za szybko!")
            terminated = True
            
        elif self.current_step >= self.max_steps:
            truncated = True
            
        return self._get_obs(), reward, terminated, truncated, {}