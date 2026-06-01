import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from stable_baselines3 import PPO
import numpy as np

# Jeśli środowisko masz w osobnym pliku, odkomentuj poniższą linię:
# from nazwa_twojego_pliku_z_env import SpaceDebrisAvoidanceEnv
from satellite_env import SpaceDebrisAvoidanceEnv  # Podmień na swoją klasę środowiska
# 1. Inicjalizacja Twojego środowiska
env = SpaceDebrisAvoidanceEnv()

# 2. ŚCIEŻKA DO MODELU
# UWAGA: Sprawdź w folderze dokładną nazwę pliku. Jeśli zapisałeś go ze znacznikiem czasu, 
# wpisz pełną nazwę (Stable-Baselines3 automatycznie wie, że chodzi o .zip).
MODEL_NAME = "satellite_docking_recurrent_ppo_final"  # Podmień na swoją nazwę modelu (bez .zip)

try:
    model = PPO.load(MODEL_NAME)
    print(f"✅ Pomyślnie załadowano model: {MODEL_NAME}")
except FileNotFoundError:
    print(f"❌ BŁĄD: Nie znaleziono pliku '{MODEL_NAME}.zip' w tym folderze!")
    print("👉 Upewnij się, że plik znajduje się w: ~/Desktop/studia/semetr-8/uczenie-maszynowe")
    exit()

# 3. Reset środowiska i przygotowanie list na współrzędne
obs, info = env.reset()
x_history, y_history, z_history = [], [], []

# Pobieramy pozycje śmieci kosmicznych na samym początku epizodu.
# Skoro na starcie satelita jest w (0,0,0), ich pozycje startowe są równe pozycjom globalnym.
debris_positions = env.debris_pos.copy()

# 4. Epizod testowy (deterministic=True wyłącza losowość akcji)
done = False
while not done:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    
    # REKONSTRUKCJA POZYCJI GLOBALNEJ SATELITY:
    # W Twoim środowisku: self.target_pos -= self.sat_vel * self.dt (startuje z [600, 0, 0])
    # Zatem pozycja satelity w układzie globalnym to: [600, 0, 0] - aktualna pozycja celu
    global_sat_pos = np.array([600.0, 0.0, 0.0], dtype=np.float32) - env.target_pos
    
    x_history.append(global_sat_pos[0])
    y_history.append(global_sat_pos[1])
    z_history.append(global_sat_pos[2])

# 5. Rysowanie interaktywnego wykresu 3D
fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

# Rysujemy trajektorię lotu satelity
ax.plot(x_history, y_history, z_history, label='Trajektoria satelity (Autopilot)', color='blue', linewidth=2.5)

# Zaznaczamy punkt STARTU i METĘ (Stację)
ax.scatter(0, 0, 0, color='green', s=150, label='Start satelity (0, 0, 0)', marker='o')
ax.scatter(600, 0, 0, color='red', s=200, label='Stacja dokująca (600, 0, 0)', marker='*')

# Rysujemy przeszkody (śmieci kosmiczne) w przestrzeni
for i in range(len(debris_positions)):
    ax.scatter(debris_positions[i, 0], debris_positions[i, 1], debris_positions[i, 2], 
               color='grey', alpha=0.5, s=60, edgecolors='black')
# Sztuczny punkt tylko po to, żeby dodać ładną ikonę "Śmieci" do legendy
ax.scatter([], [], [], color='grey', label='Śmieci kosmiczne (Przeszkody)')

# Opisy osi i konfiguracja widoku
ax.set_xlabel('Oś X (Kierunek lotu do stacji) [m]')
ax.set_ylabel('Oś Y (Odchylenie boczne) [m]')
ax.set_zlabel('Oś Z (Odchylenie pionowe) [m]')
ax.set_title('Wizualizacja 3D: Trajektoria satelity po 2M kroków treningu', fontsize=14)
ax.legend(loc='upper left')

# Ustawienie ładnego widoku startowego kamery
ax.view_init(elev=20, azim=-60)

plt.show()