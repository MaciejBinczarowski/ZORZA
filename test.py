import numpy as np
from sb3_contrib import RecurrentPPO

# 1. Zaimportuj swoje środowisko (zmień nazwy na swoje!)
# z pliku gdzie masz klase srodowiska, np. env_sat.py importujesz klase SpaceDebrisAvoidanceEnv
from satellite_env import SpaceDebrisAvoidanceEnv 

# 2. Tworzymy czyste środowisko testowe
env = SpaceDebrisAvoidanceEnv()

# 3. Wczytujemy wyuczony model (podaj nazwę pliku BEZ rozszerzenia .zip)
model = RecurrentPPO.load("satellite_docking_recurrent_ppo_final")  # Podmień na swoją nazwę modelu

# 4. Resetujemy kosmos na start misji
obs, info = env.reset()

# --- SPECJALNE PARAMETRY DLA SIECI LSTM ---
lstm_states = None  # Pamięć na początku jest pusta
episode_starts = np.ones((1,), dtype=bool)  # Flaga, że to start epizodu

print("🚀 ROZPOCZYNAMY LOT TESTOWY... 🚀")
done = False
step_counter = 0

while not done:
    step_counter += 1
    
    # Model analizuje sytuację i decyduje o akcji. Aktualizuje też stan pamięci LSTM.
    action, lstm_states = model.predict(
        obs,
        state=lstm_states,
        episode_start=episode_starts,
        deterministic=True  # WYMAGANE: Agent leci na 100% swoich możliwości, bez losowości
    )
    
    # Wykonujemy ruch w środowisku
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    
    # Informujemy sieć w kolejnym kroku, że to już nie jest start epizodu
    episode_starts = np.array([done])
    
    # 5. Wypisujemy w konsoli raport z każdego kroku sekundy lotu
    # (Dopasuj nazwy zmiennych pozycji do swojego kodu, np. env.target_pos)
    print(f"Sekunda: {step_counter} | Odległość do celu w osi X: {env.target_pos[0]:.2f}m | Nagroda za krok: {reward:.2f}")

print("\n🏁 LOT ZAKOŃCZONY! 🏁")
if terminated and env.target_pos[0] <= 5: # Twój warunek sukcesu dolotu
    print("🏆 SUKCES: Satelita bezpiecznie dotarł do celu!")
else:
    print("💥 PORAŻKA: Kolizja lub skończył się czas misji.")