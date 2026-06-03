import numpy as np
from sb3_contrib import RecurrentPPO
# Zakładamy, że klasa SatelliteDockingEnv jest w tym samym pliku lub zaimportowana
# from twój_plik import SatelliteDockingEnv
from satellite_env import SatelliteDockingEnv

env = SatelliteDockingEnv()
model = RecurrentPPO.load("satellite_docking_recurrent_ppo_v2_final", env=env)

print("⏳ Szukam udanego epizodu do zwizualizowania trajektorii...")

while True:
    obs, info = env.reset()
    done = False
    
    # Listy na zapisanie historii pozycji w tym konkretnym epizodzie
    sat_x, sat_y, sat_z = [env.sat_pos[0]], [env.sat_pos[1]], [env.sat_pos[2]]
    
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    
    while not done:
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_starts = np.zeros((1,), dtype=bool)
        
        # Zapisujemy pozycję satelity w każdym kroku
        sat_x.append(env.sat_pos[0])
        sat_y.append(env.sat_pos[1])
        sat_z.append(env.sat_pos[2])
        
    # Sprawdzamy, czy ten epizod zakończył się sukcesem
    dist_to_target = np.linalg.norm(env.target_pos - env.sat_pos)
    if dist_to_target < 15.:
        print("🎯 Znaleziono sukces! Zapisuję dane trajektorii i pozycje śmieci...")
        
        # Zapisujemy dane do plików tekstowych numpy
        np.save("sukces_sat_x.npy", np.array(sat_x))
        np.save("sukces_sat_y.npy", np.array(sat_y))
        np.save("sukces_sat_z.npy", np.array(sat_z))
        np.save("smieci_pos.npy", env.debris_positions)
        np.save("cel_pos.npy", env.target_pos)
        break