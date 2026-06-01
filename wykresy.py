import numpy as np
import matplotlib.pyplot as plt
# from src.utils import set_bounds # jeśli używasz, jeśli nie - ignoruj

# 1. Ładowanie zapisanych danych
x = np.load("sukces_sat_x.npy")
y = np.load("sukces_sat_y.npy")
z = np.load("sukces_sat_z.npy")
debris = np.load("smieci_pos.npy")
target = np.load("cel_pos.npy")

# 2. Tworzenie wykresu 3D
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Rysowanie trajektorii lotu satelity (Linia ciągła)
ax.plot(x, y, z, label='Trajektoria satelity (Autopilot PPO)', color='royalblue', linewidth=3, marker='o', markersize=4)

# Rysowanie punktu startowego (0,0,0)
ax.scatter(0, 0, 0, color='green', s=150, label='Start (0,0,0)', marker='^')

# Rysowanie stacji dokującej (Cel)
ax.scatter(target[0], target[1], target[2], color='gold', s=200, label='Stacja Dokująca (Cel)', marker='*')

# Rysowanie 15 śmieci kosmicznych (Czerwone punkty)
ax.scatter(debris[:, 0], debris[:, 1], debris[:, 2], color='crimson', s=60, label='Śmieci kosmiczne (Przeszkody)', alpha=0.7)

# 3. Dekoracja wykresu
ax.set_title("Wizualizacja 3D udanej trajektorii dolotowej satelity", fontsize=14, fontweight='bold')
ax.set_xlabel("Oś X - Dystans dolotu [m]", fontsize=11)
ax.set_ylabel("Oś Y - Odchylenie boczne [m]", fontsize=11)
ax.set_zlabel("Oś Z - Odchylenie pionowe [m]", fontsize=11)

# Ustawienie limitów przestrzeni (zgodnie z ograniczeniami środowiska)
ax.set_ylim(-80, 80)
ax.set_zlim(-80, 80)

ax.legend(loc='upper left')
ax.grid(True, linestyle='--')

# Zapisanie wykresu do pliku PNG, który wkleisz do sprawozdania
plt.savefig("wykres_sukcesu_3d.png", dpi=300, bbox_inches='tight')
print("📸 Wykres został zapisany jako 'wykres_sukcesu_3d.png'!")
plt.show()