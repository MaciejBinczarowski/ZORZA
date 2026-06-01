from sb3_contrib import RecurrentPPO
from satellite_env import SpaceDebrisAvoidanceEnv

# 1. Inicjalizacja Twojego autorskiego środowiska
env = SpaceDebrisAvoidanceEnv(num_debris_tracked=3)

# 2. Stworzenie modelu PPO wyposażonego w warstwę pamięci LSTM (MlpLstmPolicy)
model = RecurrentPPO(
    "MlpLstmPolicy", 
    env, 
    verbose=1,
    learning_rate=3e-4,
    n_steps=128,          # Długość sekwencji, którą analizuje LSTM w jednym epizodzie
    batch_size=64,
    tensorboard_log="./tensorboard_logs/"
)

# 3. Uruchomienie uczenia (np. na 150 tysięcy kroków symulacji)
print("Rozpoczynam uczenie hybrydy LSTM + RL...")
model.learn(total_timesteps=2000000)

# 4. Zapisanie wyszkolonego "mózgu" satelity
model.save("satellite_lstm_pilot2000000")
print("Model zapisany!")