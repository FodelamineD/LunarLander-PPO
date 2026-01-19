import gymnasium as gym
from stable_baselines3 import PPO
import os

def test():
    model_path = os.path.join("models", "ppo_lunar_expert.zip")
    
    if not os.path.exists(model_path):
        print("Erreur : Le modele n'existe pas. Lancez 'python src/train.py' d'abord.")
        return

    print(f">>> Chargement du modele depuis {model_path}...")
    model = PPO.load(model_path)

    env = gym.make("LunarLander-v3", render_mode="human")
    obs, _ = env.reset()
    
    done = False
    truncated = False
    total_reward = 0

    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        total_reward += reward

    print(f">>> Score final : {total_reward:.2f}")
    env.close()

if __name__ == "__main__":
    test()