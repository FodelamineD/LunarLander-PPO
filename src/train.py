import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import os

# Création des dossiers si nécessaire
model_dir = "models"
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

def train():
    print(">>> Initialisation de l'entrainement PPO...")
    
    # 4 environnements en parallèle
    env = make_vec_env("LunarLander-v3", n_envs=4)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        tensorboard_log="./logs_tensorboard/" ,
        n_steps=1024,
        batch_size=64,
        n_epochs=4,
        gamma=0.999,
        gae_lambda=0.98,
        ent_coef=0.01,
        vf_coef=0.5
        
    )

    print(">>> Lancement (300k steps)...")
    model.learn(total_timesteps=300000)

    # Sauvegarde dans le dossier models
    save_path = os.path.join(model_dir, "ppo_lunar_expert")
    model.save(save_path)
    print(f">>> Modele sauvegarde ici : {save_path}")

if __name__ == "__main__":
    train()