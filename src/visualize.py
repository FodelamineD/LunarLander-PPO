import gymnasium as gym
from stable_baselines3 import PPO
import os

# Nom du fichier (sans le .zip)
FILENAME = "ppo_lunar_expert"

def enjoy():
    # 1. LOGIQUE DE RECHERCHE INTELLIGENTE
    # On cherche le fichier à 3 endroits possibles pour éviter les erreurs
    possible_paths = [
        f"{FILENAME}.zip",                 # Juste à côté
        f"models/{FILENAME}.zip",          # Dans le dossier models (depuis la racine)
        f"../models/{FILENAME}.zip"        # Dans le dossier models (depuis src/)
    ]

    model_path = None
    for path in possible_paths:
        if os.path.exists(path):
            model_path = path
            break

    # 2. GESTION D'ERREUR (SANS EMOJI)
    if model_path is None:
        print("ERREUR FATALE : Impossible de trouver le fichier modele !")
        print(f"J'ai cherche ici : {possible_paths}")
        print("Verifie que le fichier 'ppo_lunar_expert.zip' est bien dans le dossier 'models'.")
        return

    # On retire l'extension .zip pour le chargement SB3
    clean_path = model_path.replace(".zip", "")
    
    print(f">>> Chargement du modele depuis : {model_path}")
    model = PPO.load(clean_path)

    # 3. LANCEMENT DU JEU
    env = gym.make("LunarLander-v3", render_mode="human")
    
    episodes = 3
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        score = 0
        
        print(f"--- Vol numero {ep + 1} ---")
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            score += reward
            
        print(f"Score final : {score:.2f}")

    env.close()
    print(">>> Fin de la demonstration.")

if __name__ == "__main__":
    enjoy()