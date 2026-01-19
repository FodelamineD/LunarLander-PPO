# 🚀 Deep Reinforcement Learning : Mastering LunarLander-v3

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Library](https://img.shields.io/badge/Stable_Baselines3-PPO-brightgreen)
![Environment](https://img.shields.io/badge/Gymnasium-LunarLander_v3-red)

## 📋 Présentation
Ce projet implémente un agent d'Intelligence Artificielle capable d'atterrir de manière autonome sur la Lune.
Contrairement aux approches classiques, cet agent apprend par **Renforcement (Reinforcement Learning)** sans aucune règle physique préprogrammée.

J'ai utilisé l'algorithme **PPO (Proximal Policy Optimization)** pour sa stabilité et sa capacité à converger vers une solution optimale dans des environnements continus et discrets.

## 🧠 Architecture Technique
- **Algorithme** : PPO (Proximal Policy Optimization)
- **Framework** : Stable-Baselines3 & PyTorch
- **Environnement** : Gymnasium `LunarLander-v3`
- **Architecture** : MLP (Multi-Layer Perceptron) avec Vectorisation (4 environnements parallèles)

## 📊 Résultats & Performance
- **Score Moyen** : > 150 (Considéré comme "Résolu")
- **Comportement** : L'agent a appris à maîtriser la poussée vectorielle et le "Suicide Burn" (freinage tardif) pour économiser le carburant.
- **Temps d'entraînement** : 300 000 Timesteps (~15 min sur CPU).

## 🛠️ Installation & Utilisation

1. **Cloner le projet**
```bash
git clone https://github.com/FodelamineD/LunarLander-PPO.git
cd LunarLander-PPO