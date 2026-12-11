import os
# os.environ["CUDA_VISIBLE_DEVICES"] = ""

import glob
import gymnasium as gym
# ... reste des imports ...

import glob
import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import wandb


# 1. Prétraitement et création des 3 features de rendement logarithmique
def preprocess_log_returns(df):
    df = df.sort_index()
    df = df.dropna()
    df = df.drop_duplicates()

    # Rendements logarithmiques à 1, 4 et 24 périodes (multipliés par 100 pour faciliter l'apprentissage du MLP)
    df["feature_log_ret_1"] = np.log(df["close"] / df["close"].shift(1)) * 100.0
    df["feature_log_ret_4"] = np.log(df["close"] / df["close"].shift(4)) * 100.0
    df["feature_log_ret_24"] = np.log(df["close"] / df["close"].shift(24)) * 100.0

    # Suppression des 24 premières lignes contenant des NaN générés par shift(24)
    df = df.dropna()
    return df


# Fonction utilitaire pour créer l'environnement avec les contraintes exactes du sujet
def make_trading_env(positions=(0, 0.5, 1)):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir="data/*.pkl",
        preprocess=preprocess_log_returns,
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


# 2. Initialisation de WandB
POSITIONS = [0, 0.5, 1]
TOTAL_TIMESTEPS = 350_000  # ~2 passages complets sur l'ensemble des 9 datasets (~172k pas/passage)

run = wandb.init(
    project="MLLT-Reinforcement-learning-S9-CPE",
    name="ppo-v1-log-returns-discret",
    config={
        "algo": "PPO (MlpPolicy)",
        "features": ["feature_log_ret_1", "feature_log_ret_4", "feature_log_ret_24"],
        "positions": POSITIONS,
        "total_timesteps": TOTAL_TIMESTEPS,
        "portfolio_initial_value": 1_000,
        "trading_fees": 0.1 / 100,
        "borrow_interest_rate": 0.02 / 100 / 24,
    },
)

# 3. Entraînement de l'agent PPO minimal
env_train = make_trading_env(positions=POSITIONS)
model = PPO(
    policy="MlpPolicy",
    env=env_train,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1,
    seed=42,
    device="cpu",
)
model.learn(total_timesteps=TOTAL_TIMESTEPS)
os.makedirs("models", exist_ok=True)
model.save("models/ppo_v1_log_returns")

# 4. Évaluation déterministe sur les 9 datasets (1 épisode = 1 dataset)
env_eval = make_trading_env(positions=POSITIONS)
nb_datasets = len(glob.glob("data/*.pkl"))
resultats_eval = []

for episode in range(1, nb_datasets + 1):
    obs, info = env_eval.reset()
    nom_dataset = env_eval.unwrapped.name
    done = False

    while not done:
        # deterministic=True : l'agent choisit l'action de probabilité maximale
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env_eval.step(int(action))
        done = terminated or truncated

    val_finale = float(env_eval.unwrapped.historical_info["portfolio_valuation", -1])
    rendement_pct = ((val_finale - 1_000) / 1_000) * 100

    resultats_eval.append({
        "dataset": nom_dataset,
        "portfolio_valuation": round(val_finale, 2),
        "portfolio_return (%)": round(rendement_pct, 2),
    })

    wandb.log({
        "eval_episode": episode,
        "eval_portfolio_valuation": val_finale,
        "eval_portfolio_return_pct": rendement_pct,
    })

# 5. Bilan comparatif face à la baseline Buy & Hold (3 194,98 $)
df_eval = pd.DataFrame(resultats_eval)
score_moyen = df_eval["portfolio_valuation"].mean()

run.summary["mean_portfolio_valuation"] = score_moyen
wandb.log({"eval_table": wandb.Table(dataframe=df_eval)})
wandb.finish()

print(df_eval.sort_values(by="portfolio_valuation", ascending=False))
print(f"\nScore moyen PPO v1 : {score_moyen:.2f} $ (Baseline Buy & Hold : 3194.98 $)")