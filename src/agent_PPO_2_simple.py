import os
# os.environ["CUDA_VISIBLE_DEVICES"] = ""
import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from stable_baselines3 import PPO
import wandb


# 1. Prétraitement v2 : rendements normalisés par la volatilité + tendance 168h
def preprocess_v2(df):
    df = df.sort_index()
    df = df.dropna()
    df = df.drop_duplicates()

    # Rendements logarithmiques bruts
    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_4 = np.log(df["close"] / df["close"].shift(4))
    ret_24 = np.log(df["close"] / df["close"].shift(24))
    ret_168 = np.log(df["close"] / df["close"].shift(168))

    # Volatilité glissante sur 24h et 168h (+ 1e-8 pour éviter toute division par zéro)
    vol_24 = ret_1.rolling(24).std() + 1e-8
    vol_168 = ret_1.rolling(168).std() + 1e-8

    # Rendements normalisés (échelle comparable entre Forex, Actions et Crypto)
    df["feature_z_ret_1"] = (ret_1 / vol_24).clip(-5, 5)
    df["feature_z_ret_4"] = (ret_4 / (vol_24 * np.sqrt(4))).clip(-5, 5)
    df["feature_z_ret_24"] = (ret_24 / (vol_24 * np.sqrt(24))).clip(-5, 5)
    df["feature_z_ret_168"] = (ret_168 / (vol_24 * np.sqrt(168))).clip(-5, 5)

    # Régime de volatilité (court terme vs long terme)
    df["feature_vol_ratio"] = (vol_24 / vol_168).clip(0, 5)

    # Suppression des 168 premières lignes contenant des NaN
    df = df.dropna()
    return df


# 2. Fonction de récompense : rendement log du portefeuille - légère pénalité de rotation
def reward_function_v2(history):
    step_return = np.log(
        history["portfolio_valuation", -1] / history["portfolio_valuation", -2]
    )
    turnover = abs(history["position", -1] - history["position", -2])
    return step_return - 0.001 * turnover


def make_trading_env(positions=(0, 0.5, 1)):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir="data/*.pkl",
        preprocess=preprocess_v2,
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_v2,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


if __name__ == "__main__":
    POSITIONS = [0, 0.5, 1]
    TOTAL_TIMESTEPS = 1_000_000  # ~6 passages complets sur les 172 000 heures cumulées

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="ppo-v2-vol-norm-trend168",
        config={
            "algo": "PPO (MlpPolicy)",
            "features": [
                "feature_z_ret_1",
                "feature_z_ret_4",
                "feature_z_ret_24",
                "feature_z_ret_168",
                "feature_vol_ratio",
            ],
            "positions": POSITIONS,
            "total_timesteps": TOTAL_TIMESTEPS,
            "gamma": 0.999,
            "ent_coef": 0.01,
            "turnover_penalty": 0.001,
        },
    )

    env_train = make_trading_env(positions=POSITIONS)

    # device="cpu" est plus rapide que le GPU pour un petit MLP dans Stable-Baselines3
    model = PPO(
        policy="MlpPolicy",
        env=env_train,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        gamma=0.999,
        ent_coef=0.01,
        device="cpu",
        verbose=1,
        seed=42,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save("models/ppo_v2_vol_norm_trend168")

    env_train.close()
    wandb.finish()