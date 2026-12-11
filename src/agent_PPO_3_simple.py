import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from stable_baselines3 import PPO
import wandb


# 1. Prétraitement V3B : les 5 features saines de la V2 + distance normalisée à l'EMA 168h
def preprocess_v3b(df):
    df = df.sort_index()
    df = df.dropna()
    df = df.drop_duplicates()

    # Rendements logarithmiques bruts
    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_4 = np.log(df["close"] / df["close"].shift(4))
    ret_24 = np.log(df["close"] / df["close"].shift(24))
    ret_168 = np.log(df["close"] / df["close"].shift(168))

    # Volatilité glissante sur 24h et 168h
    vol_24 = ret_1.rolling(24).std() + 1e-8
    vol_168 = ret_1.rolling(168).std() + 1e-8

    # Base V2 (rendements normalisés par la volatilité + ratio de volatilité)
    df["feature_z_ret_1"] = (ret_1 / vol_24).clip(-5, 5)
    df["feature_z_ret_4"] = (ret_4 / (vol_24 * np.sqrt(4))).clip(-5, 5)
    df["feature_z_ret_24"] = (ret_24 / (vol_24 * np.sqrt(24))).clip(-5, 5)
    df["feature_z_ret_168"] = (ret_168 / (vol_24 * np.sqrt(168))).clip(-5, 5)
    df["feature_vol_ratio"] = (vol_24 / vol_168).clip(0, 5)

    # Ajout unique V3B : boussole de tendance longue (> 0 au-dessus de l'EMA 168h, < 0 en dessous)
    ema_168 = df["close"].ewm(span=168, adjust=False).mean()
    df["feature_dist_ema_168"] = (
        (df["close"] - ema_168) / (df["close"] * vol_24 * np.sqrt(168))
    ).clip(-5, 5)

    df = df.dropna()
    return df


# 2. Récompense V3B : sécurisée contre la faillite + pénalité de rotation renforcée (0.0020)
def reward_function_v3b(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    # Protection anti-NaN si le levier 1.5 vide le portefeuille
    if val_now <= 1e-6:
        return -2.0

    step_return = np.log(val_now / val_prev)
    turnover = abs(history["position", -1] - history["position", -2])
    return step_return - 0.0020 * turnover


def make_trading_env(positions=(0.0, 0.5, 1.0, 1.5)):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir="data/*.pkl",
        preprocess=preprocess_v3b,
        position_range=(min(positions), max(positions)),
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_v3b,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITIONS = [0.0, 0.5, 1.0, 1.5]
    TOTAL_TIMESTEPS = 800_000
    SEED = 42

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="ppo-v3b-ema168-levier1.5",
        config={
            "algo": "PPO (MlpPolicy)",
            "features": [
                "feature_z_ret_1",
                "feature_z_ret_4",
                "feature_z_ret_24",
                "feature_z_ret_168",
                "feature_vol_ratio",
                "feature_dist_ema_168",
            ],
            "positions": POSITIONS,
            "total_timesteps": TOTAL_TIMESTEPS,
            "gamma": 0.999,
            "ent_coef": 0.002,
            "turnover_penalty": 0.0025,
            "bankruptcy_penalty": -2.0,
        },
    )

    env_train = make_trading_env(positions=POSITIONS)

    model = PPO(
        policy="MlpPolicy",
        env=env_train,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        gamma=0.999,
        ent_coef=0.002,
        device="cpu",
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save("models/ppo_v3b_ema168_levier1.5")

    env_train.close()
    wandb.finish()