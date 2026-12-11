import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
import numpy as np
from stable_baselines3 import SAC
import wandb


# --- 1. Prétraitement SAC V1 : 5 features universelles valides sur Crypto, Actions et Forex ---
def preprocess_sac_v1(df):
    df = df.sort_index().dropna().drop_duplicates()

    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_4 = np.log(df["close"] / df["close"].shift(4))
    vol_24 = ret_1.rolling(24).std() + 1e-8

    # 1) Momentum court terme (4h) normalisé par la volatilité
    df["feature_ret_4h"] = (ret_4 / (vol_24 * np.sqrt(4))).clip(-5.0, 5.0)

    # 2) Régime de tendance (EMA 24h vs EMA 168h)
    ema_24 = df["close"].ewm(span=24, adjust=False).mean()
    ema_168 = df["close"].ewm(span=168, adjust=False).mean()
    df["feature_trend_regime"] = (
        (ema_24 - ema_168) / (ema_168 * vol_24 * np.sqrt(24))
    ).clip(-5.0, 5.0)

    # 3) RSI(14) centré dans [-1, 1]
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / (loss + 1e-8)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    df["feature_rsi_14"] = ((rsi_14 - 50.0) / 50.0).clip(-1.0, 1.0)

    # 4) Volatilité intrabougie normalisée
    df["feature_intrabar_vol"] = (
        (df["high"] - df["low"]) / (df["close"] * vol_24)
    ).clip(0.0, 5.0)

    # 5) Pression acheteuse/vendeuse dans la bougie, centrée dans [-0.5, 0.5]
    df["feature_close_loc"] = (
        (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-8) - 0.5
    ).clip(-0.5, 0.5)

    return df.dropna()


# --- 2. État dynamique du portefeuille ---
DYNAMIC_FEATURES = [
    lambda history: float(history["position", -1]),
    lambda history: float(history["real_position", -1]),
]


# --- 3. Récompense alignée sur la richesse finale (sans double pénalité) ---
def reward_function_sac_v1(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    if val_now <= 1e-6:
        return -10.0

    return float(100.0 * np.log(val_now / val_prev))


def make_trading_env(
    dataset_dir="data/*.pkl",
    position_range=(0.0, 1.5),
    initial_position="random",
    verbose=0,
):
    return gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess_sac_v1,
        dynamic_feature_functions=DYNAMIC_FEATURES,
        position_range=position_range,
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_sac_v1,
        initial_position=initial_position,
        verbose=verbose,
    )


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITION_RANGE = (0.0, 1.5)
    TOTAL_TIMESTEPS = 350_000
    SEED = 42

    config = {
        "algo": "SAC (MlpPolicy [128, 128] continu)",
        "features": [
            "feature_ret_4h",
            "feature_trend_regime",
            "feature_rsi_14",
            "feature_intrabar_vol",
            "feature_close_loc",
        ],
        "dynamic_features": ["position", "real_position"],
        "position_range": POSITION_RANGE,
        "total_timesteps": TOTAL_TIMESTEPS,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": 0.99,
        "tau": 0.005,
        "learning_rate": 3e-4,
        "ent_coef": "auto",
        "train_freq": 4,
        "gradient_steps": 2,
    }

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="sac-v1-5feat-continuous",
        config=config,
    )

    env_train = make_trading_env(
        dataset_dir="data/*.pkl",
        position_range=POSITION_RANGE,
        initial_position="random",
        verbose=0,
    )

    model = SAC(
        policy="MlpPolicy",
        env=env_train,
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=4,
        gradient_steps=2,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[128, 128]),
        device="cpu",
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save("models/sac_v1_5feat_continuous")

    env_train.close()
    wandb.finish()