import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from sb3_contrib import QRDQN
import wandb
from src.preprocess_qrdqn import preprocess


# --- 2. État dynamique du portefeuille ---
DYNAMIC_FEATURES = [
    lambda history: float(history["position", -1]),
    lambda history: float(history["real_position", -1]),
]


# --- 3. Récompense pure sans aucune pénalité additionnelle ---
def reward_function_qrdqn_v1(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    if val_now <= 1e-6:
        return -10.0

    return float(100.0 * np.log(val_now / val_prev))


def make_trading_env(
    dataset_dir="data/*.pkl",
    positions=(0.0, 0.5, 1.0, 1.5),
    max_episode_duration=1500,
    initial_position="random",
    verbose=0,
):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess,
        dynamic_feature_functions=DYNAMIC_FEATURES,
        windows=None,
        max_episode_duration=max_episode_duration,
        position_range=(min(positions), max(positions)),
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_qrdqn_v1,
        initial_position=initial_position,
        verbose=verbose,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITIONS = [0.0, 0.5, 1.0, 1.5]
    TOTAL_TIMESTEPS = 800_000
    TRAIN_WINDOWS = 1500
    SEED = 42

    config = {
        "algo": "QRDQN (MlpPolicy [128, 128], n_quantiles=50)",
        "features": [
            "feature_z_ret_24",
            "feature_z_ret_168",
            "feature_trend_regime",
            "feature_rsi_24",
            "feature_vol_ratio",
        ],
        "dynamic_features": ["position", "real_position"],
        "positions": POSITIONS,
        "train_windows": TRAIN_WINDOWS,
        "total_timesteps": TOTAL_TIMESTEPS,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": 0.995,
        "learning_rate": 1e-4,
        "target_update_interval": 2000,
        "exploration_fraction": 0.25,
        "exploration_final_eps": 0.02,
        "reward_penalties": "none",
    }

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="qrdqn-v1-800k-gamma-0995",
        config=config,
    )

    env_train = make_trading_env(
        dataset_dir="data/*.pkl",
        positions=POSITIONS,
        max_episode_duration=TRAIN_WINDOWS,
        initial_position="random",
        verbose=0,
    )

    model = QRDQN(
        policy="MlpPolicy",
        env=env_train,
        learning_rate=1e-4,
        buffer_size=300_000,
        learning_starts=10_000,
        batch_size=256,
        tau=1.0,
        gamma=0.995,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=2000,
        exploration_fraction=0.25,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs=dict(n_quantiles=50, net_arch=[128, 128]),
        device="cpu",
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save("models/qrdqn_v1_800k_gamma_0995")

    env_train.close()
    wandb.finish()