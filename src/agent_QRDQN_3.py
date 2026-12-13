import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import CallbackList
import wandb
from wandb.integration.sb3 import WandbCallback

from agent_QRDQN_2 import TradingMetricsCallback, make_trading_env
from preprocess_qrdqn import FEATURE_COLUMNS


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITIONS = [0.0, 0.5, 1.0, 1.5]
    TOTAL_TIMESTEPS = 800_000
    INITIAL_BALANCE = 1_000.0
    N_QUANTILES = 50
    SEED = 42
    GAMMA = 0.999

    config = {
        "algo": f"QRDQN (MlpPolicy [128, 128], n_quantiles={N_QUANTILES})",
        "experiment": "gamma comparison against QRDQN v2",
        "features": FEATURE_COLUMNS,
        "dynamic_features": ["position", "real_position"],
        "positions": POSITIONS,
        "windowing": "none (full dataset episodes)",
        "total_timesteps": TOTAL_TIMESTEPS,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": GAMMA,
        "learning_rate": 1e-4,
        "target_update_interval": 2000,
        "exploration_fraction": 0.25,
        "exploration_final_eps": 0.02,
        "n_quantiles": N_QUANTILES,
        "switch_penalty_coef": 0.02,
        "seed": SEED,
    }

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="qrdqn-v3-gamma999",
        config=config,
        sync_tensorboard=True,
    )

    env_train = make_trading_env(
        dataset_dir="data/*.pkl",
        positions=POSITIONS,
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
        gamma=GAMMA,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=2000,
        exploration_fraction=0.25,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs=dict(n_quantiles=N_QUANTILES, net_arch=[128, 128]),
        tensorboard_log=f"runs/{run.id}",
        device="cpu",
        verbose=1,
        seed=SEED,
    )

    callbacks = CallbackList(
        [
            WandbCallback(verbose=1),
            TradingMetricsCallback(initial_balance=INITIAL_BALANCE),
        ]
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks)
    model.save("models/qrdqn_v3_gamma999")

    env_train.close()
    wandb.finish()
