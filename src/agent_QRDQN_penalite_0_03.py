import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
import wandb
from wandb.integration.sb3 import WandbCallback
from preprocess_qrdqn import FEATURE_COLUMNS, preprocess


DYNAMIC_FEATURES = [
    lambda history: float(history["position", -1]),
    lambda history: float(history["real_position", -1]),
]

POSITIONS = [0.0, 0.5, 1.0]
TOTAL_TIMESTEPS = 700_000
INITIAL_BALANCE = 1_000.0
N_QUANTILES = 50
SEED = 42
SWITCH_PENALTY_COEF = 0.03
EXPLORATION_FRACTION = 0.25
MODEL_PATH = "models/qrdqn_v2_midterm_full_datasets_pen003_700000"
WANDB_PROJECT = "MLLT-Reinforcement-learning-S9-CPE"
WANDB_RUN_NAME = "qrdqn-v2-full-datasets-penalty-003-700000"


def reward_function_qrdqn_penalite_003(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    if val_now <= 1e-6:
        return -10.0

    log_return = 100.0 * np.log(val_now / val_prev)
    pos_prev = float(history["position", -2])
    pos_now = float(history["position", -1])
    switch_penalty = SWITCH_PENALTY_COEF * abs(pos_now - pos_prev)
    return float(log_return - switch_penalty)


class TradingMetricsCallback(BaseCallback):
    """Log financial performance and turnover at the end of each episode."""

    def __init__(self, initial_balance: float = INITIAL_BALANCE, verbose: int = 0):
        super().__init__(verbose)
        self.initial_balance = initial_balance
        self._reset_episode_stats()

    def _reset_episode_stats(self):
        self.valuations = [self.initial_balance]
        self.positions = []
        self.position_changes = 0
        self.prev_position = None

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        if len(infos) > 0:
            info = infos[0]
            valuation = float(info.get("portfolio_valuation", self.valuations[-1]))
            position = float(info.get("position", 0.0))
            self.valuations.append(valuation)
            self.positions.append(position)

            if self.prev_position is not None and not np.isclose(
                position, self.prev_position
            ):
                self.position_changes += 1
            self.prev_position = position

        if len(dones) > 0 and dones[0]:
            final_value = self.valuations[-1]
            total_return_pct = (final_value / self.initial_balance - 1.0) * 100.0
            values = np.asarray(self.valuations, dtype=np.float64)
            running_max = np.maximum.accumulate(values)
            drawdowns = (values - running_max) / np.maximum(running_max, 1e-8)

            step_count = max(len(self.positions), 1)
            wandb.log(
                {
                    "global_step": self.num_timesteps,
                    "trading/final_portfolio_valuation": final_value,
                    "trading/episode_return_pct": total_return_pct,
                    "trading/max_drawdown_pct": float(np.min(drawdowns) * 100.0),
                    "trading/position_changes": self.position_changes,
                    "trading/turnover_rate": self.position_changes / step_count,
                    "trading/mean_position": (
                        float(np.mean(self.positions)) if self.positions else 0.0
                    ),
                    "trading/episode_steps": step_count,
                }
            )
            self._reset_episode_stats()

        return True


def make_trading_env(
    dataset_dir="data/*.pkl",
    positions=POSITIONS,
    initial_position="random",
    verbose=0,
):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess,
        dynamic_feature_functions=DYNAMIC_FEATURES,
        windows=None,
        max_episode_duration="max",
        position_range=(min(positions), max(positions)),
        portfolio_initial_value=INITIAL_BALANCE,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_qrdqn_penalite_003,
        initial_position=initial_position,
        verbose=verbose,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


def main() -> None:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    config = {
        "algo": f"QRDQN (MlpPolicy [128, 128], n_quantiles={N_QUANTILES})",
        "features": FEATURE_COLUMNS,
        "dynamic_features": ["position", "real_position"],
        "positions": POSITIONS,
        "windowing": "none (full dataset episodes)",
        "data_scope": "all preprocessed rows; no train/test split",
        "total_timesteps": TOTAL_TIMESTEPS,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": 0.99,
        "learning_rate": 1e-4,
        "target_update_interval": 2_000,
        "exploration_fraction": EXPLORATION_FRACTION,
        "exploration_initial_eps": 1.0,
        "exploration_final_eps": 0.02,
        "n_quantiles": N_QUANTILES,
        "switch_penalty_coef": SWITCH_PENALTY_COEF,
        "seed": SEED,
    }

    run = wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config=config,
        sync_tensorboard=True,
    )
    env_train = None
    try:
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
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=2_000,
            exploration_fraction=EXPLORATION_FRACTION,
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
        model.save(MODEL_PATH)
        print(f"Saved QRDQN model: {MODEL_PATH}")
    finally:
        if env_train is not None:
            env_train.close()
        wandb.finish()


if __name__ == "__main__":
    main()
