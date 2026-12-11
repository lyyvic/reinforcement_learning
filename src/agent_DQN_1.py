import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
import wandb
from wandb.integration.sb3 import WandbCallback
from preprocess_qrdqn import preprocess


# --- 2. État dynamique du portefeuille ---
DYNAMIC_FEATURES = [
    lambda history: float(history["position", -1]),
    lambda history: float(history["real_position", -1]),
]


# --- 3. Fonction de récompense avec très légère pénalité de changement de position ---
SWITCH_PENALTY_COEF = 0.02


def reward_function_dqn_v1(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    if val_now <= 1e-6:
        return -10.0

    # Rendement logarithmique horaire en % (frais de 0.1% déjà déduits par l'env)
    log_return = 100.0 * np.log(val_now / val_prev)

    # Très légère pénalité proportionnelle à la variation de position
    pos_prev = float(history["position", -2])
    pos_now = float(history["position", -1])
    switch_penalty = SWITCH_PENALTY_COEF * abs(pos_now - pos_prev)

    return float(log_return - switch_penalty)


# --- 4. Callback WandB pour les métriques financières par dataset complet ---
class TradingMetricsCallback(BaseCallback):
    """Enregistre les performances financières réelles à chaque fin d'épisode."""

    def __init__(self, initial_balance: float = 1_000.0, verbose: int = 0):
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
            val = float(info.get("portfolio_valuation", self.valuations[-1]))
            pos = float(info.get("position", 0.0))

            self.valuations.append(val)
            self.positions.append(pos)

            if self.prev_position is not None and not np.isclose(pos, self.prev_position):
                self.position_changes += 1
            self.prev_position = pos

        if len(dones) > 0 and dones[0]:
            final_val = self.valuations[-1]
            total_return_pct = ((final_val / self.initial_balance) - 1.0) * 100.0

            vals_arr = np.array(self.valuations, dtype=np.float64)
            running_max = np.maximum.accumulate(vals_arr)
            drawdowns = (vals_arr - running_max) / np.maximum(running_max, 1e-8)
            max_drawdown_pct = float(np.min(drawdowns) * 100.0)

            n_steps = max(len(self.positions), 1)
            turnover_rate = self.position_changes / n_steps
            mean_position = float(np.mean(self.positions)) if self.positions else 0.0

            wandb.log(
                {
                    "global_step": self.num_timesteps,
                    "trading/final_portfolio_valuation": final_val,
                    "trading/episode_return_pct": total_return_pct,
                    "trading/max_drawdown_pct": max_drawdown_pct,
                    "trading/position_changes": self.position_changes,
                    "trading/turnover_rate": turnover_rate,
                    "trading/mean_position": mean_position,
                    "trading/episode_steps": n_steps,
                }
            )

            self._reset_episode_stats()

        return True


def make_trading_env(
    dataset_dir="data/*.pkl",
    positions=(0.0, 0.5, 1.0, 1.5),
    initial_position="random",
    verbose=0,
):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess,
        dynamic_feature_functions=DYNAMIC_FEATURES,
        windows=None,
        max_episode_duration="max",  # Parcours complet de chaque dataset sans découpage
        position_range=(min(positions), max(positions)),
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_function_dqn_v1,
        initial_position=initial_position,
        verbose=verbose,
    )
    return DiscreteActionsWrapper(base_env, positions=list(positions))


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITIONS = [0.0, 0.5, 1.0, 1.5]
    TOTAL_TIMESTEPS = 800_000
    INITIAL_BALANCE = 1_000.0
    SEED = 42

    config = {
        "algo": "DQN (MlpPolicy [128, 128])",
        "features": [
            "feature_z_ret_24",
            "feature_z_ret_168",
            "feature_trend_regime",
            "feature_rsi_24",
            "feature_vol_ratio",
        ],
        "dynamic_features": ["position", "real_position"],
        "positions": POSITIONS,
        "windowing": "none (full dataset episodes)",
        "total_timesteps": TOTAL_TIMESTEPS,
        "buffer_size": 300_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": 0.99,
        "learning_rate": 1e-4,
        "target_update_interval": 2000,
        "exploration_fraction": 0.25,
        "exploration_final_eps": 0.02,
        "switch_penalty_coef": SWITCH_PENALTY_COEF,
        "seed": SEED,
    }

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="dqn-v1-midterm-full-datasets",
        config=config,
        sync_tensorboard=True,
    )

    env_train = make_trading_env(
        dataset_dir="data/*.pkl",
        positions=POSITIONS,
        initial_position="random",
        verbose=0,
    )

    model = DQN(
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
        target_update_interval=2000,
        exploration_fraction=0.25,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[128, 128]),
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
    model.save("models/dqn_v1_midterm_full_datasets")

    env_train.close()
    wandb.finish()