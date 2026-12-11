import os
from collections import deque

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
from stable_baselines3 import PPO
import wandb


# --- 1. Prétraitement V4 : exactement 5 features custom orthogonales (OHLCV) ---
def preprocess_v4(df):
    df = df.sort_index().dropna().drop_duplicates()

    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_4 = np.log(df["close"] / df["close"].shift(4))
    vol_24 = ret_1.rolling(24).std() + 1e-8

    # 1) Impulsion court terme (4h) normalisée par la volatilité
    df["feature_ret_4h"] = (ret_4 / (vol_24 * np.sqrt(4))).clip(-5.0, 5.0)

    # 2) Filtre de régime de tendance moyen/long terme (EMA 24h vs EMA 168h)
    ema_24 = df["close"].ewm(span=24, adjust=False).mean()
    ema_168 = df["close"].ewm(span=168, adjust=False).mean()
    df["feature_trend_regime"] = (
        (ema_24 - ema_168) / (ema_168 * vol_24 * np.sqrt(24))
    ).clip(-5.0, 5.0)

    # 3) Indicateur d'essoufflement : RSI(14) centré dans [-1, 1]
    delta = df["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / (loss + 1e-8)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    df["feature_rsi_14"] = ((rsi_14 - 50.0) / 50.0).clip(-1.0, 1.0)

    # 4) Volatilité intrabougie normalisée (exploite High / Low)
    df["feature_intrabar_vol"] = (
        (df["high"] - df["low"]) / (df["close"] * vol_24)
    ).clip(0.0, 5.0)

    # 5) Volume relatif (le +1.0 évite les NaN/Inf sur le Forex/Indices à volume nul)
    vol_ma_24 = df["volume"].rolling(24).mean()
    df["feature_rel_volume"] = np.log(
        (df["volume"] + 1.0) / (vol_ma_24 + 1.0)
    ).clip(-3.0, 3.0)

    return df.dropna()


# --- 2. Features dynamiques : état réel du portefeuille ---
DYNAMIC_FEATURES = [
    lambda history: float(history["position", -1]),
    lambda history: float(history["real_position", -1]),
]


# --- 3. Récompense V4 : échelle en %, sans double taxe, avec pénalité asymétrique ---
def reward_function_v4(history):
    val_prev = max(float(history["portfolio_valuation", -2]), 1e-8)
    val_now = float(history["portfolio_valuation", -1])

    if val_now <= 1e-6:
        return -10.0

    # Rendement en pourcentage (les frais réels sont déjà déduits de portfolio_valuation)
    ret_pct = 100.0 * np.log(val_now / val_prev)

    # Pénalité asymétrique (Sortino-like) pour inciter au repli en cash (0.0) lors des krachs
    downside_penalty = min(0.15 * (ret_pct ** 2), 5.0) if ret_pct < 0.0 else 0.0

    # Micro-friction symbolique (0.01% équivalent) uniquement pour éviter le bruit pur
    turnover = abs(float(history["position", -1]) - float(history["position", -2]))

    return float(ret_pct - downside_penalty - 0.01 * turnover)


# --- 4. Mémoire temporelle courte (6 heures) sans auto-reset de VecEnv ---
class FrameStack1DWrapper(gym.Wrapper):
    def __init__(self, env, n_stack=6):
        super().__init__(env)
        self.n_stack = n_stack
        self.frames = deque(maxlen=n_stack)
        obs_dim = env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim * n_stack,),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_stack):
            self.frames.append(obs)
        return np.concatenate(self.frames, axis=0).astype(np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return (
            np.concatenate(self.frames, axis=0).astype(np.float32),
            reward,
            terminated,
            truncated,
            info,
        )


def linear_schedule(initial_value: float, final_value: float):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def make_trading_env(
    dataset_dir="data/*.pkl",
    positions=(0.0, 0.5, 1.0, 1.5),
    n_stack=6,
    reward_fn=reward_function_v4,
    initial_position="random",
    verbose=0,
):
    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=dataset_dir,
        preprocess=preprocess_v4,
        dynamic_feature_functions=DYNAMIC_FEATURES,
        position_range=(min(positions), max(positions)),
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        reward_function=reward_fn,
        initial_position=initial_position,
        verbose=verbose,
    )
    env = DiscreteActionsWrapper(base_env, positions=list(positions))
    return FrameStack1DWrapper(env, n_stack=n_stack)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    POSITIONS = [0.0, 0.5, 1.0, 1.5]
    N_STACK = 6
    TOTAL_TIMESTEPS = 1_500_000
    SEED = 42

    config = {
        "algo": "PPO (MlpPolicy [128, 128] + FrameStack 6h)",
        "features": [
            "feature_ret_4h",
            "feature_trend_regime",
            "feature_rsi_14",
            "feature_intrabar_vol",
            "feature_rel_volume",
        ],
        "dynamic_features": ["position", "real_position"],
        "positions": POSITIONS,
        "n_stack": N_STACK,
        "total_timesteps": TOTAL_TIMESTEPS,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "lr_start": 3e-4,
        "lr_end": 5e-5,
        "ent_coef_start": 0.015,
        "ent_coef_end": 0.001,
        "downside_penalty_coef": 0.15,
        "turnover_penalty": 0.01,
        "bankruptcy_penalty": -10.0,
    }

    run = wandb.init(
        project="MLLT-Reinforcement-learning-S9-CPE",
        name="ppo-v4-5feat-portfolio-stack6",
        config=config,
    )

    env_train = make_trading_env(
        dataset_dir="data/*.pkl",
        positions=POSITIONS,
        n_stack=N_STACK,
        reward_fn=reward_function_v4,
        initial_position="random",
        verbose=0,
    )

    model = PPO(
        policy="MlpPolicy",
        env=env_train,
        learning_rate=linear_schedule(3e-4, 5e-5),
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.015,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        device="cpu",
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save("models/ppo_v4_5feat_portfolio_stack6")

    env_train.close()
    wandb.finish()