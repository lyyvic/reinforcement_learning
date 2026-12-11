import glob
import os
import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from preprocess_qrdqn import preprocess

from agent_DQN_1 import DYNAMIC_FEATURES

POSITIONS = [0.0, 0.5, 1.0, 1.5]
model = DQN.load("models/dqn_v1_midterm_full_datasets")

results = []

for path in sorted(glob.glob("data/*.pkl")):
    asset_name = os.path.basename(path)
    df_raw = pd.read_pickle(path)
    df_proc = preprocess(df_raw.copy())

    # Benchmark Buy & Hold (position 1.0 sur la même période prétraitée)
    bh_return_pct = ((df_proc["close"].iloc[-1] / df_proc["close"].iloc[0]) - 1.0) * 100.0
    bh_final_val = 1000.0 * (1.0 + bh_return_pct / 100.0)

    # Environnement mono-dataset pour évaluation propre
    env = DiscreteActionsWrapper(
        gym.make(
            "TradingEnv",
            name=asset_name,
            df=df_proc,
            dynamic_feature_functions=DYNAMIC_FEATURES,
            windows=None,
            position_range=(min(POSITIONS), max(POSITIONS)),
            portfolio_initial_value=1_000,
            trading_fees=0.1 / 100,
            borrow_interest_rate=0.02 / 100 / 24,
            initial_position=0.0,
            verbose=0,
        ),
        positions=POSITIONS,
    )

    obs, _ = env.reset()
    done = False
    vals = [1000.0]
    positions_taken = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)  # Epsilon = 0
        obs, _, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
        vals.append(float(info["portfolio_valuation"]))
        positions_taken.append(float(info["position"]))

    vals_arr = np.array(vals)
    max_dd = np.min((vals_arr - np.maximum.accumulate(vals_arr)) / np.maximum.accumulate(vals_arr)) * 100.0
    switches = int(np.sum(np.diff(positions_taken) != 0))

    results.append(
        {
            "asset": asset_name,
            "steps": len(positions_taken),
            "dqn_val ($)": round(vals[-1], 2),
            "bh_val ($)": round(bh_final_val, 2),
            "alpha (%)": round(((vals[-1] - bh_final_val) / 1000.0) * 100.0, 2),
            "max_dd (%)": round(max_dd, 2),
            "switches": switches,
            "mean_pos": round(float(np.mean(positions_taken)), 2),
        }
    )
    env.close()

summary = pd.DataFrame(results)
print(summary.to_string(index=False))
print("\nMoyenne globale DQN ($):", round(summary["dqn_val ($)"].mean(), 2))
print("Moyenne globale B&H ($):", round(summary["bh_val ($)"].mean(), 2))