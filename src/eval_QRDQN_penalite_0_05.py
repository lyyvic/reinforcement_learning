import glob
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
import pandas as pd
import torch
from sb3_contrib import QRDQN

from agent_QRDQN_penalite_0_05 import (
    DYNAMIC_FEATURES,
    INITIAL_BALANCE,
    MODEL_PATH,
    POSITIONS,
    reward_function_qrdqn_penalite_005,
)
from preprocess_qrdqn import preprocess


def evaluate_model() -> pd.DataFrame:
    torch.set_num_threads(1)
    model = QRDQN.load(MODEL_PATH, device="cpu")
    results = []

    paths = sorted(glob.glob("data/*.pkl"))
    for asset_index, path in enumerate(paths, start=1):
        asset_name = os.path.basename(path)
        df_raw = pd.read_pickle(path)
        df_processed = preprocess(df_raw.copy())
        if df_processed.empty:
            raise ValueError(f"No usable rows after preprocessing: {asset_name}")
        total_steps = len(df_processed) - 1
        print(
            f"[{asset_index}/{len(paths)}] {asset_name}: "
            f"{total_steps:,} étapes",
            flush=True,
        )

        bh_return_pct = (
            df_processed["close"].iloc[-1] / df_processed["close"].iloc[0] - 1.0
        ) * 100.0
        bh_final_value = INITIAL_BALANCE * (1.0 + bh_return_pct / 100.0)

        env = DiscreteActionsWrapper(
            gym.make(
                "TradingEnv",
                name=asset_name,
                df=df_processed,
                dynamic_feature_functions=DYNAMIC_FEATURES,
                windows=None,
                position_range=(min(POSITIONS), max(POSITIONS)),
                portfolio_initial_value=INITIAL_BALANCE,
                trading_fees=0.1 / 100,
                borrow_interest_rate=0.02 / 100 / 24,
                reward_function=reward_function_qrdqn_penalite_005,
                initial_position=0.0,
                verbose=0,
            ),
            positions=POSITIONS,
        )

        try:
            observation, _ = env.reset()
            done = False
            values = [INITIAL_BALANCE]
            positions_taken = []

            while not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated
                values.append(float(info["portfolio_valuation"]))
                positions_taken.append(float(info["position"]))
                step_count = len(positions_taken)
                if step_count % 10_000 == 0 or done:
                    print(
                        f"  {asset_name}: {step_count:,}/{total_steps:,} étapes",
                        flush=True,
                    )

            if asset_name == "binance-DOGEEUR-1h.pkl":
                history = env.unwrapped.historical_info
                df_hist = pd.DataFrame(
                    [history[index] for index in range(len(history))]
                )
                print("\n=== Diagnostic fin d'épisode DOGEEUR ===")
                print("Terminated / Truncated :", terminated, truncated)
                print("POSITIONS configurées  :", POSITIONS)
                print(
                    "Positions prises (min/max/unique) :",
                    min(positions_taken),
                    max(positions_taken),
                    np.unique(positions_taken),
                )
                cols_to_show = [
                    c
                    for c in [
                        "date",
                        "close",
                        "data_close",
                        "position",
                        "portfolio_valuation",
                        "reward",
                    ]
                    if c in df_hist.columns
                ]
                if cols_to_show:
                    print(df_hist[cols_to_show].tail(25).to_string())
                else:
                    tail_df = pd.DataFrame(
                        {
                            "step": np.arange(
                                max(0, len(positions_taken) - 25),
                                len(positions_taken),
                            ),
                            "position": positions_taken[-25:],
                            "portfolio_valuation": values[1:][-25:],
                        }
                    )
                    print(tail_df.to_string(index=False))

            values_array = np.asarray(values, dtype=float)
            running_max = np.maximum.accumulate(values_array)
            max_drawdown_pct = float(
                np.min(
                    (values_array - running_max) / np.maximum(running_max, 1e-8)
                )
                * 100.0
            )
            switches = int(np.sum(np.diff(positions_taken) != 0))

            results.append(
                {
                    "asset": asset_name,
                    "steps": len(positions_taken),
                    "qrdqn_val ($)": round(values[-1], 2),
                    "bh_val ($)": round(float(bh_final_value), 2),
                    "alpha (%)": round(
                        ((values[-1] - bh_final_value) / INITIAL_BALANCE) * 100.0,
                        2,
                    ),
                    "max_dd (%)": round(max_drawdown_pct, 2),
                    "switches": switches,
                    "mean_pos": round(float(np.mean(positions_taken)), 2),
                }
            )
        
        finally:
            env.close()

    return pd.DataFrame(results)


def main() -> None:
    results = evaluate_model().sort_values(
        by="qrdqn_val ($)",
        ascending=False,
    )
    print(results.to_string(index=False))
    print(
        "\nMoyenne globale QRDQN ($):",
        round(results["qrdqn_val ($)"].mean(), 2),
    )
    print("Moyenne globale B&H ($):", round(results["bh_val ($)"].mean(), 2))
    wins = int((results["qrdqn_val ($)"] > results["bh_val ($)"]).sum())
    print(f"Victoires QRDQN vs B&H: {wins}/{len(results)}")


if __name__ == "__main__":
    main()
