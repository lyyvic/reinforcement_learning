import glob
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from agent_SAC_1 import make_trading_env

POSITION_RANGE = (0.0, 1.5)
MODEL_PATH = "models/sac_v1_5feat_continuous"

model = SAC.load(MODEL_PATH)

fichiers = sorted(glob.glob("data/*.pkl"))
resultats = []

for chemin in fichiers:
    nom_dataset = os.path.basename(chemin)

    env_eval = make_trading_env(
        dataset_dir=chemin,
        position_range=POSITION_RANGE,
        initial_position=0.0,
        verbose=0,
    )

    obs, info = env_eval.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env_eval.step(action)
        done = terminated or truncated

    hist = env_eval.unwrapped.historical_info
    val_finale = float(hist["portfolio_valuation", -1])
    rendement_pct = ((val_finale - 1_000) / 1_000) * 100

    positions = np.array(hist["position"], dtype=float)
    deltas = np.abs(np.diff(positions))

    exposition_moy = float(positions.mean())
    turnover_total = float(deltas.sum())
    nb_ajustements = int(np.sum(deltas > 0.05))

    # Répartition par zones d'exposition : Cash / Modéré / Plein / Levier
    pct_cash = float(np.mean(positions < 0.25) * 100)
    pct_mod = float(np.mean((positions >= 0.25) & (positions < 0.75)) * 100)
    pct_full = float(np.mean((positions >= 0.75) & (positions <= 1.15)) * 100)
    pct_lev = float(np.mean(positions > 1.15) * 100)

    resultats.append({
        "dataset": nom_dataset,
        "valuation ($)": round(val_finale, 2),
        "return (%)": round(rendement_pct, 2),
        "expo_moy": round(exposition_moy, 2),
        "turnover_tot": round(turnover_total, 1),
        "ajust_>5%": nb_ajustements,
        "cash/mod/full/lev (%)": f"{pct_cash:.0f}/{pct_mod:.0f}/{pct_full:.0f}/{pct_lev:.0f}",
    })

    env_eval.close()

df_diag = pd.DataFrame(resultats).sort_values(by="valuation ($)", ascending=False)
print(df_diag.to_string(index=False))
print(f"\nScore moyen exact sur les 9 datasets : {df_diag['valuation ($)'].mean():.2f} $")