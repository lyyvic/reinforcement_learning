import glob
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from sb3_contrib import QRDQN

from agent_QRDQN_1 import make_trading_env

POSITIONS = [0.0, 0.5, 1.0, 1.5]
MODEL_PATH = "models/qrdqn_v1_midterm_nopenalty"

model = QRDQN.load(MODEL_PATH)

fichiers = sorted(glob.glob("data/*.pkl"))
resultats = []

for chemin in fichiers:
    nom_dataset = os.path.basename(chemin)

    env_eval = make_trading_env(
        dataset_dir=chemin,
        positions=POSITIONS,
        max_episode_duration="max",  # Évaluation complète sur tout l'historique du fichier
        initial_position=0.0,
        verbose=0,
    )

    obs, info = env_eval.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env_eval.step(int(action))
        done = terminated or truncated

    hist = env_eval.unwrapped.historical_info
    val_finale = float(hist["portfolio_valuation", -1])
    rendement_pct = ((val_finale - 1_000) / 1_000) * 100

    positions = np.array(hist["position"], dtype=float)
    exposition_moy = float(positions.mean())
    nb_trades = int(np.sum(np.diff(positions) != 0))
    taux_rotation_pct = (nb_trades / len(positions)) * 100

    pct_0 = float(np.mean(positions == 0.0) * 100)
    pct_05 = float(np.mean(positions == 0.5) * 100)
    pct_1 = float(np.mean(positions == 1.0) * 100)
    pct_15 = float(np.mean(positions == 1.5) * 100)

    resultats.append({
        "dataset": nom_dataset,
        "valuation ($)": round(val_finale, 2),
        "return (%)": round(rendement_pct, 2),
        "expo_moy": round(exposition_moy, 2),
        "nb_trades": nb_trades,
        "rotation (%)": round(taux_rotation_pct, 1),
        "pos_0/0.5/1/1.5 (%)": f"{pct_0:.0f}/{pct_05:.0f}/{pct_1:.0f}/{pct_15:.0f}",
    })

    env_eval.close()

df_diag = pd.DataFrame(resultats).sort_values(by="valuation ($)", ascending=False)
print(df_diag.to_string(index=False))
print(f"\nScore moyen exact sur les 9 datasets : {df_diag['valuation ($)'].mean():.2f} $")