import glob
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import gymnasium as gym
import gym_trading_env
from gym_trading_env.wrapper import DiscreteActionsWrapper
import numpy as np
import pandas as pd
from stable_baselines3 import PPO


# 1. Doit être STRICTEMENT identique à la fonction utilisée pendant l'entraînement
def preprocess_v2_log_returns(df):
    df = df.sort_index()
    df = df.dropna()
    df = df.drop_duplicates()

    # Rendements logarithmiques bruts
    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_4 = np.log(df["close"] / df["close"].shift(4))
    ret_24 = np.log(df["close"] / df["close"].shift(24))
    ret_168 = np.log(df["close"] / df["close"].shift(168))

    # Volatilité glissante sur 24h et 168h
    vol_24 = ret_1.rolling(24).std() + 1e-8
    vol_168 = ret_1.rolling(168).std() + 1e-8

    # Base V2 (rendements normalisés par la volatilité + ratio de volatilité)
    df["feature_z_ret_1"] = (ret_1 / vol_24).clip(-5, 5)
    df["feature_z_ret_4"] = (ret_4 / (vol_24 * np.sqrt(4))).clip(-5, 5)
    df["feature_z_ret_24"] = (ret_24 / (vol_24 * np.sqrt(24))).clip(-5, 5)
    df["feature_z_ret_168"] = (ret_168 / (vol_24 * np.sqrt(168))).clip(-5, 5)
    df["feature_vol_ratio"] = (vol_24 / vol_168).clip(0, 5)

    # Ajout unique V3B : boussole de tendance longue (> 0 au-dessus de l'EMA 168h, < 0 en dessous)
    ema_168 = df["close"].ewm(span=168, adjust=False).mean()
    df["feature_dist_ema_168"] = (
        (df["close"] - ema_168) / (df["close"] * vol_24 * np.sqrt(168))
    ).clip(-5, 5)

    df = df.dropna()
    return df


POSITIONS = [0, 0.5, 1, 1.5]
MODEL_PATH = "models/ppo_v3b_ema168_levier1.5"  # Charge automatiquement le .zip

# 2. Chargement du modèle déjà entraîné
model = PPO.load(MODEL_PATH)

# 3. Évaluation déterministe : 1 passage garanti sur chacun des 9 datasets
fichiers = sorted(glob.glob("data/*.pkl"))
resultats = []

for chemin in fichiers:
    nom_dataset = os.path.basename(chemin)

    base_env = gym.make(
        "MultiDatasetTradingEnv",
        dataset_dir=chemin,  # Un seul fichier ciblé -> pas de tirage aléatoire
        preprocess=preprocess_v2_log_returns,
        portfolio_initial_value=1_000,
        trading_fees=0.1 / 100,
        borrow_interest_rate=0.02 / 100 / 24,
        initial_position=0,  # Départ déterministe à 100 % cash
        verbose=0,
    )
    env_eval = DiscreteActionsWrapper(base_env, positions=POSITIONS)

    obs, info = env_eval.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env_eval.step(int(action))
        done = terminated or truncated

    # Extraction de l'historique complet de l'épisode
    hist = env_eval.unwrapped.historical_info
    val_finale = float(hist["portfolio_valuation", -1])
    rendement_pct = ((val_finale - 1_000) / 1_000) * 100

    # Diagnostic comportemental de l'agent
    positions = np.array(hist["position"], dtype=float)
    exposition_moy = float(positions.mean())
    nb_trades = int(np.sum(np.diff(positions) != 0))
    taux_rotation_pct = (nb_trades / len(positions)) * 100

    pct_cash = float(np.mean(positions == 0.0) * 100)
    pct_half = float(np.mean(positions == 0.5) * 100)
    pct_full = float(np.mean(positions == 1.0) * 100)

    resultats.append({
        "dataset": nom_dataset,
        "valuation ($)": round(val_finale, 2),
        "return (%)": round(rendement_pct, 2),
        "expo_moy": round(exposition_moy, 2),
        "nb_trades": nb_trades,
        "rotation (%)": round(taux_rotation_pct, 1),
        "pos_0/0.5/1 (%)": f"{pct_cash:.0f}/{pct_half:.0f}/{pct_full:.0f}",
    })

    # Fermeture propre pour supprimer le ResourceWarning /tmp
    env_eval.close()

df_diag = pd.DataFrame(resultats).sort_values(by="valuation ($)", ascending=False)
print(df_diag.to_string(index=False))
print(f"\nScore moyen exact sur les 9 datasets : {df_diag['valuation ($)'].mean():.2f} $")