import numpy as np


FEATURE_COLUMNS = [
    "feature_z_ret_24",
    "feature_z_ret_168",
    "feature_trend_regime",
    "feature_rsi_24",
    "feature_vol_ratio",
]


def preprocess(df):
    """Add the five QRDQN features and return rows with valid feature values."""
    df = df.sort_index().dropna().drop_duplicates().copy()

    ret_1 = np.log(df["close"] / df["close"].shift(1))
    ret_24 = np.log(df["close"] / df["close"].shift(24))
    ret_168 = np.log(df["close"] / df["close"].shift(168))

    vol_24 = ret_1.rolling(24).std() + 1e-8
    vol_168 = ret_1.rolling(168).std() + 1e-8

    df["feature_z_ret_24"] = (
        ret_24 / (vol_24 * np.sqrt(24))
    ).clip(-5.0, 5.0)
    df["feature_z_ret_168"] = (
        ret_168 / (vol_168 * np.sqrt(168))
    ).clip(-5.0, 5.0)

    ema_48 = df["close"].ewm(span=48, adjust=False).mean()
    ema_336 = df["close"].ewm(span=336, adjust=False).mean()
    df["feature_trend_regime"] = (
        (ema_48 - ema_336) / (ema_336 * vol_24 * np.sqrt(48))
    ).clip(-5.0, 5.0)

    delta = df["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 24, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 24, adjust=False).mean()
    rs = gain / (loss + 1e-8)
    rsi_24 = 100.0 - (100.0 / (1.0 + rs))
    df["feature_rsi_24"] = ((rsi_24 - 50.0) / 50.0).clip(-1.0, 1.0)

    df["feature_vol_ratio"] = (vol_24 / vol_168).clip(0.0, 5.0)

    return df.dropna()
