import numpy as np
import polars as pl


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_rmsse_scales(train_df: pl.DataFrame) -> pl.DataFrame:
    """Hitung denominator RMSSE per (cabang, produk) hanya dari data train."""
    return (
        train_df.sort(["cabang", "produk", "awal_pekan"])
        .with_columns(
            (pl.col("unit").cast(pl.Float64) - pl.col("unit").cast(pl.Float64).shift(1))
            .over(["cabang", "produk"])
            .pow(2)
            .alias("sq_diff")
        )
        .group_by(["cabang", "produk"])
        .agg(pl.col("sq_diff").mean().clip(lower_bound=1e-6).alias("rmsse_scale"))
    )


def rmsse(val_df: pl.DataFrame, y_pred: np.ndarray, scales_df: pl.DataFrame) -> float:
    tmp = (
        val_df.select(["cabang", "produk", "unit"])
        .with_columns(pl.Series("pred", y_pred, dtype=pl.Float64))
        .with_columns(((pl.col("unit").cast(pl.Float64) - pl.col("pred")) ** 2).alias("sq_err"))
        .group_by(["cabang", "produk"])
        .agg(pl.col("sq_err").mean().alias("mse"))
        .join(scales_df, on=["cabang", "produk"], how="left")
        .with_columns((pl.col("mse") / pl.col("rmsse_scale")).sqrt().alias("series_rmsse"))
    )
    return float(tmp["series_rmsse"].mean())


def evaluate_slices(
    val_df: pl.DataFrame,
    y_pred: np.ndarray,
    slow_df: pl.DataFrame,
    scales_df: pl.DataFrame,
) -> dict:
    """Hitung metrik keseluruhan + slice slow sellers, promosi, dan non-promosi."""
    df = val_df.join(slow_df.select(["cabang", "produk", "is_slow_seller"]), on=["cabang", "produk"], how="left")
    y_true = df["unit"].to_numpy().astype(np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    is_slow = df["is_slow_seller"].to_numpy().astype(bool)
    is_promo = (
        (df["diskon_persen"] > 0) | (df["pajangan_utama"] == 1) | (df["acara_cabang"] == 1)
    ).to_numpy().astype(bool)

    def _calc(mask: np.ndarray) -> dict:
        yt, yp = y_true[mask], y_pred[mask]
        return {
            "n_rows": int(mask.sum()),
            "wape": round(wape(yt, yp), 5),
            "mae": round(mae(yt, yp), 4),
            "rmse": round(rmse(yt, yp), 4),
        }

    overall = _calc(np.ones(len(y_true), dtype=bool))
    overall["rmsse"] = round(rmsse(val_df, y_pred, scales_df), 5)

    return {
        "overall": overall,
        "slow_sellers": _calc(is_slow),
        "promo": _calc(is_promo),
        "non_promo": _calc(~is_promo),
    }