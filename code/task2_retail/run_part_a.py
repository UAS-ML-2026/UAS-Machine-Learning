import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

# Tambahkan folder code/ ke sys.path agar tidak bentrok dengan modul bawaan Python `code`
CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from config import DATA_DIR, SEED, log_experiment
from task2_retail.features import (
    CATEGORICAL_COLS,
    build_category_maps,
    build_horizon_dataset,
    define_slow_sellers,
    get_feature_cols,
    load_retail_data,
)
from task2_retail.metrics import compute_rmsse_scales, evaluate_slices


def run_baseline_4w(train_df: pl.DataFrame, val_df: pl.DataFrame) -> np.ndarray:
    """Baseline wajib: rata-rata 4 minggu terakhir di train per (cabang, produk)."""
    last_4_weeks = sorted(train_df["awal_pekan"].unique().to_list())[-4:]
    base_avg = (
        train_df.filter(pl.col("awal_pekan").is_in(last_4_weeks))
        .group_by(["cabang", "produk"])
        .agg(pl.col("unit").mean().alias("pred_baseline"))
    )
    joined = val_df.select(["id", "cabang", "produk"]).join(base_avg, on=["cabang", "produk"], how="left")
    return joined["pred_baseline"].fill_null(0.0).to_numpy()


def train_predict_lgbm(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    drop_group: str | None = None,
) -> tuple[np.ndarray, float, dict]:
    """Latih Regressor 1 (LightGBM Direct Multi-Horizon h=1..4) dan prediksi validation.csv."""
    feature_cols = get_feature_cols(drop_group=drop_group)
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    cat_maps = build_category_maps(train_df)

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.3,
        "metric": "l1",
        "learning_rate": 0.06,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "seed": SEED,
        "verbose": -1,
    }
    num_boost_round = 400

    pred_frames: list[pl.DataFrame] = []
    t0 = time.perf_counter()

    for h in [1, 2, 3, 4]:
        th0 = time.perf_counter()
        print(f"  [LightGBM h={h}/4] Membangun fitur anti-leakage...")
        tr_h, va_h = build_horizon_dataset(train_df, val_df, horizon=h, cat_maps=cat_maps)

        X_tr = tr_h.select(feature_cols).to_numpy()
        y_tr = tr_h["y_target"].to_numpy()
        X_va = va_h.select(feature_cols).to_numpy()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            feature_name=feature_cols,
            categorical_feature=cat_cols,
            free_raw_data=True,
        )
        model = lgb.train(params, dtrain, num_boost_round=num_boost_round)
        preds_h = np.clip(model.predict(X_va), 0.0, None)

        pred_frames.append(pl.DataFrame({"id": va_h["id"], "pred": preds_h}))
        print(f"  [LightGBM h={h}/4] Selesai dalam {time.perf_counter() - th0:.1f} detik.")

        del tr_h, va_h, X_tr, y_tr, X_va, dtrain, model
        gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    all_preds = pl.concat(pred_frames, how="vertical")
    aligned = val_df.select(["id"]).join(all_preds, on="id", how="left")
    assert aligned["pred"].null_count() == 0, "Ada baris validasi yang belum terprediksi!"

    return aligned["pred"].to_numpy(), elapsed, {**params, "num_boost_round": num_boost_round}


def main() -> None:
    print("Memuat data Ritel (tanpa stok.csv)...")
    train_df, val_df, _ = load_retail_data(DATA_DIR)

    # 1. Definisi slow sellers dari train.csv dan simpan untuk dipakai Zazi di Bagian B
    slow_df, slow_thresh = define_slow_sellers(train_df, quantile=0.25)
    out_dir = CODE_DIR / "task2_retail" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    slow_df.write_parquet(out_dir / "slow_sellers.parquet")
    print(f"Slow sellers (<= Q25 train): mean_unit <= {slow_thresh:.3f} "
          f"({int(slow_df['is_slow_seller'].sum()):,} / {slow_df.height:,} seri cabang-produk)")

    scales_df = compute_rmsse_scales(train_df)

    # 2. Baseline 4-Week Moving Average
    t0 = time.perf_counter()
    pred_base = run_baseline_4w(train_df, val_df)
    t_base = round(time.perf_counter() - t0, 2)
    res_base = evaluate_slices(val_df, pred_base, slow_df, scales_df)
    print("\n=== HASIL BASELINE (4-Week Avg) ===")
    print(json.dumps(res_base, indent=2))
    log_experiment("task2_retail", {
        "model": "Baseline_4Week_Avg",
        "feature_set": "last_4_weeks_mean",
        "settings": {"window": 4},
        "train_time_sec": t_base,
        "metrics": res_base,
    })

    # 3. Regressor 1: LightGBM Direct Multi-Horizon
    print("\nMelatih Regressor 1: LightGBM (Direct Multi-Horizon h=1..4)...")
    pred_lgb, t_lgb, lgb_settings = train_predict_lgbm(train_df, val_df)
    res_lgb = evaluate_slices(val_df, pred_lgb, slow_df, scales_df)
    print(f"\n=== HASIL REGRESSOR 1: LightGBM (Total {t_lgb:.1f} detik) ===")
    print(json.dumps(res_lgb, indent=2))

    # Simpan prediksi validasi LightGBM agar Zazi bisa membandingkan langsung & analisis error
    pl.DataFrame({"id": val_df["id"], "pred_baseline": pred_base, "pred_lgbm": pred_lgb}).write_parquet(
        out_dir / "val_preds_part_a.parquet"
    )
    log_experiment("task2_retail", {
        "model": "LightGBM_Direct4H",
        "feature_set": "all_groups (entity+lag_sales+promo_price+calendar)",
        "settings": lgb_settings,
        "train_time_sec": t_lgb,
        "metrics": res_lgb,
    })
    print("\nSelesai! Hasil tersimpan di code/experiment_logs/task2_retail_results.jsonl")


if __name__ == "__main__":
    main()