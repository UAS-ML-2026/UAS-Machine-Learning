import math
from pathlib import Path
import polars as pl

FEATURE_GROUPS = {
    "entity": ["cabang_code", "produk_code", "kategori_code"],
    "lag_sales": [
        "cutoff_unit_lag0",
        "cutoff_unit_lag1",
        "cutoff_unit_lag2",
        "cutoff_unit_lag3",
        "cutoff_roll_mean_4w",
        "cutoff_roll_std_4w",
        "cutoff_roll_mean_8w",
        "cutoff_roll_mean_12w",
        "cutoff_roll_max_12w",
        "cutoff_zero_rate_12w",
        "unit_lag_51",
        "unit_lag_52",
        "unit_lag_53",
        "prod_roll_mean_4w",
        "cabang_roll_mean_4w",
    ],
    "promo_price": [
        "harga_normal_rp",
        "diskon_persen",
        "harga_efektif",
        "pajangan_utama",
        "acara_cabang",
        "is_promo",
        "cutoff_diskon_mean_4w",
        "diskon_vs_cutoff",
    ],
    "calendar": ["week_of_year", "month", "sin_woy", "cos_woy"],
}

CATEGORICAL_COLS = ["cabang_code", "produk_code", "kategori_code"]
BASE_COLS = [
    "awal_pekan",
    "cabang",
    "produk",
    "kategori",
    "harga_normal_rp",
    "diskon_persen",
    "pajangan_utama",
    "acara_cabang",
]


def get_feature_cols(drop_group: str | None = None) -> list[str]:
    cols: list[str] = []
    for group_name, group_cols in FEATURE_GROUPS.items():
        if group_name != drop_group:
            cols.extend(group_cols)
    return cols


def load_retail_data(data_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Muat train, validation, dan test. stok.csv sengaja TIDAK dimuat."""
    ritel_dir = data_dir / "ritel"
    train_df = pl.read_csv(ritel_dir / "train.csv")
    val_df = pl.read_csv(ritel_dir / "validation.csv")
    test_df = pl.read_csv(ritel_dir / "test.csv")
    return train_df, val_df, test_df


def define_slow_sellers(train_df: pl.DataFrame, quantile: float = 0.25) -> tuple[pl.DataFrame, float]:
    """Definisikan slow sellers hanya dari train.csv (kuartil bawah rata-rata penjualan mingguan)."""
    stats = train_df.group_by(["cabang", "produk"]).agg(
        pl.col("unit").mean().alias("train_mean_unit"),
        (pl.col("unit") == 0).mean().alias("train_zero_rate"),
    )
    threshold = float(stats["train_mean_unit"].quantile(quantile))
    slow_df = stats.with_columns((pl.col("train_mean_unit") <= threshold).alias("is_slow_seller"))
    return slow_df, threshold


def build_category_maps(hist_df: pl.DataFrame) -> dict[str, dict[str, int]]:
    return {
        col: {val: idx for idx, val in enumerate(sorted(hist_df[col].unique().to_list()))}
        for col in ["cabang", "produk", "kategori"]
    }


def build_horizon_dataset(
    hist_df: pl.DataFrame,
    target_df: pl.DataFrame,
    horizon: int,
    cat_maps: dict[str, dict[str, int]],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Bangun dataset training & target untuk horizon h (1..4) secara 100% bebas data leakage.
    Seluruh nilai `unit` pada target_df diset menjadi null sebelum perhitungan lag/rolling.
    """
    target_weeks = sorted(target_df["awal_pekan"].unique().to_list())
    assert 1 <= horizon <= len(target_weeks), f"Horizon tidak valid: {horizon}"
    target_week_h = target_weeks[horizon - 1]

    hist_part = hist_df.select(BASE_COLS + ["id", "unit"]).with_columns(
        pl.col("unit").cast(pl.Float32).alias("unit_masked"),
        pl.col("unit").cast(pl.Float32).alias("y_target"),
        pl.lit(False).alias("is_target"),
    ).drop("unit")

    target_part = target_df.select(BASE_COLS + ["id"]).with_columns(
        pl.lit(None, dtype=pl.Float32).alias("unit_masked"),
        pl.lit(None, dtype=pl.Float32).alias("y_target"),
        pl.lit(True).alias("is_target"),
    )

    df = pl.concat([hist_part, target_part], how="vertical").sort(["cabang", "produk", "awal_pekan"])

    # Agregat rata-rata produk & cabang strictly sebelum/pada cutoff (digeser horizon)
    prod_agg = (
        df.group_by(["produk", "awal_pekan"])
        .agg(pl.col("unit_masked").mean().alias("_prod_u"))
        .sort(["produk", "awal_pekan"])
        .with_columns(pl.col("_prod_u").rolling_mean(4).shift(horizon).over("produk").cast(pl.Float32).alias("prod_roll_mean_4w"))
        .select(["produk", "awal_pekan", "prod_roll_mean_4w"])
    )
    cabang_agg = (
        df.group_by(["cabang", "awal_pekan"])
        .agg(pl.col("unit_masked").mean().alias("_cab_u"))
        .sort(["cabang", "awal_pekan"])
        .with_columns(pl.col("_cab_u").rolling_mean(4).shift(horizon).over("cabang").cast(pl.Float32).alias("cabang_roll_mean_4w"))
        .select(["cabang", "awal_pekan", "cabang_roll_mean_4w"])
    )

    df = df.join(prod_agg, on=["produk", "awal_pekan"], how="left").join(
        cabang_agg, on=["cabang", "awal_pekan"], how="left"
    )

    # Fitur lag, rolling, promo/harga, kalender, dan kode entitas (TANPA id!)
    df = df.with_columns(
        pl.col("cabang").replace_strict(cat_maps["cabang"], return_dtype=pl.Int32).cast(pl.Float32).alias("cabang_code"),
        pl.col("produk").replace_strict(cat_maps["produk"], return_dtype=pl.Int32).cast(pl.Float32).alias("produk_code"),
        pl.col("kategori").replace_strict(cat_maps["kategori"], return_dtype=pl.Int32).cast(pl.Float32).alias("kategori_code"),
        pl.col("unit_masked").shift(horizon).over(["cabang", "produk"]).alias("cutoff_unit_lag0"),
        pl.col("unit_masked").shift(horizon + 1).over(["cabang", "produk"]).alias("cutoff_unit_lag1"),
        pl.col("unit_masked").shift(horizon + 2).over(["cabang", "produk"]).alias("cutoff_unit_lag2"),
        pl.col("unit_masked").shift(horizon + 3).over(["cabang", "produk"]).alias("cutoff_unit_lag3"),
        pl.col("unit_masked").rolling_mean(4).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_roll_mean_4w"),
        pl.col("unit_masked").rolling_std(4).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_roll_std_4w"),
        pl.col("unit_masked").rolling_mean(8).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_roll_mean_8w"),
        pl.col("unit_masked").rolling_mean(12).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_roll_mean_12w"),
        pl.col("unit_masked").rolling_max(12).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_roll_max_12w"),
        (pl.col("unit_masked") == 0).cast(pl.Float32).rolling_mean(12).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_zero_rate_12w"),
        pl.col("unit_masked").shift(51).over(["cabang", "produk"]).alias("unit_lag_51"),
        pl.col("unit_masked").shift(52).over(["cabang", "produk"]).alias("unit_lag_52"),
        pl.col("unit_masked").shift(53).over(["cabang", "produk"]).alias("unit_lag_53"),
        pl.col("harga_normal_rp").cast(pl.Float32),
        pl.col("diskon_persen").cast(pl.Float32),
        (pl.col("harga_normal_rp") * (1.0 - pl.col("diskon_persen") / 100.0)).cast(pl.Float32).alias("harga_efektif"),
        pl.col("pajangan_utama").cast(pl.Float32),
        pl.col("acara_cabang").cast(pl.Float32),
        ((pl.col("diskon_persen") > 0) | (pl.col("pajangan_utama") == 1) | (pl.col("acara_cabang") == 1))
        .cast(pl.Float32)
        .alias("is_promo"),
        pl.col("diskon_persen").cast(pl.Float32).rolling_mean(4).shift(horizon).over(["cabang", "produk"]).cast(pl.Float32).alias("cutoff_diskon_mean_4w"),
        pl.col("awal_pekan").str.to_date("%Y-%m-%d").dt.week().cast(pl.Float32).alias("week_of_year"),
        pl.col("awal_pekan").str.to_date("%Y-%m-%d").dt.month().cast(pl.Float32).alias("month"),
    ).with_columns(
        (pl.col("diskon_persen") - pl.col("cutoff_diskon_mean_4w")).cast(pl.Float32).alias("diskon_vs_cutoff"),
        (pl.col("week_of_year") * (2.0 * math.pi / 52.0)).sin().cast(pl.Float32).alias("sin_woy"),
        (pl.col("week_of_year") * (2.0 * math.pi / 52.0)).cos().cast(pl.Float32).alias("cos_woy"),
    )

    train_h = df.filter((~pl.col("is_target")) & pl.col("cutoff_roll_mean_12w").is_not_null())
    target_h = df.filter(pl.col("is_target") & (pl.col("awal_pekan") == target_week_h))

    # Bukti anti-leakage: fitur lag pada minggu target harus terisi penuh dari data historis (<= cutoff)
    assert target_h["cutoff_unit_lag0"].null_count() == 0, f"Leakage/missing check gagal di h={horizon}!"
    assert target_h["cutoff_roll_mean_4w"].null_count() == 0, f"Rolling mean null di h={horizon}!"

    return train_h, target_h