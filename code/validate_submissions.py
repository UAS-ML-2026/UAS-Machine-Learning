import argparse
from pathlib import Path
import pandas as pd


def check_csv(
    pred_path: Path,
    template_path: Path,
    id_col: str,
    val_col: str,
    expected_rows: int,
    task_type: str,
) -> None:
    assert pred_path.exists(), f"File tidak ditemukan: {pred_path}"
    assert template_path.exists(), f"Template tidak ditemukan: {template_path}"

    df = pd.read_csv(pred_path)
    tpl = pd.read_csv(template_path)

    assert list(df.columns) == [id_col, val_col], f"Header salah: {list(df.columns)}"
    assert len(df) == expected_rows, f"Jumlah baris {len(df):,} != {expected_rows:,}"
    assert df[id_col].isna().sum() == 0, f"Ada nilai kosong di kolom {id_col}"
    assert df[val_col].isna().sum() == 0, f"Ada nilai kosong di kolom {val_col}"
    assert df[id_col].nunique() == expected_rows, f"Ada ID duplikat di {id_col}"
    assert set(df[id_col]) == set(tpl[id_col]), "ID tidak cocok 100% dengan sample_submission.csv"

    if task_type == "classification":
        assert df[val_col].between(0.0, 1.0).all(), "Probabilitas harus di rentang [0, 1]"
    elif task_type == "regression":
        assert (df[val_col] >= 0.0).all(), "Prediksi unit tidak boleh negatif"
    elif task_type == "clustering":
        assert pd.api.types.is_integer_dtype(df[val_col]), "Label cluster harus integer"
        noise_ratio = (df[val_col] == -1).mean()
        assert noise_ratio <= 0.10, f"Noise -1 sebesar {noise_ratio:.2%} (> 10%)"
        valid = df.loc[df[val_col] != -1, val_col]
        assert valid.between(0, 9999).all(), "Label cluster harus di rentang 0..9999"
        n_clusters = valid.nunique()
        assert 2 <= n_clusters <= 30, f"Jumlah klaster {n_clusters} harus di rentang 2..30"

    print(f"[OK] {pred_path.name} lolos semua cek ({len(df):,} baris).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validasi format CSV submission UAS ML")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--only",
        choices=["all", "fraud", "retail", "segmentation"],
        default="all",
    )
    args = parser.parse_args()

    checks = {
        "fraud": (
            args.out_dir / "prediksi_klasifikasi.csv",
            args.data_dir / "fraud" / "sample_submission.csv",
            "event_id",
            "probability",
            500_000,
            "classification",
        ),
        "retail": (
            args.out_dir / "prediksi_regresi.csv",
            args.data_dir / "ritel" / "sample_submission.csv",
            "id",
            "unit",
            128_000,
            "regression",
        ),
        "segmentation": (
            args.out_dir / "cluster.csv",
            args.data_dir / "segmentasi" / "sample_submission.csv",
            "customer_id",
            "cluster",
            500_000,
            "clustering",
        ),
    }

    targets = checks.keys() if args.only == "all" else [args.only]
    for name in targets:
        check_csv(*checks[name])


if __name__ == "__main__":
    main()