import json
import os
import platform
from pathlib import Path
import psutil

SEED = 42
DATA_DIR = Path(os.environ.get("UAS_DATA_DIR", "data"))
OUTPUT_DIR = Path(os.environ.get("UAS_OUT_DIR", "."))
LOG_DIR = Path("code/experiment_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_hardware_info() -> str:
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    cpu = platform.processor() or platform.machine()
    return f"{cpu} | {os.cpu_count()} CPU | {ram_gb} GB RAM"


def log_experiment(task: str, record: dict) -> None:
    record = dict(record)
    record["hardware"] = get_hardware_info()
    path = LOG_DIR / f"{task}_results.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")