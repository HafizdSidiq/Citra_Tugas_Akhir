"""Jalankan training YOLO sebagai proses terpisah (opsi 2).

Modul ini tidak melatih model di dalam thread Streamlit. Ia hanya memicu
skrip training yang sudah ada sebagai subprocess, menyimpan log, dan
mengekspos status.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
BACKUP_DIR = MODELS_DIR / "backups"
LOG_PATH = MODELS_DIR / "training.log"
JOB_PATH = MODELS_DIR / "training_job.json"
LOCK_PATH = MODELS_DIR / "training.lock"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    # On Windows, os.kill(pid, 0) can behave differently; extra check.
    if os.name == "nt":
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}"],
                capture_output=True,
                text=True,
                check=False,
            )
            return str(pid) in (out.stdout or "")
        except Exception:
            return True
    return True


def get_job_status() -> dict[str, Any]:
    job = _read_json(JOB_PATH) or {}
    pid = int(job.get("pid") or 0)
    running = _pid_running(pid)
    job["running"] = running
    if not running and job.get("state") == "running":
        job["state"] = "finished_or_stopped"
    job["log_path"] = str(LOG_PATH.relative_to(ROOT)).replace("\\", "/")
    job["lock_exists"] = LOCK_PATH.exists()
    return job


def tail_log(lines: int = 60) -> str:
    if not LOG_PATH.exists():
        return ""
    try:
        content = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(content[-max(1, int(lines)):])


def _backup_models() -> list[str]:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    copied: list[str] = []
    for name in ("plat_detector.onnx", "metadata.json"):
        src = MODELS_DIR / name
        if src.exists():
            dst = BACKUP_DIR / f"{stamp}_{name}"
            shutil.copy2(src, dst)
            copied.append(str(dst.relative_to(ROOT)).replace("\\", "/"))
    return copied


def check_prerequisites(data_yaml: Path) -> list[str]:
    problems: list[str] = []
    for rel in ["scripts/prepare_dataset.py", "scripts/train_yolo.py", "scripts/evaluasi.py"]:
        if not (ROOT / rel).exists():
            problems.append(f"Skrip tidak ditemukan: {rel}")
    if not Path(data_yaml).exists():
        problems.append(f"data.yaml tidak ditemukan: {data_yaml}")
    # Cek dependensi training secara ringan.
    try:
        import ultralytics  # noqa: F401
    except Exception:
        problems.append("Paket `ultralytics` belum terpasang di environment ini.")
    try:
        import torch  # noqa: F401
    except Exception:
        problems.append("Paket `torch` belum terpasang di environment ini.")
    return problems


def start_training_job(
    *,
    data_yaml: str,
    model: str = "yolo11n.pt",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
) -> dict[str, Any]:
    status = get_job_status()
    if status.get("running"):
        raise RuntimeError("Training sudah berjalan. Tunggu selesai atau hentikan prosesnya.")

    data_path = Path(data_yaml)
    if not data_path.is_absolute():
        data_path = (ROOT / data_path).resolve()
    problems = check_prerequisites(data_path)
    if problems:
        raise RuntimeError("Prasyarat belum terpenuhi:\n- " + "\n- ".join(problems))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    backups = _backup_models()
    # Lock sederhana
    _write_json(LOCK_PATH, {"pid": os.getpid(), "started_at": _now(), "type": "launcher"})

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_yolo.py"),
        "--data",
        str(data_path),
        "--model",
        str(model),
        "--epochs",
        str(int(epochs)),
        "--batch",
        str(int(batch)),
        "--imgsz",
        str(int(imgsz)),
        "--device",
        str(device),
        "--out-model",
        str(MODELS_DIR / "plat_detector.onnx"),
        "--out-metadata",
        str(MODELS_DIR / "metadata.json"),
    ]

    log_f = LOG_PATH.open("a", encoding="utf-8")
    log_f.write(f"\n\n=== TRAINING START {_now()} ===\n")
    log_f.write("CMD: " + " ".join(cmd) + "\n")
    log_f.flush()

    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    # Jangan tutup file descriptor di parent secara agresif; biarkan OS handle saat proses keluar.
    # Simpan handle tidak diperlukan; log ditulis oleh child.
    try:
        log_f.close()
    except Exception:
        pass

    job = {
        "pid": proc.pid,
        "state": "running",
        "started_at": _now(),
        "command": cmd,
        "backups": backups,
        "data_yaml": str(data_path),
        "log_path": str(LOG_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    _write_json(JOB_PATH, job)
    _write_json(LOCK_PATH, {"pid": proc.pid, "started_at": job["started_at"], "type": "training"})
    return get_job_status()