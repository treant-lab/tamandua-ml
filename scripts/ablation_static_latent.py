#!/usr/bin/env python3
"""
Ablation (A): Static-Latent Held-Out Evaluation Harness.

Purpose
-------
Honest, held-out evaluation of the *static-latent* signal produced by the
VGG-19 encoder (encoder.pt) on its own. We answer one narrow question:

    Does the 256-dim static latent (binary -> image -> VGG-19 latent)
    separate malware from goodware better than chance on a held-out set?

This is a gating experiment for whether it is worth wiring the
/sequence/predict path. We deliberately use a simple linear probe
(LogisticRegression) on top of the frozen encoder latents so that the
reported metric reflects the *linear separability of the encoder's latent
space*, not the capacity of a downstream classifier.

What it does NOT do
-------------------
- It does NOT execute any sample. PE bytes are read as static features only
  (binary -> grayscale image -> VGG-19 latent). This is detector research.
- It does NOT touch the markers / S-space / KNN heads. Pure encoder probe.

Pipeline (matches src/models/malware_smell/model.py::_encode_image):
    raw bytes
      -> binary_to_image(size=64)                # [64,64] float in [0,1]
      -> tensor [1,1,64,64] -> repeat to [1,3,64,64]
      -> VGG19Encoder(...) -> [1,256] L2-normalized latent

Usage
-----
    # Paths are configurable. Sample dirs default under TAMANDUA_ML_DATA_ROOT
    # (fallback /srv/tamandua_ml_lab); results default to ./runs unless --out-dir
    # or TAMANDUA_ML_OUT_DIR is set.
    python3 ablation_static_latent.py \
        --malware-dir "$TAMANDUA_ML_DATA_ROOT/production/malware" \
        --goodware-dir "$TAMANDUA_ML_DATA_ROOT/production/goodware" \
        --encoder models/encoder.pt \
        --out-dir runs \
        --out-probe models/static_latent_probe.pkl \
        --n-per-class 300 --seed 1337

Committed probe checkpoint
--------------------------
`models/static_latent_probe.pkl` was generated with:
    --encoder models/encoder.pt --n-per-class 1000 --seed 1337 --probe mlp
    --malware-dir data/malware --goodware-dir data/goodware
Dataset: SYNTHETIC .bin samples (2000 malware + 2000 goodware).
Metrics: See docs/benchmarks/runs/20260609T*-ablation-static-latent.json.
This is a SECONDARY leg (recall ~0.59); not a primary detector.
"""

import argparse
import datetime as _dt
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make `src...` importable regardless of CWD.
_THIS = Path(__file__).resolve()
_APP_ROOT = _THIS.parents[1]  # apps/tamandua_ml
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from src.models.malware_smell.encoder import VGG19Encoder  # noqa: E402
from src.preprocessing.binary_to_image import binary_to_image  # noqa: E402


def _eprint(*a, **k):
    print(*a, file=sys.stderr, **k)
    sys.stderr.flush()


def load_encoder(encoder_path: str, latent_dim: int, device: str) -> VGG19Encoder:
    # Use pretrained=False to avoid downloading VGG weights; encoder.pt contains
    # the full trained state (backbone + head).
    enc = VGG19Encoder(latent_dim=latent_dim, pretrained=False)
    state = torch.load(encoder_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    result = enc.load_state_dict(state, strict=False)
    _eprint(
        f"[encoder] loaded {encoder_path}: "
        f"missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}"
    )
    enc.to(device)
    enc.eval()
    return enc


def encode_file(enc: VGG19Encoder, path: str, image_size: int, device: str):
    """Return a 256-dim latent for `path`, or None if it cannot be processed."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        if not data:
            return None
        img = binary_to_image(data, size=image_size)
        with torch.no_grad():
            t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
            t = t.repeat(1, 3, 1, 1).to(device)
            latent = enc(t)
        return latent.cpu().numpy().reshape(-1)
    except Exception as exc:  # noqa: BLE001 - we want to count, not crash
        _eprint(f"[skip] {path}: {type(exc).__name__}: {exc}")
        return None


def sample_files(directory: str, n: int, rng: random.Random):
    files = sorted(glob.glob(os.path.join(directory, "*.bin")))
    if len(files) > n:
        files = rng.sample(files, n)
    return files


def extract(enc, files, label, image_size, device):
    feats, used = [], 0
    failed = 0
    for p in files:
        v = encode_file(enc, p, image_size, device)
        if v is None:
            failed += 1
            continue
        feats.append(v)
        used += 1
        if used % 50 == 0:
            _eprint(f"[extract] label={label}: {used}/{len(files)} ok")
    arr = np.asarray(feats, dtype=np.float32) if feats else np.empty((0,), np.float32)
    return arr, used, failed


def main() -> int:
    # Data root is configurable so this harness is not tied to a single lab box.
    # Precedence for sample directories: explicit flag > TAMANDUA_ML_DATA_ROOT.
    data_root = os.environ.get("TAMANDUA_ML_DATA_ROOT", "/srv/tamandua_ml_lab")
    default_malware = os.path.join(data_root, "production", "malware")
    default_goodware = os.path.join(data_root, "production", "goodware")

    ap = argparse.ArgumentParser(description="Static-latent held-out ablation (A).")
    ap.add_argument("--malware-dir", default=default_malware)
    ap.add_argument("--goodware-dir", default=default_goodware)
    ap.add_argument(
        "--encoder",
        default=str(_APP_ROOT / "models" / "encoder.pt"),
        help="Path to encoder.pt VGG-19 static latent encoder.",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Directory for the JSON result. Precedence: this flag > "
        "TAMANDUA_ML_OUT_DIR env var > ./runs.",
    )
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--latent-dim", type=int, default=256)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--test-frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--probe",
        choices=["linear", "mlp", "both"],
        default="both",
        help="Which downstream probe(s) to fit on the frozen latents.",
    )
    ap.add_argument(
        "--out-probe",
        default=None,
        metavar="PATH",
        help="Path to write the trained probe checkpoint (joblib). "
        "If --probe=both, writes the MLP probe (better ROC-AUC). "
        "The checkpoint is loadable by StaticLatentScorer.load().",
    )
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # sklearn (install on demand if missing).
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (
            roc_auc_score,
            precision_score,
            recall_score,
            f1_score,
            confusion_matrix,
        )
    except ImportError:
        _eprint("[deps] scikit-learn missing; installing --user ...")
        import subprocess
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--user", "scikit-learn"]
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import (
            roc_auc_score,
            precision_score,
            recall_score,
            f1_score,
            confusion_matrix,
        )

    enc = load_encoder(args.encoder, args.latent_dim, args.device)

    mal_files = sample_files(args.malware_dir, args.n_per_class, rng)
    good_files = sample_files(args.goodware_dir, args.n_per_class, rng)
    _eprint(f"[sample] malware files chosen: {len(mal_files)}")
    _eprint(f"[sample] goodware files chosen: {len(good_files)}")

    mal_X, mal_used, mal_failed = extract(enc, mal_files, 1, args.image_size, args.device)
    good_X, good_used, good_failed = extract(enc, good_files, 0, args.image_size, args.device)

    if mal_used == 0 or good_used == 0:
        _eprint("[fatal] one class produced zero usable samples; aborting.")
        return 2

    X = np.vstack([mal_X, good_X])
    y = np.concatenate([np.ones(mal_used, np.int64), np.zeros(good_used, np.int64)])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_frac, random_state=args.seed, stratify=y
    )

    def build_probe(kind):
        if kind == "linear":
            return LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
        if kind == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128,),
                max_iter=300,
                random_state=args.seed,
            )
        raise ValueError(kind)

    def eval_probe(kind):
        clf = build_probe(kind)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(np.int64)
        cm = confusion_matrix(y_te, pred, labels=[0, 1])  # rows=true, cols=pred
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        return {
            "probe": kind,
            "roc_auc": float(roc_auc_score(y_te, proba)),
            "precision": float(precision_score(y_te, pred, zero_division=0)),
            "recall": float(recall_score(y_te, pred, zero_division=0)),
            "f1": float(f1_score(y_te, pred, zero_division=0)),
            "accuracy": float((pred == y_te).mean()),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    kinds = ["linear", "mlp"] if args.probe == "both" else [args.probe]
    probes = {k: eval_probe(k) for k in kinds}

    # Persist probe checkpoint if requested (MLW-02).
    if args.out_probe:
        import joblib

        # Prefer MLP if both were trained (higher ROC-AUC per ablation results).
        probe_kind = "mlp" if "mlp" in kinds else kinds[0]
        clf = build_probe(probe_kind)
        clf.fit(X_tr, y_tr)
        out_probe_path = Path(args.out_probe)
        out_probe_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, out_probe_path)
        _eprint(f"[probe] wrote {probe_kind} probe -> {out_probe_path}")

    elapsed = time.time() - t0
    ts = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    result = {
        "experiment": "ablation-static-latent",
        "description": "Probe(s) on frozen VGG-19 static latents; held-out "
        "stratified split. linear=LogisticRegression, "
        "mlp=MLPClassifier(hidden=(128,), max_iter=300).",
        "timestamp_utc": ts,
        "encoder_path": str(args.encoder),
        "latent_dim": args.latent_dim,
        "image_size": args.image_size,
        "seed": args.seed,
        "device": args.device,
        "probe_requested": args.probe,
        "n_per_class_requested": args.n_per_class,
        "malware": {
            "files_chosen": len(mal_files),
            "used": mal_used,
            "failed": mal_failed,
        },
        "goodware": {
            "files_chosen": len(good_files),
            "used": good_used,
            "failed": good_failed,
        },
        "total_failed_to_load": mal_failed + good_failed,
        "split": {
            "test_frac": args.test_frac,
            "train_size": int(len(y_tr)),
            "test_size": int(len(y_te)),
            "train_pos": int(y_tr.sum()),
            "train_neg": int(len(y_tr) - y_tr.sum()),
            "test_pos": int(y_te.sum()),
            "test_neg": int(len(y_te) - y_te.sum()),
        },
        "metrics_heldout_by_probe": probes,
        "runtime_seconds": round(elapsed, 2),
        "notes": "malware=positive(1), goodware=negative(0). No samples were "
        "executed; PE bytes read as static features only.",
    }

    # Out-dir precedence: explicit flag > TAMANDUA_ML_OUT_DIR > ./runs. This keeps
    # the harness standalone (no dependency on a monorepo docs/ sibling directory).
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif os.environ.get("TAMANDUA_ML_OUT_DIR"):
        out_dir = Path(os.environ["TAMANDUA_ML_OUT_DIR"])
    else:
        out_dir = Path("runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ts}-ablation-static-latent.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    # Human summary to stdout.
    print("=" * 64)
    print("ABLATION (A) — STATIC-LATENT HELD-OUT EVALUATION")
    print("=" * 64)
    print(f"encoder            : {args.encoder}")
    print(f"malware used/failed: {mal_used} / {mal_failed}")
    print(f"goodware used/faild: {good_used} / {good_failed}")
    print(f"train/test sizes   : {len(y_tr)} / {len(y_te)}")
    print(f"  test pos/neg     : {int(y_te.sum())} / {int(len(y_te) - y_te.sum())}")
    for kind in kinds:
        m = probes[kind]
        cm = m["confusion_matrix"]
        print("-" * 64)
        print(f"probe              : {kind}")
        print(f"ROC-AUC            : {m['roc_auc']:.4f}")
        print(f"precision          : {m['precision']:.4f}")
        print(f"recall             : {m['recall']:.4f}")
        print(f"F1                 : {m['f1']:.4f}")
        print(f"accuracy           : {m['accuracy']:.4f}")
        print(f"confusion (tn,fp,fn,tp): {cm['tn']}, {cm['fp']}, {cm['fn']}, {cm['tp']}")
    print("-" * 64)
    print(f"runtime (s)        : {elapsed:.1f}")
    print(f"JSON result        : {out_path}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
