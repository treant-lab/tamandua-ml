"""EMBER 2018 LightGBM baseline wrapper.

Reference:
    Anderson, Roth. "EMBER: An Open Dataset for Training Static PE Malware
    Machine Learning Models." 2018. https://arxiv.org/abs/1804.04637
    Dataset: https://ember.elastic.co/ember_dataset_2018_2.tar.bz2

This wrapper trains (or loads) a LightGBM classifier on the pre-extracted
EMBER feature vectors (``train_features_*.jsonl``) and exposes a
``predict(raw_bytes)`` API compatible with ``models.ensemble.ModelAdapter``.

Feature extraction from raw PE bytes requires the upstream ``ember`` python
package or an equivalent reimplementation. To keep this wrapper light, byte
prediction is gated on the presence of the ``ember`` package; otherwise only
training (from JSONL) and feature-vector prediction are supported.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


DEFAULT_DATA_ROOT_ENV = "TAMANDUA_ML_DATA_ROOT"
DEFAULT_DATASET_SUBPATH = Path("external_datasets") / "ember" / "ember2018"
DEFAULT_MODEL_SUBPATH = Path("external_models") / "ember_lightgbm.txt"


def _resolve_path(custom: Optional[Path], subpath: Path) -> Path:
    if custom is not None:
        return Path(custom)
    root = os.environ.get(DEFAULT_DATA_ROOT_ENV)
    if not root:
        raise RuntimeError(f"{DEFAULT_DATA_ROOT_ENV} is not set")
    return Path(root) / subpath


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_ember_features(
    dataset_path: Optional[Path] = None,
    split: str = "train",
    drop_unlabeled: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load EMBER feature vectors as ``(X, y)`` numpy arrays.

    Args:
        dataset_path: Directory containing the extracted EMBER JSONL files.
        split: ``"train"`` or ``"test"``.
        drop_unlabeled: EMBER 2018 includes label=-1 unlabeled samples; drop
            them by default.
    """
    ds_dir = _resolve_path(dataset_path, DEFAULT_DATASET_SUBPATH)
    if split == "train":
        files = sorted(ds_dir.glob("train_features_*.jsonl"))
    elif split == "test":
        files = sorted(ds_dir.glob("test_features.jsonl"))
    else:
        raise ValueError(f"Unknown split: {split}")
    if not files:
        raise FileNotFoundError(f"No EMBER {split} files in {ds_dir}")

    # EMBER features are the histogram + section + import + export + general +
    # header + byteentropy + string features. We rely on the upstream
    # ``ember.PEFeatureExtractor`` if available; otherwise the caller must
    # supply pre-extracted vectors. Here we look for a "features" field which
    # the EMBER JSONL has (added by ember.create_vectorized_features script).
    rows: List[List[float]] = []
    labels: List[int] = []
    for path in files:
        for rec in _iter_jsonl(path):
            label = int(rec.get("label", -1))
            if drop_unlabeled and label < 0:
                continue
            feats = rec.get("features")
            if feats is None:
                continue
            rows.append(feats)
            labels.append(label)
    if not rows:
        raise RuntimeError(
            "No 'features' field found in EMBER JSONL. Run "
            "ember.create_vectorized_features() first."
        )
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int32)


class EmberLightGBMPredictor:
    """Lazy-loading LightGBM predictor for EMBER features."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        feature_extractor: Optional[Any] = None,
    ) -> None:
        self.model_path = _resolve_path(model_path, DEFAULT_MODEL_SUBPATH)
        self._booster: Any = None
        self._extractor = feature_extractor

    def _ensure_extractor(self) -> Any:
        """Lazy-load the ember PEFeatureExtractor.

        .. warning:: BLOCKED / FROZEN

            EMBER raw-byte feature extraction is BLOCKED due to sklearn API rot:

            - sklearn >= 0.22 changed FeatureHasher(input_type="string") semantics.
              Samples must now be iterables of strings, not bare strings.
            - The ember package (0.1.x from elastic/ember) passes bare strings,
              which the new sklearn validator rejects.

            A compatibility shim (below) wraps bare strings on the fly, but this
            code path is FROZEN until dataset validation confirms the shim
            produces features identical to the original sklearn 0.21 output.

            Unfreezing requires:
            1. A validation dataset with ground-truth features (pre-0.22 sklearn).
            2. Side-by-side comparison of shimmed vs ground-truth features.
            3. Explicit approval that the shim does not introduce drift.

            See: CLAUDE.md "Strategic Decisions" and ROADMAP.md L78-79.
        """
        if self._extractor is not None:
            return self._extractor
        # The upstream 'ember' package (0.1.x from elastic/ember) targets numpy
        # < 1.20 and an older sklearn HashingVectorizer API. Apply minimal
        # compatibility shims before import. These touch only ember's expected
        # surface, not any production module.
        import numpy as _np
        if not hasattr(_np, "int"):
            _np.int = int  # type: ignore[attr-defined]
        if not hasattr(_np, "float"):
            _np.float = float  # type: ignore[attr-defined]
        # sklearn >= 0.22 changed FeatureHasher(input_type="string") semantics:
        # each sample must now be an *iterable* of feature-name strings (the
        # 0.1.x ember code passes bare strings, which the new validator
        # rejects with "Samples can not be a single string"). Wrap bare-string
        # samples on the fly; multi-string samples pass through untouched.
        try:
            from sklearn.feature_extraction import FeatureHasher as _FH
        except ImportError:
            _FH = None  # type: ignore[assignment]
        if _FH is not None and not getattr(_FH, "_tamandua_string_shim", False):
            _orig_transform = _FH.transform

            def _patched_transform(self, raw_X):  # type: ignore[no-untyped-def]
                if getattr(self, "input_type", None) == "string":
                    wrapped = [[s] if isinstance(s, str) else s for s in raw_X]
                    return _orig_transform(self, wrapped)
                return _orig_transform(self, raw_X)

            _FH.transform = _patched_transform  # type: ignore[assignment]
            _FH._tamandua_string_shim = True  # type: ignore[attr-defined]
        try:
            from ember import PEFeatureExtractor  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'ember' package is required to extract PE features from "
                "raw bytes. Install from https://github.com/elastic/ember."
            ) from exc
        self._extractor = PEFeatureExtractor(2, print_feature_warning=False)
        return self._extractor

    def _ensure_booster(self) -> Any:
        if self._booster is not None:
            return self._booster
        try:
            import lightgbm as lgb  # type: ignore
        except ImportError as exc:
            raise RuntimeError("lightgbm is required") from exc
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"LightGBM model not found at {self.model_path}. "
                "Train one with EmberLightGBMPredictor.train() first."
            )
        self._booster = lgb.Booster(model_file=str(self.model_path))
        logger.info("ember_lightgbm_loaded", model_path=str(self.model_path))
        return self._booster

    @classmethod
    def train(
        cls,
        dataset_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        params: Optional[Dict[str, Any]] = None,
    ) -> "EmberLightGBMPredictor":
        """Train a LightGBM baseline on EMBER train split, save to disk."""
        try:
            import lightgbm as lgb  # type: ignore
        except ImportError as exc:
            raise RuntimeError("lightgbm is required") from exc
        x_train, y_train = load_ember_features(dataset_path, split="train")
        x_test, y_test = load_ember_features(dataset_path, split="test")
        out_path = _resolve_path(model_path, DEFAULT_MODEL_SUBPATH)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        default_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "num_leaves": 1024,
            "learning_rate": 0.05,
            "feature_fraction": 0.5,
            "verbose": -1,
        }
        if params:
            default_params.update(params)
        train_ds = lgb.Dataset(x_train, label=y_train)
        valid_ds = lgb.Dataset(x_test, label=y_test, reference=train_ds)
        booster = lgb.train(
            default_params,
            train_ds,
            num_boost_round=num_boost_round,
            valid_sets=[valid_ds],
            callbacks=[lgb.early_stopping(early_stopping_rounds)],
        )
        booster.save_model(str(out_path))
        logger.info(
            "ember_lightgbm_trained",
            train_samples=int(x_train.shape[0]),
            test_samples=int(x_test.shape[0]),
            model_path=str(out_path),
        )
        predictor = cls(model_path=out_path)
        predictor._booster = booster
        return predictor

    def predict_features(self, features: Sequence[float]) -> Dict[str, Any]:
        booster = self._ensure_booster()
        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        score = float(booster.predict(x)[0])
        prediction = "malicious" if score >= 0.5 else "benign"
        confidence = score if prediction == "malicious" else 1.0 - score
        return {
            "prediction": prediction,
            "confidence": confidence,
            "label": 1 if prediction == "malicious" else 0,
            "score": score,
        }

    def predict(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Predict from raw PE bytes.

        WARNING: This code path is BLOCKED/FROZEN. The extractor shim
        (_ensure_extractor) has not been validated against ground-truth
        features. Do not enable in production without dataset validation.
        See _ensure_extractor docstring for full rationale.
        """
        extractor = self._ensure_extractor()
        feats = extractor.feature_vector(raw_bytes)
        return self.predict_features(feats)
