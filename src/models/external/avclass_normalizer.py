"""Label normalization via avclass-malicialab.

Reference:
    Sebastian, Lever, Caballero. "AVCLASS: A Tool for Massive Malware Labeling."
    RAID 2016. https://github.com/malicialab/avclass

MalwareBazaar tags / signatures are inconsistent across reports. AVCLASS
canonicalizes a family label from a set of AV labels. This module exposes a
small adapter that:
    - Accepts a list of label strings (e.g. MalwareBazaar tags + signature +
      detection name).
    - Returns the AVCLASS canonical family token.
    - Returns ``None`` when AVCLASS cannot produce a confident family.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional

import structlog

logger = structlog.get_logger(__name__)


class AvclassNormalizer:
    """Thin wrapper around ``avclass.labeler.AvLabels`` (avclass-malicialab 2.x).

    Lazy-imports avclass so the dependency is optional at module-import time.
    """

    _SENTINEL_FAMILIES = {"singleton", "unknown", "none", ""}

    def __init__(self) -> None:
        self._av = None

    def _ensure_av(self):
        if self._av is not None:
            return self._av
        try:
            from avclass.labeler import AvLabels  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "avclass-malicialab is required for label normalization."
            ) from exc
        self._av = AvLabels()
        return self._av

    def normalize(self, labels: Iterable[str]) -> Optional[str]:
        """Return the AVCLASS canonical family for an iterable of AV labels.

        Strategy: for each label call ``get_family_from_label``; return the most
        common family. Returns ``None`` when no confident family can be produced.
        """
        av = self._ensure_av()
        cleaned: List[str] = [s.strip() for s in labels if s and s.strip()]
        if not cleaned:
            return None
        families: Counter = Counter()
        for lbl in cleaned:
            try:
                family = av.get_family_from_label(lbl)
            except Exception as exc:  # noqa: BLE001
                logger.warning("avclass_label_failed", label=lbl, error=str(exc))
                continue
            if family and family.lower() not in self._SENTINEL_FAMILIES:
                families[family.lower()] += 1
        if not families:
            return None
        return families.most_common(1)[0][0]

    def tags(self, label: str) -> List[str]:
        """Return AVCLASS tags (family + behavioural) for a single AV label."""
        av = self._ensure_av()
        try:
            return list(av.get_label_tags(label, set()))
        except Exception as exc:  # noqa: BLE001
            logger.warning("avclass_tags_failed", label=label, error=str(exc))
            return []

    def normalize_many(
        self, label_groups: Iterable[Iterable[str]]
    ) -> List[Optional[str]]:
        return [self.normalize(group) for group in label_groups]

    def label_distribution(self, labels: Iterable[str]) -> Dict[str, int]:
        """Return ``{family: count}`` for diagnostic / sanity-check use."""
        av = self._ensure_av()
        families: Counter = Counter()
        for lbl in labels:
            try:
                family = av.get_family_from_label(lbl)
            except Exception:  # noqa: BLE001
                continue
            if family and family.lower() not in self._SENTINEL_FAMILIES:
                families[family.lower()] += 1
        return dict(families)
