"""External pre-trained model wrappers.

.. warning::

    DORMANT / EXPERIMENTAL. This package contains experimental external model
    wrappers that are **NOT wired into the production ensemble**. The production
    ensemble (``api/server.py``) instantiates ONLY the Malware-SMELL and
    ByteTransformer models. Nothing here is exercised in production or covered
    by the test suite.

    These wrappers expect feature schemas and dependencies that production does
    NOT currently provide:

    - **MalConv2** suffers from concept drift (measured ~38% recall) and is
      intentionally excluded until an explicit false-positive budget justifies
      enabling it.
    - **EMBER** raw-byte prediction is blocked by sklearn string-feature
      extractor rot, so the LightGBM baseline cannot run end-to-end from raw
      bytes.
    - **AVCLASS** is used only as an acquisition-time label normalizer, not as a
      runtime detection model.

    Importing this package (or any wrapper within it) does **not** imply
    production-readiness. Treat everything here as preserved-for-optionality
    dead code until a workstream explicitly re-qualifies it.

Provides opt-in adapters around public pre-trained malware detection models so
they can be combined with Tamandua's Malware-SMELL classifier through the
existing ``models.ensemble.EnsemblePredictor`` framework.

Available wrappers:
    - :mod:`.malconv2_loader` - loads the AAAI-2021 MalConvGCT_nocat checkpoint
      from `NeuromorphicComputationResearchProgram/MalConv2`.
    - :mod:`.ember_lightgbm` - loads / trains the EMBER 2018 LightGBM baseline.
    - :mod:`.avclass_normalizer` - label normalization via avclass-malicialab.

Each wrapper exposes ``predict(raw_bytes) -> dict`` returning at minimum
``{"prediction": str, "confidence": float}`` so it is interface-compatible
with ``ModelAdapter(model_type="transformer")``.

External assets live outside the repository under
``<TAMANDUA_ML_DATA_ROOT>/external_models/`` and
``<TAMANDUA_ML_DATA_ROOT>/external_datasets/``.
"""

from __future__ import annotations

import os

# Explicit dormancy marker. This package is preserved for optionality only and
# is NOT part of the production detection path. See the module docstring above.
__dormant__ = True

# Import-guard fence. This package is dormant/experimental and must never be
# pulled into the production import graph by accident (e.g. a contributor wiring
# an external wrapper into the ensemble). Importing it is a hard error unless the
# caller explicitly opts in via TAMANDUA_ALLOW_DORMANT_EXTERNAL=1.
#
# The production ensemble (api/server.py) runs ONLY smell + transformer and does
# not import this package, so this guard does not affect production startup.
# Acquisition-time tooling that legitimately needs AVCLASS sets the env var.
if os.environ.get("TAMANDUA_ALLOW_DORMANT_EXTERNAL") != "1":
    raise ImportError(
        "src.models.external is DORMANT/EXPERIMENTAL and is not part of the "
        "production detection path. These wrappers (MalConv2 ~38% recall/drift, "
        "EMBER raw-byte FROZEN, AVCLASS acquisition-only label normalizer) are "
        "preserved for optionality and are NOT production-ready. To import them "
        "anyway (e.g. for an explicit re-qualification workstream or acquisition "
        "tooling), set the environment variable TAMANDUA_ALLOW_DORMANT_EXTERNAL=1."
    )
