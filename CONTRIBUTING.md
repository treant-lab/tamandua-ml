# Contributing to tamandua-ml

This component is part of the Tamandua EDR platform. For the canonical
contribution guide — code of conduct, contribution tracks, and community
norms — see the community repository:

  https://github.com/treant-lab/tamandua-community

Please also read this component's [README](./README.md) for details.

## Component build & test

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Before opening a PR

- The production ensemble runs smell + transformer only. External wrappers under src/models/external are dormant/experimental and guarded by an import fence (set TAMANDUA_ALLOW_DORMANT_EXTERNAL=1 to import them).
- The behavioral /sequence/predict heads are UNTRAINED and not shipped.
- Keep changes scoped; avoid unrelated refactors.
- Do not commit secrets or large binaries.
- Do not fabricate or overstate results; preserve benchmark caveats verbatim.
