#!/usr/bin/env python3
"""One-off: re-acquire the 5 Defender-blocked malware stragglers directly into
the WSL ext4 corpus, bypassing NTFS entirely.

Context: the WSL2 migration left 5 samples unreadable on NTFS because Windows
Defender intercepts read() on the known-bad PEs (Errno 22). Downloading them
fresh into /srv/tamandua_ml_lab (ext4, Defender-invisible) sidesteps the block
without needing a Defender exclusion. See
docs/benchmarks/runs/20260608T-defender-block-postmortem.md.

This reuses the tested MalwareBazaarAcquirer.download_sample(), which extracts
the password-protected zip in memory and verifies SHA256 before writing the
.bin. It does NOT delete anything from NTFS — deletion is a separate, manual
step performed only after the ext4 copy is verified.

Auth-Key resolution (first hit wins):
  1. $TAMANDUA_MALWAREBAZAAR_AUTH_KEY
  2. ~/.mb_authkey  (single line, chmod 600)

Run from inside WSL:
  python3 /mnt/d/treant/tamandua/apps/tamandua_ml/scripts/fetch_stragglers.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from acquire_malware_bazaar import MalwareBazaarAcquirer  # noqa: E402

OUTPUT_DIR = os.path.join(
    os.environ.get("TAMANDUA_ML_DATA_ROOT", "/srv/tamandua_ml_lab"),
    "production",
    "malware",
)

STRAGGLERS = [
    "43b7927b9f8669bcee4717a6902f404eb6f6ec05a4be2d59349400eaabf01ad5",
    "543323b7ace23bcf3801ca19b14491fea9ac48ad5f5e94ed90bb3b576a52ebcc",
    "593d89afb5fddfe947207dc69f93816c665e480ecd2a78c9eaab108b9799691e",
    "9733092223c428fc0e44a90b01c7f77a97bb1205def8be1224ac68969182638e",
    "c4b27044ec7b2f446d05421b1d8ae42d3e6b3c1ae67f559c3231bffa6785b284",
]


def resolve_auth_key() -> str:
    key = os.environ.get("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", "").strip()
    if key:
        return key
    keyfile = Path.home() / ".mb_authkey"
    if keyfile.is_file():
        return keyfile.read_text(encoding="utf-8").strip()
    return ""


def main() -> int:
    auth_key = resolve_auth_key()
    if not auth_key:
        print(
            "ERROR: no Auth-Key. Set $TAMANDUA_MALWAREBAZAAR_AUTH_KEY or write "
            "~/.mb_authkey (chmod 600). MalwareBazaar returns HTTP 401 without it.",
            file=sys.stderr,
        )
        return 2

    acq = MalwareBazaarAcquirer(output_dir=OUTPUT_DIR, max_workers=1, auth_key=auth_key)

    ok, fail = [], []
    for h in STRAGGLERS:
        dest = Path(OUTPUT_DIR) / f"{h}.bin"
        if dest.exists():
            print(f"SKIP  {h[:12]} already on ext4")
            ok.append(h)
            continue
        result = acq.download_sample(h)
        if result is not None and dest.exists():
            print(f"OK    {h[:12]} -> {dest} ({dest.stat().st_size} bytes)")
            ok.append(h)
        else:
            print(f"FAIL  {h[:12]} (not downloaded / rejected)")
            fail.append(h)

    print(f"\nSUMMARY: {len(ok)}/{len(STRAGGLERS)} present on ext4; {len(fail)} failed")
    if fail:
        print("FAILED: " + " ".join(fail))
    return 0 if not fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
