#!/usr/bin/env python3
"""Resumable, budget-aware, dedup'd sample acquisition driven by a hash list.

Purpose: rebuild / grow the malware corpus at scale WITHOUT abusing the
MalwareBazaar file API. The official "Full data dump" export gives the complete
universe of SHA256 hashes (metadata, not binaries); the binaries themselves are
fetched via get_file, which is capped at 2,000 files/IP/day. This driver:

  * Reads a hash list (the official full/recent dump: .txt, .csv, or .zip).
  * Dedupes against samples already present on disk AND a persistent ledger.
  * Downloads only what's missing, stopping cleanly when the daily budget is
    spent or the API starts rate-limiting (a run of consecutive rejects), and
    persists the remaining queue so the next day's run resumes exactly where it
    left off. Nothing is re-downloaded; nothing is lost.

This is the legitimate alternative to IP rotation: it respects the per-IP cap
and simply spreads a large corpus across as many days as the budget requires.
For genuinely high volume, prefer bulk sources designed for it (VirusShare
torrents, MalShare) or request a higher abuse.ch limit.

Reuses the tested MalwareBazaarAcquirer.download_sample() (in-memory unzip +
SHA256 verify) — no duplication of the download/verify path.

Auth-Key: $TAMANDUA_MALWAREBAZAAR_AUTH_KEY or ~/.mb_authkey (chmod 600).

Examples (run from inside WSL so output lands on ext4):
  python3 scripts/acquire_from_hashlist.py \
      --hashlist /srv/tamandua_ml_lab/exports/full_sha256.txt \
      --output   /srv/tamandua_ml_lab/production/malware \
      --budget   1900
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from acquire_malware_bazaar import MalwareBazaarAcquirer  # noqa: E402

_SHA256_RE = re.compile(r"\b[a-fA-F0-9]{64}\b")


def resolve_auth_key() -> str:
    key = os.environ.get("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", "").strip()
    if key:
        return key
    keyfile = Path.home() / ".mb_authkey"
    if keyfile.is_file():
        return keyfile.read_text(encoding="utf-8").strip()
    return ""


def load_hashes(path: Path) -> list[str]:
    """Extract SHA256 hashes from a .txt/.csv/.zip hash dump (dedup, ordered)."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            raw = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
    else:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    seen: set[str] = set()
    ordered: list[str] = []
    for m in _SHA256_RE.findall(raw):
        h = m.lower()
        if h not in seen:
            seen.add(h)
            ordered.append(h)
    return ordered


def load_ledger(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"done": [], "failed": [], "pending": []}


def save_ledger(path: Path, ledger: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hashlist", required=True, type=Path,
                    help="Path to hash dump (.txt/.csv/.zip) — the target universe")
    ap.add_argument("--output", required=True, type=str,
                    help="Sample output dir (ext4, e.g. /srv/.../production/malware)")
    ap.add_argument("--budget", type=int, default=1900,
                    help="Max downloads this run (stay under the 2000/IP/day cap)")
    ap.add_argument("--stop-after-consecutive-fails", type=int, default=5,
                    help="Stop+persist when this many downloads fail in a row "
                         "(rate-limit signal); the queue resumes next run")
    ap.add_argument("--sleep", type=float, default=1.0,
                    help="Seconds between download requests")
    args = ap.parse_args()

    auth_key = resolve_auth_key()
    if not auth_key:
        print("ERROR: no Auth-Key ($TAMANDUA_MALWAREBAZAAR_AUTH_KEY or "
              "~/.mb_authkey).", file=sys.stderr)
        return 2

    if not args.hashlist.is_file():
        print(f"ERROR: hashlist not found: {args.hashlist}", file=sys.stderr)
        return 2

    output_dir = Path(args.output)
    acq = MalwareBazaarAcquirer(output_dir=str(output_dir), max_workers=1,
                                auth_key=auth_key)

    universe = load_hashes(args.hashlist)
    ledger_path = output_dir / "acquire_ledger.json"
    ledger = load_ledger(ledger_path)
    done = set(ledger["done"]) | acq.downloaded  # on-disk .bin count as done
    failed_unavailable = set(ledger["failed"])

    # Targets = in the universe, not already on disk/done, not known-unavailable.
    targets = [h for h in universe if h not in done and h not in failed_unavailable]
    print(f"universe={len(universe)} on_disk/done={len(done)} "
          f"known_unavailable={len(failed_unavailable)} to_fetch={len(targets)}")

    fetched = consecutive_fail = 0
    stopped_reason = "queue exhausted"
    for h in targets:
        if fetched >= args.budget:
            stopped_reason = f"daily budget reached ({args.budget})"
            break
        dest = output_dir / f"{h}.bin"
        if dest.exists():
            done.add(h)
            continue

        result = acq.download_sample(h)
        if result is not None and dest.exists():
            done.add(h)
            fetched += 1
            consecutive_fail = 0
        else:
            consecutive_fail += 1
            # A run of consecutive rejects is the rate-limit signature; pause
            # rather than burn the rest of the queue against a closed window.
            if consecutive_fail >= args.stop_after_consecutive_fails:
                stopped_reason = (f"stopped after {consecutive_fail} consecutive "
                                  f"failures (likely rate-limited)")
                break
            failed_unavailable.add(h)
        time.sleep(args.sleep)

    # Persist ledger: done + known-unavailable + remaining pending (resume set).
    remaining = [h for h in universe
                 if h not in done and h not in failed_unavailable]
    ledger = {
        "done": sorted(done),
        "failed": sorted(failed_unavailable),
        "pending": remaining,
    }
    save_ledger(ledger_path, ledger)

    print(f"\nfetched_this_run={fetched}  total_done={len(done)}  "
          f"unavailable={len(failed_unavailable)}  remaining={len(remaining)}")
    print(f"stop_reason: {stopped_reason}")
    print(f"ledger: {ledger_path}")
    if remaining:
        print("Re-run the same command after the daily quota resets to continue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
