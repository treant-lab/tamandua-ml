#!/usr/bin/env python3
"""
Export telemetry -> label sequence dataset for the behavioral-sequence path (B).

FENCED / path-B prep
--------------------
This is the *named missing piece* for the behavioral-sequence ablation (path B):
the strategic record states the path is blocked because "no telemetry-event ->
label pairing exists on disk". This script produces exactly that pairing in the
schema the `SequenceEncoder` already consumes (60-dim per event, see
`src/models/sequence/encoder.py`).

It is deliberately a *standalone script*, NOT wired into the production API or the
backend. Running it does not train, deploy, or change any production behavior. It
does NOT bypass the named-customer / FP-budget gate that governs whether path B is
worth wiring -- it just makes that step turnkey once the gate clears and real
operational telemetry exists.

What it does
------------
1. Reads telemetry events and alerts from one of three sources:
     --from-postgres   live `events` + `alerts` tables (lazy psycopg2 import)
     --from-jsonl      offline dumps (events.jsonl, alerts.jsonl)
     --synthetic       built-in fixture (no external data; for self-test)
2. Groups events into per-(agent, process) time-ordered sequences, windowed to
   --max-seq-len (default 50, matching the encoder).
3. Labels each sequence from the alert that references its events:
     status in {resolved, true_positive}  -> 1 (malicious)
     status == false_positive             -> 0 (benign)
     otherwise (new/acknowledged/none)    -> unlabeled (skipped unless
                                              --include-unlabeled)
4. Emits JSONL: one line per sequence, each line a dict the encoder can consume
   directly: {"agent_id","process_key","label","label_source","events":[...]}.

This script does NOT execute any sample and never touches PE bytes. It processes
the EDR's own telemetry records (process/file/network/registry events) only.

Self-test
---------
    python3 export_sequence_dataset.py --self-test
runs the synthetic fixture through the full export AND re-encodes the output with
the real `SequenceEncoder` to assert every sequence yields a (max_seq_len, 60)
tensor with a matching mask -- proving the produced schema is consumable.

Usage
-----
    # Offline self-test (no DB, no data needed):
    python3 export_sequence_dataset.py --self-test

    # From live Postgres:
    python3 export_sequence_dataset.py --from-postgres \
        --dsn "postgres://localhost/tamandua_dev" \
        --out /srv/tamandua_ml_lab/datasets/sequences_$(date +%Y%m%d).jsonl

    # From offline dumps:
    python3 export_sequence_dataset.py --from-jsonl \
        --events events.jsonl --alerts alerts.jsonl --out sequences.jsonl
"""

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Make `src...` importable regardless of CWD (mirrors ablation_static_latent.py).
_THIS = Path(__file__).resolve()
_APP_ROOT = _THIS.parents[1]  # apps/tamandua_ml
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

# Labels derived from alert.status (Elixir `alerts` table, status enum).
MALICIOUS_STATUSES = {"resolved", "true_positive", "confirmed", "escalated"}
BENIGN_STATUSES = {"false_positive", "benign", "dismissed"}


def _eprint(*a, **k):
    print(*a, file=sys.stderr, **k)
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _to_epoch_ms(ts: Any) -> int:
    """Normalize a timestamp (ms int, sec float, or ISO string) to epoch ms."""
    if ts is None:
        return 0
    if isinstance(ts, (int, float)):
        # Heuristic: values < 1e12 are seconds, otherwise already ms.
        return int(ts) if ts >= 1e12 else int(ts * 1000)
    if isinstance(ts, _dt.datetime):
        return int(ts.timestamp() * 1000)
    if isinstance(ts, str):
        try:
            dt = _dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except ValueError:
            return 0
    return 0


def _process_key(event: Dict[str, Any]) -> str:
    """Derive a stable per-process grouping key from an event payload.

    Prefers (pid) then process name; falls back to a sentinel so events without
    process identity still group together rather than each becoming a singleton.
    """
    payload = event.get("payload") or {}
    pid = payload.get("pid")
    name = (payload.get("name") or payload.get("process_name") or "").lower()
    if pid is not None and name:
        return "{}:{}".format(name, pid)
    if pid is not None:
        return "pid:{}".format(pid)
    if name:
        return "name:{}".format(name)
    return "_unknown_"


def _normalize_event(row: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a raw events-table row into the encoder's expected dict shape."""
    return {
        "id": row.get("id"),
        "agent_id": row.get("agent_id"),
        "event_type": (row.get("event_type") or "unknown"),
        "timestamp": _to_epoch_ms(row.get("timestamp")),
        "payload": row.get("payload") or {},
        "detections": row.get("detections") or [],
        "severity": row.get("severity") or "info",
    }


# ---------------------------------------------------------------------------
# Labeling
# ---------------------------------------------------------------------------

def build_event_label_index(alerts: List[Dict[str, Any]]) -> Dict[Any, Tuple[int, str]]:
    """Map event_id -> (label, status) using alert.status.

    When an event is referenced by multiple alerts, malicious wins over benign
    (a single confirmed-malicious alert is sufficient to label the sequence).
    """
    idx: Dict[Any, Tuple[int, str]] = {}
    for alert in alerts:
        status = (alert.get("status") or "").lower()
        if status in MALICIOUS_STATUSES:
            label = 1
        elif status in BENIGN_STATUSES:
            label = 0
        else:
            continue  # new / acknowledged / unknown -> no label signal
        for eid in (alert.get("event_ids") or []):
            prev = idx.get(eid)
            if prev is None or (label == 1 and prev[0] == 0):
                idx[eid] = (label, status)
    return idx


# ---------------------------------------------------------------------------
# Sequence assembly
# ---------------------------------------------------------------------------

def assemble_sequences(
    events: List[Dict[str, Any]],
    label_index: Dict[Any, Tuple[int, str]],
    max_seq_len: int,
    include_unlabeled: bool,
) -> List[Dict[str, Any]]:
    """Group events into per-(agent, process) windows and attach a label.

    A window's label is the strongest label among its events (malicious > benign
    > unlabeled), with the contributing alert status recorded as label_source.
    """
    groups: Dict[Tuple[Any, str], List[Dict[str, Any]]] = {}
    for ev in events:
        key = (ev.get("agent_id"), _process_key(ev))
        groups.setdefault(key, []).append(ev)

    out: List[Dict[str, Any]] = []
    for (agent_id, pkey), evs in groups.items():
        evs.sort(key=lambda e: e.get("timestamp", 0))
        # Window into non-overlapping chunks of max_seq_len.
        for start in range(0, len(evs), max_seq_len):
            chunk = evs[start:start + max_seq_len]
            label: Optional[int] = None
            label_source = "unlabeled"
            for ev in chunk:
                hit = label_index.get(ev.get("id"))
                if hit is None:
                    continue
                lbl, status = hit
                if label is None or (lbl == 1 and label == 0):
                    label = lbl
                    label_source = status
            if label is None and not include_unlabeled:
                continue
            out.append({
                "agent_id": agent_id,
                "process_key": pkey,
                "label": label,
                "label_source": label_source,
                "n_events": len(chunk),
                "events": chunk,
            })
    return out


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def load_from_jsonl(events_path: str, alerts_path: str) -> Tuple[List[Dict], List[Dict]]:
    events = [json.loads(l) for l in Path(events_path).read_text().splitlines() if l.strip()]
    alerts = [json.loads(l) for l in Path(alerts_path).read_text().splitlines() if l.strip()]
    return [_normalize_event(e) for e in events], alerts


def load_from_postgres(dsn: str, limit: Optional[int]) -> Tuple[List[Dict], List[Dict]]:
    try:
        import psycopg2
        import psycopg2.extras
    except ImportError:
        _eprint("ERROR: --from-postgres requires psycopg2 (pip install psycopg2-binary).")
        sys.exit(2)
    conn = psycopg2.connect(dsn)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        evq = (
            "SELECT id, agent_id, event_type, timestamp, payload, detections, severity "
            "FROM events WHERE event_type <> 'system_health'"
        )
        if limit:
            evq += " LIMIT {}".format(int(limit))
        cur.execute(evq)
        events = [_normalize_event(dict(r)) for r in cur.fetchall()]
        cur.execute("SELECT id, event_ids, status, threat_score FROM alerts")
        alerts = [dict(r) for r in cur.fetchall()]
        return events, alerts
    finally:
        conn.close()


def synthetic_fixture() -> Tuple[List[Dict], List[Dict]]:
    """Deterministic in-memory fixture: 1 malicious + 1 benign process sequence."""
    base = 1_700_000_000_000  # fixed epoch ms
    mal_events = [
        {"id": "m1", "agent_id": "agent-A", "event_type": "process", "timestamp": base + 0,
         "payload": {"pid": 4242, "name": "powershell.exe", "is_elevated": True,
                     "is_signed": False, "entropy": 7.4, "cmdline": "-enc SQBFAFgA"},
         "detections": [{"rule": "T1059"}], "severity": "high"},
        {"id": "m2", "agent_id": "agent-A", "event_type": "file", "timestamp": base + 1500,
         "payload": {"pid": 4242, "name": "powershell.exe", "operation": "write",
                     "file_path": "C:\\Users\\x\\AppData\\Local\\Temp\\a.ps1", "size": 20480},
         "detections": [], "severity": "medium"},
        {"id": "m3", "agent_id": "agent-A", "event_type": "network", "timestamp": base + 3200,
         "payload": {"pid": 4242, "name": "powershell.exe", "direction": "outbound",
                     "remote_ip": "203.0.113.9", "remote_port": 443, "protocol": "tcp",
                     "bytes_sent": 81234}, "detections": [], "severity": "high"},
    ]
    ben_events = [
        {"id": "b1", "agent_id": "agent-B", "event_type": "process", "timestamp": base + 50,
         "payload": {"pid": 1001, "name": "chrome.exe", "is_elevated": False,
                     "is_signed": True, "entropy": 5.1}, "detections": [], "severity": "info"},
        {"id": "b2", "agent_id": "agent-B", "event_type": "network", "timestamp": base + 900,
         "payload": {"pid": 1001, "name": "chrome.exe", "direction": "outbound",
                     "remote_ip": "192.168.1.10", "remote_port": 443, "protocol": "tcp",
                     "bytes_sent": 4096}, "detections": [], "severity": "info"},
    ]
    alerts = [
        {"id": "alert-1", "event_ids": ["m1", "m2", "m3"], "status": "resolved", "threat_score": 0.92},
        {"id": "alert-2", "event_ids": ["b1", "b2"], "status": "false_positive", "threat_score": 0.11},
    ]
    return mal_events + ben_events, alerts


# ---------------------------------------------------------------------------
# Validation (round-trip through the real encoder)
# ---------------------------------------------------------------------------

def validate_with_encoder(sequences: List[Dict[str, Any]], max_seq_len: int) -> Dict[str, Any]:
    """Re-encode each exported sequence with the real SequenceEncoder, asserting
    the produced schema is consumable (shape == (max_seq_len, 60))."""
    from src.models.sequence.encoder import SequenceEncoder  # noqa: E402
    enc = SequenceEncoder(max_sequence_length=max_seq_len, feature_dim=60)
    checked = 0
    for seq in sequences:
        feats, mask, lbl = enc.encode_sequence(seq["events"], label=seq.get("label"))
        assert tuple(feats.shape) == (max_seq_len, 60), \
            "bad feature shape {} for {}".format(tuple(feats.shape), seq["process_key"])
        assert tuple(mask.shape) == (max_seq_len,), "bad mask shape"
        n_real = int(mask.sum().item())
        assert n_real == min(seq["n_events"], max_seq_len), \
            "mask count {} != n_events {}".format(n_real, seq["n_events"])
        checked += 1
    return {"sequences_validated": checked, "feature_dim": 60, "max_seq_len": max_seq_len}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_export(events, alerts, max_seq_len, include_unlabeled):
    label_index = build_event_label_index(alerts)
    sequences = assemble_sequences(events, label_index, max_seq_len, include_unlabeled)
    n_mal = sum(1 for s in sequences if s["label"] == 1)
    n_ben = sum(1 for s in sequences if s["label"] == 0)
    n_unl = sum(1 for s in sequences if s["label"] is None)
    stats = {
        "events_in": len(events),
        "alerts_in": len(alerts),
        "labeled_events": len(label_index),
        "sequences_out": len(sequences),
        "malicious": n_mal,
        "benign": n_ben,
        "unlabeled": n_unl,
    }
    return sequences, stats


def main():
    ap = argparse.ArgumentParser(description="Export telemetry->label sequences (path-B prep).")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--from-postgres", action="store_true")
    src.add_argument("--from-jsonl", action="store_true")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--self-test", action="store_true",
                    help="Run synthetic fixture through export + encoder round-trip and exit.")
    ap.add_argument("--dsn", default=None, help="Postgres DSN (or env DATABASE_URL).")
    ap.add_argument("--events", default=None, help="events.jsonl path (--from-jsonl).")
    ap.add_argument("--alerts", default=None, help="alerts.jsonl path (--from-jsonl).")
    ap.add_argument("--out", default=None, help="Output JSONL path.")
    ap.add_argument("--max-seq-len", type=int, default=50)
    ap.add_argument("--include-unlabeled", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="Max events to pull (postgres).")
    args = ap.parse_args()

    if args.self_test:
        events, alerts = synthetic_fixture()
        sequences, stats = run_export(events, alerts, args.max_seq_len, include_unlabeled=False)
        val = validate_with_encoder(sequences, args.max_seq_len)
        # Hard assertions: fixture must yield exactly 1 malicious + 1 benign.
        assert stats["malicious"] == 1, "self-test expected 1 malicious, got {}".format(stats["malicious"])
        assert stats["benign"] == 1, "self-test expected 1 benign, got {}".format(stats["benign"])
        assert val["sequences_validated"] == 2, "self-test expected 2 validated sequences"
        print(json.dumps({"self_test": "PASS", "stats": stats, "validation": val}, indent=2))
        return

    if args.from_postgres:
        import os
        dsn = args.dsn or os.environ.get("DATABASE_URL")
        if not dsn:
            _eprint("ERROR: --from-postgres needs --dsn or env DATABASE_URL.")
            sys.exit(2)
        events, alerts = load_from_postgres(dsn, args.limit)
    elif args.from_jsonl:
        if not args.events or not args.alerts:
            _eprint("ERROR: --from-jsonl needs --events and --alerts.")
            sys.exit(2)
        events, alerts = load_from_jsonl(args.events, args.alerts)
    elif args.synthetic:
        events, alerts = synthetic_fixture()
    else:
        _eprint("ERROR: pick a source (--from-postgres | --from-jsonl | --synthetic) or --self-test.")
        sys.exit(2)

    sequences, stats = run_export(events, alerts, args.max_seq_len, args.include_unlabeled)

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w") as f:
            for seq in sequences:
                f.write(json.dumps(seq) + "\n")
        stats["out"] = str(outp)
    else:
        for seq in sequences:
            print(json.dumps(seq))

    _eprint(json.dumps({"export_stats": stats}, indent=2))


if __name__ == "__main__":
    main()
