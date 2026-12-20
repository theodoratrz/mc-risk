"""Coordinator: submits a run as shard messages, waits, merges, stores the report.

    python -m mcrpipe.coordinator init
    python -m mcrpipe.coordinator submit JOB --shards K [--name N] [--chaos JSON]
                                             [--no-wait] [--verify]
    python -m mcrpipe.coordinator wait RUN_ID [--verify]
    python -m mcrpipe.coordinator backtest [--prices CSV] [--window 250] [--json OUT]
                                           [--no-db] ...

`init` creates the tables, the topic, the pull subscription and the bucket
(locally; on GCP Terraform makes them). `submit` records the run, uploads the
job, publishes one message per shard and, unless --no-wait, waits for the
shards, merges their files with mcr_risk merge and stores the report. If the
merge says a pivot missed (exit 3), every shard runs again with the widened
plan (a new round), as mcr_risk run does in one machine. --verify also runs
the job in one process here and checks the merged report has the same bits.

`backtest` runs the VaR backtest of mcrpipe/backtest.py on a price history
(by default the Federal Reserve H.10 FX snapshot in data/fx/), stores it for
the API, and with --json also writes it for the dashboard's offline mode.

This is what the nightly Dagster job will call.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from . import backtest as bt
from . import blobs, db, report
from .config import Config
from .messages import ShardMessage, publish

POLL_SECONDS = 0.5


def init(cfg: Config) -> None:
    from google.api_core.exceptions import AlreadyExists
    from google.cloud import pubsub_v1

    print("tables:", "created" if db.apply_schema(cfg) else "already there")
    publisher = pubsub_v1.PublisherClient()
    subscriber = pubsub_v1.SubscriberClient()
    topic = publisher.topic_path(cfg.project, cfg.topic)
    sub = subscriber.subscription_path(cfg.project, cfg.subscription)
    try:
        publisher.create_topic(name=topic)
        print("topic: created", topic)
    except AlreadyExists:
        print("topic: already there")
    try:
        # A short ack deadline so a dead worker's shard comes back quickly; the
        # worker heartbeat keeps extending it while a live worker is busy.
        subscriber.create_subscription(name=sub, topic=topic, ack_deadline_seconds=10)  # worker.ACK_DEADLINE
        print("subscription: created", sub)
    except AlreadyExists:
        print("subscription: already there")
    blobs.ensure_bucket(cfg)
    print("bucket:", cfg.bucket)


def submit(cfg: Config, job_path: Path, shards: int, name: str | None, chaos: dict) -> str:
    job = job_path.read_text()
    paths, seed = report.job_value(job, "paths"), report.job_value(job, "seed")
    if paths is None or seed is None:
        raise SystemExit(f"{job_path}: the job needs paths and seed")
    with db.connect(cfg) as conn, conn.transaction():
        run_id = str(conn.execute(
            "insert into runs (name, job, paths, seed, shards, chaos)"
            " values (%s, %s, %s, %s, %s, %s) returning id",
            (name or job_path.stem, job, int(paths), int(seed), shards, db.jsonb(chaos)),
        ).fetchone()["id"])
        conn.cursor().executemany(
            "insert into shards (run_id, idx) values (%s, %s)", [(run_id, i) for i in range(shards)])
    blobs.bucket(cfg).blob(blobs.job_object(run_id)).upload_from_string(job)
    publish(cfg, [ShardMessage(run_id, i, shards, 0, "") for i in range(shards)])
    print(f"run {run_id}: {shards} shards queued", flush=True)
    return run_id


def _progress(cfg: Config, run_id: str) -> tuple[dict, dict[str, int]]:
    with db.connect(cfg) as conn:
        run = conn.execute("select * from runs where id = %s", (run_id,)).fetchone()
        if run is None:
            raise SystemExit(f"no run {run_id}")
        counts = {r["status"]: r["n"] for r in conn.execute(
            "select status, count(*) as n from shards where run_id = %s and round = %s"
            " group by status", (run_id, run["round"]))}
    return run, counts


def _merge(cfg: Config, run: dict) -> subprocess.CompletedProcess:
    run_id, round_ = str(run["id"]), run["round"]
    bucket = blobs.bucket(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp, "job.txt")
        job.write_text(run["job"])
        files = []
        for i in range(run["shards"]):
            f = Path(tmp, f"shard-{i:04d}.bin")
            bucket.blob(blobs.shard_object(run_id, round_, i)).download_to_filename(str(f))
            files.append(str(f))
        cmd = [cfg.mcr_risk, "merge", str(job), *files]
        if run["widen"]:
            cmd += ["--widen", run["widen"]]
        return subprocess.run(cmd, capture_output=True, text=True)


def _store(cfg: Config, run_id: str, rep: report.Report) -> None:
    with db.connect(cfg) as conn, conn.transaction():
        conn.execute(
            "insert into reports (run_id, paths, mean, mean_hex, variance, variance_hex,"
            " std_error, std_error_hex, shift_components, tail_values_kept, raw)"
            " values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (run_id, rep.paths, rep.mean.value, rep.mean.hex, rep.variance.value,
             rep.variance.hex, rep.std_error.value, rep.std_error.hex, rep.shift_components,
             rep.tail_values_kept, rep.raw))
        conn.cursor().executemany(
            "insert into tails (run_id, confidence, size, var, var_hex, cvar, cvar_hex)"
            " values (%s, %s, %s, %s, %s, %s, %s)",
            [(run_id, t.confidence, t.size, t.var.value, t.var.hex, t.cvar.value, t.cvar.hex)
             for t in rep.tails])
        conn.execute("update runs set status = 'done', finished_at = now() where id = %s",
                     (run_id,))


def _fail_run(cfg: Config, run_id: str, error: str) -> None:
    with db.connect(cfg) as conn:
        conn.execute("update runs set status = 'failed', error = %s, finished_at = now()"
                     " where id = %s", (error, run_id))


def wait(cfg: Config, run_id: str, timeout: float = 3600) -> str:
    """Waits for the run's shards, merges, stores; returns the report text."""
    t0 = time.monotonic()
    last = None
    while True:
        run, counts = _progress(cfg, run_id)
        line = (f"round {run['round']}: " +
                ", ".join(f"{counts.get(s, 0)} {s}" for s in ("queued", "running", "done", "failed")))
        if line != last:
            print(f"  {time.monotonic() - t0:6.1f} s  {line}", flush=True)
            last = line
        if run["status"] == "failed":
            raise SystemExit(f"run {run_id} failed: {run['error']}")
        if run["status"] == "done":
            with db.connect(cfg) as conn:
                return conn.execute("select raw from reports where run_id = %s",
                                    (run_id,)).fetchone()["raw"]
        if counts.get("done", 0) == run["shards"]:
            break
        if time.monotonic() - t0 > timeout:
            raise SystemExit(f"run {run_id}: timed out waiting for shards")
        time.sleep(POLL_SECONDS)

    with db.connect(cfg) as conn:
        conn.execute("update runs set status = 'merging' where id = %s", (run_id,))
    p = _merge(cfg, run)
    if p.returncode == 3:
        widen = report.widen_list(p.stderr)
        if widen is None:
            _fail_run(cfg, run_id, f"merge missed but gave no --widen list: {p.stderr.strip()}")
            raise SystemExit(p.stderr)
        round_ = run["round"] + 1
        print(f"  the plan missed; round {round_} with --widen {widen}", flush=True)
        with db.connect(cfg) as conn, conn.transaction():
            conn.execute("update runs set round = %s, widen = %s, status = 'running' where id = %s",
                         (round_, widen, run_id))
            conn.execute(
                "update shards set round = %s, status = 'queued', attempts = 0, worker = null,"
                " object = null, bytes = null, seconds = null, error = null,"
                " started_at = null, finished_at = null where run_id = %s", (round_, run_id))
        publish(cfg, [ShardMessage(run_id, i, run["shards"], round_, widen)
                      for i in range(run["shards"])])
        return wait(cfg, run_id, timeout - (time.monotonic() - t0))
    if p.returncode != 0:
        _fail_run(cfg, run_id, f"merge exit {p.returncode}: {p.stderr.strip()[-500:]}")
        raise SystemExit(f"merge failed ({p.returncode}): {p.stderr}")
    _store(cfg, run_id, report.parse(p.stdout))
    print(f"  {time.monotonic() - t0:6.1f} s  merged", flush=True)
    return p.stdout


def verify(cfg: Config, run_id: str, merged: str) -> bool:
    """Runs the job in one process and compares the reports' bits."""
    with db.connect(cfg) as conn:
        job = conn.execute("select job from runs where id = %s", (run_id,)).fetchone()["job"]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp, "job.txt")
        f.write_text(job)
        p = subprocess.run([cfg.mcr_risk, "single", str(f)], capture_output=True, text=True,
                           check=True)
    same = p.stdout == merged
    with db.connect(cfg) as conn:
        conn.execute("update reports set verified = %s where run_id = %s", (same, run_id))
    print("verify: the sharded report is", "bit-identical to one process" if same
          else "DIFFERENT from one process")
    return same


FX_SNAPSHOT = "data/fx/h10_daily_2021-12-01_2026-11-30.csv"


def default_prices() -> Path:
    """The snapshot next to the package (the image) or at the repository root."""
    here = Path(__file__).resolve().parent.parent
    for base in (here, here.parent):
        if (base / FX_SNAPSHOT).exists():
            return base / FX_SNAPSHOT
    raise SystemExit(f"no {FX_SNAPSHOT}; pass --prices")


def backtest_json(result: bt.Backtest, name: str, data_file: str) -> dict:
    """The backtest as the dashboard's offline mode reads it (src/data/mock)."""
    return {
        "id": "snapshot", "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name, "dataFile": data_file, "dataSha256": result.sha256,
        "assets": result.names, "notional": result.notional, "window": result.window,
        "confidence": result.confidence, "paths": result.paths, "seed": str(result.seed),
        "models": [{
            **{"model": s["model"].upper(), "days": s["days"], "breaches": s["breaches"],
               "expected": s["expected"], "kupiecP": s["kupiec_p"],
               "last250Breaches": s["last250_breaches"], "zone": s["zone"].upper()},
            "series": [{"date": d.date, "var": round(d.var, 2), "pnl": round(d.pnl, 2),
                        "breach": d.breach} for d in m.days],
        } for m, s in ((m, result.summary(m)) for m in result.models)],
    }


def store_backtest(cfg: Config, result: bt.Backtest, name: str, data_file: str) -> str:
    with db.connect(cfg) as conn, conn.transaction():
        bid = str(conn.execute(
            "insert into backtests (name, data_file, data_sha256, assets, notional, window_days,"
            " confidence, paths, seed) values (%s, %s, %s, %s, %s, %s, %s, %s, %s) returning id",
            (name, data_file, result.sha256, result.names, result.notional, result.window,
             result.confidence, result.paths, result.seed)).fetchone()["id"])
        cur = conn.cursor()
        for m in result.models:
            s = result.summary(m)
            cur.execute(
                "insert into backtest_models (backtest_id, model, days, breaches, expected,"
                " kupiec_p, last250_breaches, zone) values (%s, %s, %s, %s, %s, %s, %s, %s)",
                (bid, m.model, s["days"], s["breaches"], s["expected"], s["kupiec_p"],
                 s["last250_breaches"], s["zone"]))
            cur.executemany(
                "insert into backtest_days (backtest_id, model, day, var, pnl, breach)"
                " values (%s, %s, %s, %s, %s, %s)",
                [(bid, m.model, d.date, d.var, d.pnl, d.breach) for d in m.days])
    return bid


def run_backtest(cfg: Config, a: argparse.Namespace) -> None:
    prices_path = a.prices or default_prices()
    prices = bt.read_prices(prices_path, {s for s in a.per_usd.split(",") if s})
    print(f"backtest: {prices_path.name}, {len(prices.dates)} dates, {' '.join(prices.names)};"
          f" {a.window}-day window, VaR {a.confidence:g}, {a.paths} paths a day", flush=True)

    def progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            print(f"  {done}/{total} days", flush=True)

    result = bt.run(prices, window=a.window, confidence=a.confidence, notional=a.notional,
                    paths=a.paths, seed=a.seed, mcr_risk=cfg.mcr_risk, jobs=a.jobs,
                    progress=progress)
    first, last = result.models[0].days[0].date, result.models[0].days[-1].date
    print(f"tested {first} to {last}")
    for m in result.models:
        s = result.summary(m)
        print(f"  {s['model']:<10} {s['breaches']:>3} breaches in {s['days']} days"
              f" (expected {s['expected']:.1f}), Kupiec p = {s['kupiec_p']:.3g};"
              f" last 250 days: {s['last250_breaches']}, {s['zone']}")
    name = a.name or f"fx-h10 {a.window}d"
    if a.json:
        a.json.write_text(json.dumps(backtest_json(result, name, prices_path.name),
                                     separators=(",", ":")) + "\n")
        print("wrote", a.json)
    if not a.no_db:
        print("stored backtest", store_backtest(cfg, result, name, prices_path.name))


def main() -> None:
    ap = argparse.ArgumentParser(prog="mcrpipe.coordinator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    s = sub.add_parser("submit")
    s.add_argument("job", type=Path)
    s.add_argument("--shards", type=int, required=True)
    s.add_argument("--name")
    s.add_argument("--chaos", type=json.loads, default={},
                   help='e.g. \'{"3": "crash", "5": "error"}\'')
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--verify", action="store_true")
    w = sub.add_parser("wait")
    w.add_argument("run_id")
    w.add_argument("--verify", action="store_true")
    b = sub.add_parser("backtest")
    b.add_argument("--prices", type=Path, help=f"price CSV (default {FX_SNAPSHOT})")
    b.add_argument("--per-usd", default="JPY,CHF,CAD,SEK",
                   help="columns quoted per USD, to invert (default: H.10's)")
    b.add_argument("--window", type=int, default=250)
    b.add_argument("--confidence", type=float, default=0.99)
    b.add_argument("--notional", type=float, default=1e6)
    b.add_argument("--paths", type=int, default=200_000)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--jobs", type=int, default=4, help="mcr_risk processes at a time")
    b.add_argument("--name")
    b.add_argument("--json", type=Path, help="also write it as JSON here")
    b.add_argument("--no-db", action="store_true", help="do not store it in Postgres")
    a = ap.parse_args()

    cfg = Config()
    if a.cmd == "init":
        init(cfg)
        return
    if a.cmd == "backtest":
        run_backtest(cfg, a)
        return
    run_id = a.run_id if a.cmd == "wait" else submit(cfg, a.job, a.shards, a.name, a.chaos)
    if a.cmd == "submit" and a.no_wait:
        print(run_id)
        return
    text = wait(cfg, run_id)
    print(text, end="")
    if a.verify and not verify(cfg, run_id, text):
        sys.exit(1)


if __name__ == "__main__":
    main()
