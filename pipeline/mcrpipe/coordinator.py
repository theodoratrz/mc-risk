"""Coordinator: submits a run as shard messages, waits, merges, stores the report.

    python -m mcrpipe.coordinator init
    python -m mcrpipe.coordinator submit JOB --shards K [--name N] [--chaos JSON]
                                             [--no-wait] [--verify]
    python -m mcrpipe.coordinator wait RUN_ID [--verify]

`init` creates the tables, the topic, the pull subscription and the bucket
(locally; on GCP Terraform makes them). `submit` records the run, uploads the
job, publishes one message per shard and, unless --no-wait, waits for the
shards, merges their files with mcr_risk merge and stores the report. If the
merge says a pivot missed (exit 3), every shard runs again with the widened
plan (a new round), as mcr_risk run does in one machine. --verify also runs
the job in one process here and checks the merged report has the same bits.

This is what the nightly Dagster job will call.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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
    print("verify: the sharded report is", "bit-identical to one process" if same
          else "DIFFERENT from one process")
    return same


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
    a = ap.parse_args()

    cfg = Config()
    if a.cmd == "init":
        init(cfg)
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
