"""Shard worker: one Pub/Sub message in, one shard file out.

    python -m mcrpipe.worker pull   # local: streaming pull, one shard at a time
    python -m mcrpipe.worker push   # Cloud Run: HTTP endpoint for a push subscription

For each delivery the worker asks Postgres what it is:

- stale (an earlier round, or the run is over) or already done: acknowledged
  without work. Pub/Sub delivers at least once, so duplicates happen; and since
  a shard's file is a pure function of (job, shard, round), two workers that
  both run it upload the same bytes, so a race does no harm either.
- past MAX_ATTEMPTS: the shard is dead, the run fails, and the message is
  acknowledged so it stops coming back.
- otherwise: mcr_risk shard runs, the file goes to the bucket, the shard is
  done, and the message is acknowledged. If mcr_risk fails or times out the
  message is nacked and redelivered; if the worker itself dies, its lease runs
  out and Pub/Sub redelivers it to another worker.

Chaos, for demos and tests: a run's chaos map {"3": "crash"} makes shard 3's
first attempt kill the worker process ("crash") or fail ("error"); "always"
fails every attempt, so the shard ends up dead.
"""

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import blobs, db
from .config import Config
from .messages import ShardMessage


class Outcome(Enum):
    ACK = "ack"    # done, or nothing to do
    NACK = "nack"  # failed this time: deliver again


def _claim(cfg: Config, m: ShardMessage) -> tuple[Outcome | None, int, dict]:
    """Decides what the delivery is and, if it is work, marks the shard running.
    Returns (outcome if no work, attempt, run row)."""
    with db.connect(cfg) as conn, conn.transaction():
        row = conn.execute(
            "select r.status as run_status, r.round as run_round, r.job, r.chaos,"
            "       s.status, s.attempts, s.round"
            "  from shards s join runs r on r.id = s.run_id"
            " where s.run_id = %s and s.idx = %s for update of s",
            (m.run_id, m.idx)).fetchone()
        if row is None:
            print(f"unknown shard {m.run_id}/{m.idx}: dropped", flush=True)
            return Outcome.ACK, 0, {}
        if row["run_status"] in ("done", "failed") or m.round != row["run_round"]:
            return Outcome.ACK, 0, row
        if row["status"] == "done":
            db.event(conn, m.run_id, m.idx, m.round, row["attempts"], "duplicate", cfg.worker_name,
                     "already done: delivered again")
            return Outcome.ACK, 0, row
        if row["status"] == "running":
            # Delivered again while marked running: the last attempt's worker died
            # or lost its lease without reporting.
            db.event(conn, m.run_id, m.idx, m.round, row["attempts"], "lost", cfg.worker_name,
                     "no result from the last attempt (worker died or its lease ran out)")
        attempt = row["attempts"] + 1
        if attempt > cfg.max_attempts:
            conn.execute("update shards set status = 'failed' where run_id = %s and idx = %s",
                         (m.run_id, m.idx))
            db.event(conn, m.run_id, m.idx, m.round, row["attempts"], "dead", cfg.worker_name,
                     f"gave up after {row['attempts']} attempts")
            conn.execute(
                "update runs set status = 'failed', error = %s, finished_at = now()"
                " where id = %s and status not in ('done', 'failed')",
                (f"shard {m.idx} failed {row['attempts']} times", m.run_id))
            return Outcome.ACK, attempt, row
        conn.execute(
            "update shards set status = 'running', attempts = %s, worker = %s, error = null,"
            "       started_at = now(), finished_at = null"
            " where run_id = %s and idx = %s",
            (attempt, cfg.worker_name, m.run_id, m.idx))
        conn.execute("update runs set status = 'running' where id = %s and status = 'queued'",
                     (m.run_id,))
        db.event(conn, m.run_id, m.idx, m.round, attempt, "started", cfg.worker_name)
        return None, attempt, row


def _fail(cfg: Config, m: ShardMessage, attempt: int, error: str) -> Outcome:
    with db.connect(cfg) as conn, conn.transaction():
        conn.execute(
            "update shards set status = 'queued', error = %s where run_id = %s and idx = %s"
            " and status = 'running'",
            (error, m.run_id, m.idx))
        db.event(conn, m.run_id, m.idx, m.round, attempt, "failed", cfg.worker_name, error)
    print(f"shard {m.run_id}/{m.idx} attempt {attempt} failed: {error}", flush=True)
    return Outcome.NACK


def handle(cfg: Config, m: ShardMessage) -> Outcome:
    outcome, attempt, run = _claim(cfg, m)
    if outcome is not None:
        return outcome

    chaos = (run.get("chaos") or {}).get(str(m.idx))
    if chaos == "always":
        return _fail(cfg, m, attempt, "chaos: injected failure, every attempt")
    if chaos and attempt == 1:
        if chaos == "crash":
            print(f"chaos: worker dies on shard {m.idx}", flush=True)
            os._exit(70)
        if chaos == "error":
            return _fail(cfg, m, attempt, "chaos: injected failure")

    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp, "job.txt")
        out = Path(tmp, "shard.bin")
        job.write_text(run["job"])
        cmd = [cfg.mcr_risk, "shard", str(job), "--shard", f"{m.idx}/{m.shards}", "--out", str(out)]
        if cfg.threads > 0:
            cmd += ["--threads", str(cfg.threads)]
        if m.widen:
            cmd += ["--widen", m.widen]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.shard_timeout)
        except subprocess.TimeoutExpired:
            return _fail(cfg, m, attempt, f"timed out after {cfg.shard_timeout:g} s")
        seconds = time.monotonic() - t0
        if p.returncode != 0:
            return _fail(cfg, m, attempt, f"mcr_risk exit {p.returncode}: {p.stderr.strip()[-500:]}")
        name = blobs.shard_object(m.run_id, m.round, m.idx)
        try:
            blobs.bucket(cfg).blob(name).upload_from_filename(str(out))
        except Exception as e:  # noqa: BLE001: any upload failure is a retry
            return _fail(cfg, m, attempt, f"upload failed: {e}")
        size = out.stat().st_size

    with db.connect(cfg) as conn, conn.transaction():
        conn.execute(
            "update shards set status = 'done', object = %s, bytes = %s, seconds = %s,"
            "       finished_at = now(), error = null"
            " where run_id = %s and idx = %s and round = %s",
            (name, size, seconds, m.run_id, m.idx, m.round))
        db.event(conn, m.run_id, m.idx, m.round, attempt, "done", cfg.worker_name,
                 f"{seconds:.2f} s, {size} bytes")
    print(f"shard {m.run_id}/{m.idx} done in {seconds:.2f} s", flush=True)
    return Outcome.ACK


def _safe_handle(cfg: Config, data: bytes) -> Outcome:
    try:
        return handle(cfg, ShardMessage.decode(data))
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"bad message, dropped: {e}", flush=True)
        return Outcome.ACK
    except Exception as e:  # noqa: BLE001: database or storage down: try again later
        print(f"error handling message: {e!r}", flush=True)
        return Outcome.NACK


ACK_DEADLINE = 10  # seconds: how long a dead worker's shard waits before redelivery
HEARTBEAT = 4      # seconds between lease extensions while a shard runs


def pull(cfg: Config) -> None:
    """One message at a time, by synchronous pull. (Streaming pull hands a client
    a batch and holds the extra messages, even with flow control at 1: one worker
    then takes every shard, and if it dies they all wait for their leases.)
    While a shard runs, a heartbeat thread keeps extending its lease; if the
    worker dies the heartbeat stops and the shard comes back in ACK_DEADLINE."""
    import threading

    from google.api_core.exceptions import DeadlineExceeded, NotFound
    from google.cloud import pubsub_v1

    subscriber = pubsub_v1.SubscriberClient()
    path = subscriber.subscription_path(cfg.project, cfg.subscription)

    while True:  # until `coordinator init` (or Terraform) has made the subscription
        try:
            subscriber.get_subscription(subscription=path)
            break
        except NotFound:
            print(f"worker {cfg.worker_name}: waiting for {path}", flush=True)
            time.sleep(2)

    def extend(ack_id: str, seconds: int) -> None:
        subscriber.modify_ack_deadline(
            request={"subscription": path, "ack_ids": [ack_id], "ack_deadline_seconds": seconds})

    print(f"worker {cfg.worker_name}: pulling {path}", flush=True)
    while True:
        try:
            resp = subscriber.pull(request={"subscription": path, "max_messages": 1}, timeout=30)
        except DeadlineExceeded:
            continue
        if not resp.received_messages:
            time.sleep(0.2)
            continue
        received = resp.received_messages[0]
        stop = threading.Event()

        def heartbeat(ack_id: str = received.ack_id) -> None:
            while not stop.wait(HEARTBEAT):
                try:
                    extend(ack_id, ACK_DEADLINE)
                except Exception as e:  # noqa: BLE001: the lease may lapse; redelivery is safe
                    print(f"heartbeat failed: {e!r}", flush=True)

        beat = threading.Thread(target=heartbeat, daemon=True)
        beat.start()
        try:
            outcome = _safe_handle(cfg, received.message.data)
        finally:
            stop.set()
            beat.join()
        if outcome is Outcome.ACK:
            subscriber.acknowledge(request={"subscription": path, "ack_ids": [received.ack_id]})
        else:
            extend(received.ack_id, 0)  # nack: deliver again now


def push(cfg: Config) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                data = base64.b64decode(json.loads(body)["message"]["data"])
            except (ValueError, KeyError, TypeError):
                self.send_response(400)
                self.end_headers()
                return
            ok = _safe_handle(cfg, data) is Outcome.ACK
            self.send_response(204 if ok else 500)
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    port = int(os.environ.get("PORT", "8080"))
    print(f"worker {cfg.worker_name}: push endpoint on :{port}", flush=True)
    ThreadingHTTPServer(("", port), Handler).serve_forever()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pull"
    {"pull": pull, "push": push}[mode](Config())
