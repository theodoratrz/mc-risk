"""Shard files and job files in Cloud Storage (or fake-gcs-server locally, via
STORAGE_EMULATOR_HOST, which the client library honours)."""

import os

from google.auth.credentials import AnonymousCredentials
from google.cloud import storage

from .config import Config


def client(cfg: Config) -> storage.Client:
    if os.environ.get("STORAGE_EMULATOR_HOST"):
        return storage.Client(project=cfg.project, credentials=AnonymousCredentials())
    return storage.Client(project=cfg.project)


def bucket(cfg: Config) -> storage.Bucket:
    return client(cfg).bucket(cfg.bucket)


def ensure_bucket(cfg: Config) -> None:
    c = client(cfg)
    if c.lookup_bucket(cfg.bucket) is None:
        c.create_bucket(cfg.bucket)


def job_object(run_id: str) -> str:
    return f"runs/{run_id}/job.txt"


def shard_object(run_id: str, round_: int, idx: int) -> str:
    return f"runs/{run_id}/round-{round_}/shard-{idx:04d}.bin"
