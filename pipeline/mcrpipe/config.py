"""Settings, from the environment. The same code runs against the local
emulators (PUBSUB_EMULATOR_HOST, STORAGE_EMULATOR_HOST set) and against GCP."""

import os
import socket
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Config:
    project: str = field(default_factory=lambda: _env("GCP_PROJECT", "mc-risk-local"))
    topic: str = field(default_factory=lambda: _env("SHARD_TOPIC", "shards"))
    subscription: str = field(default_factory=lambda: _env("SHARD_SUBSCRIPTION", "shards-workers"))
    bucket: str = field(default_factory=lambda: _env("SHARD_BUCKET", "mc-risk-shards"))
    database_url: str = field(
        default_factory=lambda: _env("DATABASE_URL", "postgresql://mcr:mcr@localhost:5432/mcr"))
    mcr_risk: str = field(default_factory=lambda: _env("MCR_RISK", "mcr_risk"))
    # A shard that fails this many times is given up on (dead), and its run fails.
    max_attempts: int = field(default_factory=lambda: int(_env("MAX_ATTEMPTS", "3")))
    # Seconds a shard may run before the worker kills it and lets it be redelivered.
    shard_timeout: float = field(default_factory=lambda: float(_env("SHARD_TIMEOUT", "540")))
    threads: int = field(default_factory=lambda: int(_env("SHARD_THREADS", "0")))  # 0: all cores
    worker_name: str = field(default_factory=lambda: _env("WORKER_NAME", socket.gethostname()))
