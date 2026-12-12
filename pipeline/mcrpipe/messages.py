"""The shard message: one per shard per round, JSON in the Pub/Sub data."""

import json
from dataclasses import asdict, dataclass

from google.cloud import pubsub_v1

from .config import Config


@dataclass(frozen=True)
class ShardMessage:
    run_id: str
    idx: int
    shards: int
    round: int
    widen: str  # comma-separated confidences for --widen, or ""

    def encode(self) -> bytes:
        return json.dumps(asdict(self)).encode()

    @staticmethod
    def decode(data: bytes) -> "ShardMessage":
        d = json.loads(data)
        return ShardMessage(str(d["run_id"]), int(d["idx"]), int(d["shards"]), int(d["round"]),
                            str(d.get("widen", "")))


def publish(cfg: Config, messages: list[ShardMessage]) -> None:
    publisher = pubsub_v1.PublisherClient()
    topic = publisher.topic_path(cfg.project, cfg.topic)
    futures = [publisher.publish(topic, m.encode(), run_id=m.run_id, shard=str(m.idx))
               for m in messages]
    for f in futures:
        f.result(timeout=60)
