"""Parses the report mcr_risk prints (single, merge, run: all the same format).

    pnl.count 2000000
    pnl.mean 0x1.f59a18f12166fp+0 1.9593825901696638
    pnl.variance 0x1.27032a610fdd1p+9 590.02473080896937
    mean_std_error 0x1.19690bf827b8cp-6 0.017175924004387208
    tail 0.98999999999999999 size 20000
      var 0x1.aa5256146e2c2p+5 53.290203246700472
      cvar 0x1.e7644e09cb6ccp+5 60.923976971169026
    shift_components 0
    tail_values_kept 25435

Values come from the hex, which is exact; the decimal is only for reading.
"""

import re
from dataclasses import dataclass, field


@dataclass
class Value:
    hex: str

    @property
    def value(self) -> float:
        return float.fromhex(self.hex)


@dataclass
class Tail:
    confidence: float
    size: int
    var: Value
    cvar: Value


@dataclass
class Report:
    paths: int
    mean: Value
    variance: Value
    std_error: Value
    shift_components: int
    tail_values_kept: int
    tails: list[Tail] = field(default_factory=list)
    raw: str = ""


def parse(text: str) -> Report:
    fields: dict[str, str] = {}
    tails: list[Tail] = []
    lines = [l for l in text.splitlines() if l.strip()]
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if parts[0] == "tail":
            if len(parts) != 4 or parts[2] != "size" or i + 2 >= len(lines):
                raise ValueError(f"bad tail line: {lines[i]!r}")
            var, cvar = lines[i + 1].split(), lines[i + 2].split()
            if var[0] != "var" or cvar[0] != "cvar":
                raise ValueError(f"tail without var and cvar at line {i + 1}")
            tails.append(Tail(float(parts[1]), int(parts[3]), Value(var[1]), Value(cvar[1])))
            i += 3
            continue
        fields[parts[0]] = parts[1]
        i += 1
    try:
        return Report(
            paths=int(fields["pnl.count"]),
            mean=Value(fields["pnl.mean"]),
            variance=Value(fields["pnl.variance"]),
            std_error=Value(fields["mean_std_error"]),
            shift_components=int(fields["shift_components"]),
            tail_values_kept=int(fields["tail_values_kept"]),
            tails=tails,
            raw=text,
        )
    except KeyError as e:
        raise ValueError(f"report has no {e.args[0]}") from None


_WIDEN = re.compile(r"--widen (\S+) and merge")


def widen_list(stderr: str) -> str | None:
    """The --widen list mcr_risk merge prints when the plan missed (exit 3)."""
    m = _WIDEN.search(stderr)
    return m.group(1) if m else None


def job_value(job: str, key: str) -> str | None:
    """The value of `key` in a job file (the first word after it)."""
    for line in job.splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) >= 2 and parts[0] == key:
            return parts[1]
    return None
