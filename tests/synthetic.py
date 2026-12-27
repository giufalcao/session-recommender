"""Made-up shop sessions. People browse a group of items and then buy the item after the last one."""

import json
import sys
from pathlib import Path

import numpy as np

ITEMS = 300
ITEMS_PER_GROUP = 10
FIRST_TIMESTAMP_S = 1_660_000_000
DAYS = 28


def write_raw_events(path: Path, sessions: int = 3000, seed: int = 0) -> Path:
    random = np.random.default_rng(seed)
    starts = np.sort(random.integers(0, DAYS * 86_400, sessions))
    lines = []
    for session, start in enumerate(starts):
        group = min(int(random.exponential(6)), ITEMS // ITEMS_PER_GROUP - 1)
        seconds = np.cumsum(random.integers(1, 5000, 2 + random.poisson(6)))
        item, events = int(random.integers(ITEMS)), []
        for second in seconds:
            buys = random.random() < 0.3
            if buys:
                item = (item + 1) % ITEMS
            elif random.random() < 0.8:
                item = int(group * ITEMS_PER_GROUP + random.integers(ITEMS_PER_GROUP))
            else:
                item = int(random.integers(ITEMS))
            event_type = str(random.choice(["carts", "orders"], p=[0.6, 0.4])) if buys else "clicks"
            events.append(
                {"aid": item, "ts": int((FIRST_TIMESTAMP_S + start + second) * 1000), "type": event_type}
            )
        lines.append(json.dumps({"session": session, "events": events}))
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    write_raw_events(Path(sys.argv[1]), sessions=20_000)
