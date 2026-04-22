"""
Clock ported verbatim from OASIS (camel-ai/oasis — oasis/clock/clock.py),
plus a lightweight hourly activity vector helper.

Real time t → simulated time (start + k * (t - real_start)).  Also exposes
an `activated_now(profile)` helper that probabilistically activates an
agent given its 24-dim hourly vector and the current simulated hour.
"""
import random
from datetime import datetime, timedelta
from typing import Sequence


class Clock:
    """Sandbox clock: one real second maps to `k` simulated seconds."""

    def __init__(self, k: int = 60):
        self.k = k
        self.real_start = datetime.now()
        self.sim_start = datetime.now()
        self.time_step = 0

    def now(self) -> datetime:
        elapsed = datetime.now() - self.real_start
        return self.sim_start + timedelta(seconds=elapsed.total_seconds() * self.k)

    def hour(self) -> int:
        return self.now().hour

    def step(self, n: int = 1):
        self.time_step += n

    def time_transfer(self, now_time: datetime, start_time: datetime) -> datetime:
        return start_time + timedelta(
            seconds=(now_time - self.real_start).total_seconds() * self.k
        )


def activated_now(hourly_vec: Sequence[float], clock: Clock,
                  rng: random.Random = None) -> bool:
    """Probabilistic activation based on the agent's 24-dim activity vector.

    OASIS uses a user's historical hourly post frequency; we accept a plain
    list of 24 floats in [0, 1] for simplicity.
    """
    rng = rng or random
    if len(hourly_vec) != 24:
        raise ValueError("hourly_vec must be length 24")
    p = max(0.0, min(1.0, float(hourly_vec[clock.hour()])))
    return rng.random() < p
