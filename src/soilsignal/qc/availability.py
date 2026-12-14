"""Shared elapsed-time rule and deterministic replay availability monitor."""

from dataclasses import dataclass


def exceeds_gap_limit(elapsed_seconds, limit_seconds):
    """The product threshold is strict; equality is still within the limit."""
    return elapsed_seconds > limit_seconds


@dataclass
class AvailabilityMonitor:
    threshold_seconds: float
    last_valid: float | None = None
    stale: bool = False

    def update(self, now: float, *, valid_sample: bool = False) -> str | None:
        """At a shared instant, deliver a valid sample before checking for stale."""
        if valid_sample:
            recovering = self.stale
            self.last_valid = now
            self.stale = False
            return "RECOVERED" if recovering else None
        if (
            not self.stale
            and self.last_valid is not None
            and exceeds_gap_limit(now - self.last_valid, self.threshold_seconds)
        ):
            self.stale = True
            return "STALE"
        return None
