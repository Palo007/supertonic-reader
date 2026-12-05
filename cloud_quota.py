# -*- coding: utf-8 -*-
"""A monthly character counter that refuses before a cloud bill can start.

Google Cloud Text-to-Speech has a free allowance per month and charges for
every character past it, automatically, once billing is on. Google itself has
no hard cap: a budget only sends an e-mail, and the "disable billing" recipe
runs on notifications that arrive late. This app is the only thing that holds
the key, so the one limit that really holds is the one it keeps itself.

Three rules make it hold:

- **Reserve before sending.** The characters are counted before the request
  leaves, never after the audio comes back. A request that fails still counts:
  Google may have billed it, and over-counting costs nothing.
- **Fail closed.** A counter file that cannot be read is NOT treated as zero.
  A wiped or half-written file that silently restarted the month at 0 is
  exactly how a free tier turns into a bill. The app refuses until a human
  looks.
- **Count in Google's month.** Google's billing month is Pacific Time. The
  counter books each request into the month at UTC-8 AND the month at UTC-7,
  so during the hour where PST and PDT disagree a request is counted in both
  months, never in neither.

Each voice tier has its own free pool, so each tier has its own limit.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

#: Google's free characters per month, per voice tier. Where Google's own pages
#: disagree (WaveNet: 1 M on the product page, 4 M in the pricing table) the
#: smaller number is used.
FREE_PER_MONTH = {
    "chirp3-hd": 1_000_000,
    "wavenet": 1_000_000,
    "neural2": 1_000_000,
    "standard": 4_000_000,
}

#: The share of the free pool the app lets itself use. The rest is margin for
#: anything the counter cannot see (a test call from the Cloud console, a
#: rounding rule on Google's side).
DEFAULT_SHARE = 0.9


class QuotaExceeded(RuntimeError):
    """This request would go past the free limit. Nothing was sent."""


class QuotaUnreadable(RuntimeError):
    """The counter file exists but cannot be trusted, so nothing is sent."""


def billing_months(now: datetime | None = None) -> tuple[str, ...]:
    """The Pacific-Time month(s) this moment belongs to, as "YYYY-MM"."""
    now = now or datetime.now(timezone.utc)
    months = {(now - timedelta(hours=h)).strftime("%Y-%m") for h in (7, 8)}
    return tuple(sorted(months))


class MonthlyQuota:
    """Per-tier, per-month character counter stored in one JSON file.

    File shape: `{"2026-10": {"chirp3-hd": 12345}, ...}`. Old months are kept;
    they are a few bytes each and are the only local record of what was spent.
    """

    def __init__(self, path: Path, share: float = DEFAULT_SHARE,
                 free: dict[str, int] | None = None, clock=None):
        self.path = Path(path)
        self.share = share
        self.free = dict(FREE_PER_MONTH if free is None else free)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()

    def limit(self, tier: str) -> int:
        return int(self.free.get(tier, 0) * self.share)

    def _read(self) -> dict:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise QuotaUnreadable(f"cannot read {self.path.name}: {exc}") from exc
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise QuotaUnreadable(
                f"{self.path.name} is damaged; fix or delete it by hand "
                f"(deleting it restarts this month at 0)") from exc
        if not isinstance(data, dict):
            raise QuotaUnreadable(f"{self.path.name} is not a JSON object")
        return data

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def reserve(self, tier: str, chars: int) -> None:
        """Book `chars` against `tier`, or raise and book nothing."""
        if chars <= 0:
            return
        limit = self.limit(tier)
        if limit <= 0:
            raise QuotaExceeded(f"voice tier {tier!r} has no free allowance; blocked")
        with self._lock:
            data = self._read()
            months = billing_months(self._clock())
            for month in months:
                used = int(data.get(month, {}).get(tier, 0))
                if used + chars > limit:
                    raise QuotaExceeded(
                        f"Google {tier} free limit reached for {month}: "
                        f"{used:,} of {limit:,} characters used, this needs "
                        f"{chars:,} more. Nothing was sent.")
            for month in months:
                row = data.setdefault(month, {})
                row[tier] = int(row.get(tier, 0)) + chars
            self._write(data)

    def usage(self) -> dict:
        """This month's use per tier, for the settings page."""
        with self._lock:
            data = self._read()
        month = billing_months(self._clock())[-1]
        row = data.get(month, {})
        return {
            "month": month,
            "tiers": {t: {"used": int(row.get(t, 0)), "limit": self.limit(t),
                          "free": self.free[t]} for t in self.free},
        }


# --------------------------------------------------------------------------
# Gemini API speech: a count of REQUESTS per Pacific day, per model
# --------------------------------------------------------------------------

def billing_days(now: datetime | None = None) -> tuple[str, ...]:
    """The Pacific-Time day(s) this moment belongs to, as "YYYY-MM-DD".

    Same rule as `billing_months`: count in both PST and PDT, so the hour
    where they disagree is never counted in neither day."""
    now = now or datetime.now(timezone.utc)
    return tuple(sorted({(now - timedelta(hours=h)).strftime("%Y-%m-%d")
                         for h in (7, 8)}))


class DailyLimitReached(QuotaExceeded):
    """Every allowed model is used up for today. Nothing was sent.

    `pause_job` tells `jobs.py` to pause the job and keep its finished parts,
    instead of calling it an error. The free requests come back at midnight
    Pacific time, which is 9:00 in Slovakia."""

    pause_job = True


class DailyRequests:
    """Per-model, per-day request counter for the Gemini API free tier.

    Gemini's free tier is counted in requests, not characters: about 10 a day
    per speech model. Same three rules as `MonthlyQuota`: book before
    sending, count a failed request too, and fail closed on a bad file.
    File shape: `{"2026-11-08": {"gemini-3.8-flash-tts": 3}, ...}`; the last
    14 days are kept.
    """

    def __init__(self, path: Path, limit: int = 10, clock=None):
        self.path = Path(path)
        self.limit = int(limit)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._month = MonthlyQuota(self.path)      # borrow its fail-closed I/O

    def _days(self) -> tuple[str, ...]:
        return billing_days(self._clock())

    def left(self, model: str) -> int:
        with self._lock:
            data = self._month._read()
        return max(0, self.limit - max(int(data.get(d, {}).get(model, 0))
                                       for d in self._days()))

    def reserve(self, model: str) -> None:
        """Book one request for `model`, or raise and book nothing."""
        with self._lock:
            data = self._month._read()
            days = self._days()
            for day in days:
                used = int(data.get(day, {}).get(model, 0))
                if used + 1 > self.limit:
                    raise QuotaExceeded(
                        f"{model}: {used} of {self.limit} free requests used "
                        f"today. Nothing was sent.")
            for day in days:
                row = data.setdefault(day, {})
                row[model] = int(row.get(model, 0)) + 1
            self._month._write({k: data[k] for k in sorted(data)[-14:]})

    def mark_used_up(self, model: str) -> None:
        """Google said the day is over for `model`: trust Google, not our count."""
        with self._lock:
            data = self._month._read()
            for day in self._days():
                data.setdefault(day, {})[model] = self.limit
            self._month._write({k: data[k] for k in sorted(data)[-14:]})

    def usage(self, models) -> dict:
        with self._lock:
            data = self._month._read()
        days = self._days()
        return {"day": days[-1], "limit": self.limit,
                "used": {m: max(int(data.get(d, {}).get(m, 0)) for d in days)
                         for m in models}}
