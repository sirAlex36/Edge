"""15-pip range measurement for gold (XAUUSD), built on sessions.py.

Idea:
  1. Measure the high/low from midnight (EAT) up to a session's open.
  2. Put beacon levels RANGE_PIPS outside that range (high + 15 pips,
     low - 15 pips). On gold, 1 pip = 0.1 so 15 pips = 1.5 price.
  3. During the session, record every new high/low and flag the first time
     price crosses a beacon level.

`prices` everywhere is a list of (timestamp, price) tuples. Naive
timestamps are treated as EAT.
"""
from datetime import datetime, date, time, timedelta
import importlib

from session import EAT, PIP_SIZE, get_sessions, price_from_pips

RANGE_PIPS = 15


def _aware(ts: datetime) -> datetime:
    return ts.replace(tzinfo=EAT) if ts.tzinfo is None else ts.astimezone(EAT)


def measure_range(prices, start: datetime, end: datetime):
    """High and low of prices in [start, end). Returns (high, low) or None."""
    window = [p for ts, p in prices if start <= _aware(ts) < end]
    if not window:
        return None
    return max(window), min(window)


def beacon_levels(high: float, low: float, range_pips: float = RANGE_PIPS):
    """Beacon levels `range_pips` outside the measured range: (up, down)."""
    offset = price_from_pips(range_pips)
    return high + offset, low - offset


def scan_session(prices, day: date, session: str, range_pips: float = RANGE_PIPS):
    """Scan one session against the midnight-to-open range.

    Returns a dict with the reference range, beacon levels, and a list of
    events. Event kinds: 'new_high', 'new_low', 'beacon_up', 'beacon_down'.
    """
    start, end = get_sessions(day)[session]
    midnight = datetime.combine(day, time(0, 0), tzinfo=EAT)

    ref = measure_range(prices, midnight, start)
    if ref is None:
        return None
    ref_high, ref_low = ref
    beacon_up, beacon_down = beacon_levels(ref_high, ref_low, range_pips)

    events = []
    run_high, run_low = ref_high, ref_low
    up_hit = down_hit = False

    for ts, p in sorted(prices, key=lambda x: _aware(x[0])):
        t = _aware(ts)
        if not (start <= t < end):
            continue
        if p > run_high:
            run_high = p
            events.append({"ts": t, "kind": "new_high", "price": p})
        if p < run_low:
            run_low = p
            events.append({"ts": t, "kind": "new_low", "price": p})
        if not up_hit and p >= beacon_up:
            up_hit = True
            events.append({"ts": t, "kind": "beacon_up", "price": p})
        if not down_hit and p <= beacon_down:
            down_hit = True
            events.append({"ts": t, "kind": "beacon_down", "price": p})

    return {
        "session": session,
        "start": start,
        "end": end,
        "ref_high": ref_high,
        "ref_low": ref_low,
        "beacon_up": beacon_up,
        "beacon_down": beacon_down,
        "range_pips": (ref_high - ref_low) / PIP_SIZE,
        "events": events,
    }


def plot_scan(prices, scan: dict, path: str = "range_scan.png"):
    """Plot price, the reference range, beacon levels and new highs/lows."""
    try:
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
        mdates = importlib.import_module("matplotlib.dates")
    except ImportError as exc:
        raise ImportError(
            "Plotting requires matplotlib. Install it with "
            "'pip install matplotlib'."
        ) from exc

    midnight = scan["start"].replace(hour=0, minute=0, second=0, microsecond=0)
    pts = sorted(
        ((_aware(t), p) for t, p in prices if midnight <= _aware(t) < scan["end"]),
        key=lambda x: x[0],
    )
    xs, ys = [t for t, _ in pts], [p for _, p in pts]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(xs, ys, color="#555", lw=1, label="Price")
    ax.axvspan(scan["start"], scan["end"], color="#4a90d9", alpha=0.08,
               label=f'{scan["session"]} session')
    ax.axhline(scan["ref_high"], color="#2e7d32", ls="--", lw=1, label="Range high")
    ax.axhline(scan["ref_low"], color="#c62828", ls="--", lw=1, label="Range low")
    ax.axhline(scan["beacon_up"], color="#2e7d32", ls=":", lw=1.5, label="Beacon up")
    ax.axhline(scan["beacon_down"], color="#c62828", ls=":", lw=1.5, label="Beacon down")

    style = {
        "new_high": ("^", "#2e7d32", 28),
        "new_low": ("v", "#c62828", 28),
        "beacon_up": ("*", "#1b5e20", 140),
        "beacon_down": ("*", "#b71c1c", 140),
    }
    for ev in scan["events"]:
        m, c, s = style[ev["kind"]]
        ax.scatter(ev["ts"], ev["price"], marker=m, color=c, s=s, zorder=5)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=EAT))
    ax.set_xlabel("Time (EAT)")
    ax.set_ylabel("Price")
    ax.set_title(
        f'XAUUSD {scan["session"]} - {scan["range_pips"]:.0f}-pip reference range'
    )
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    # Synthetic demo data: one point per 3 minutes, a quiet night, then a
    # London-session push upward.
    import math
    day = datetime.now(EAT).date()
    start = datetime.combine(day, time(0, 0), tzinfo=EAT)
    data = []
    for i in range(0, 20 * 60, 3):
        t = start + timedelta(minutes=i)
        base = 2650 + 0.4 * math.sin(i / 40)
        if i >= 11 * 60:
            base += (i - 11 * 60) * 0.004
        data.append((t, base))

    scan = scan_session(data, day, "London")
    print(f'Range {scan["ref_low"]:.2f} - {scan["ref_high"]:.2f} '
          f'({scan["range_pips"]:.0f} pips)')
    print(f'Beacons: up {scan["beacon_up"]:.2f}, down {scan["beacon_down"]:.2f}')
    kinds = [e["kind"] for e in scan["events"]]
    print({k: kinds.count(k) for k in set(kinds)})
    print("Saved", plot_scan(data, scan))