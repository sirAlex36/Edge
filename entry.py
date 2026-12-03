"""Trade entry logic for gold (XAUUSD) on 3-minute bars.

A trade is only produced when ALL of these hold:
  1. Breakout: price crossed a beacon level (from range_beacon.scan_session)
     during the session.
  2. Clear trend: the impulse leg (swing origin -> swing extreme) has a slope
     of at least `min_angle` degrees in the breakout direction, and volume on
     that leg is not weaker than before it (checked only if volume exists).
  3. Pullback to value: price retraces at least 50% of the leg - into DISCOUNT
     for buys, PREMIUM for sells - but not deeper than `max_retrace`.
  4. Entry level: the entry is tagged with the deepest retracement level the
     pullback reached (0.5 / 0.618 / 0.705 / 0.786), and fires on the first bar
     that closes back in the trend direction (rejection).
  5. Risk/reward is at least `min_rr`.
"""
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from session import EAT, PIP_SIZE, price_from_pips

BAR_MINUTES = 3
FIB_LADDER = [0.5, 0.618, 0.705, 0.786]

DEFAULTS = {
    "lookback_bars": 40,      # bars before the breakout searched for the swing origin
    "min_leg_pips": 30,       # ignore tiny legs (30 pips = 3.0 price)
    "min_retrace": 0.5,       # 0.5 = equilibrium; beyond it = discount/premium
    "max_retrace": 0.786,     # deeper than this and the setup is invalid
    "min_angle": 30.0,        # minimum slope of the impulse leg, in degrees
    "pips_per_bar_45": 5.0,   # pips per 3-min bar that counts as 45 degrees
    "min_leg_bars": 5,        # impulse must span at least this many bars
    "volume_factor": 1.0,     # leg volume avg >= factor * pre-leg avg
    "sl_buffer_pips": 5,      # stop beyond the pullback extreme
    "tp_extension": 0.0,      # 0 = target the swing extreme; 0.272 = 1.272 ext.
    "min_rr": 2.0,
}


@dataclass
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None


def to_bars(prices, minutes: int = BAR_MINUTES):
    """Build OHLC bars from (timestamp, price) ticks, bucketed in EAT."""
    buckets = {}
    for ts, p in sorted(prices, key=lambda x: x[0]):
        t = ts.replace(tzinfo=EAT) if ts.tzinfo is None else ts.astimezone(EAT)
        mins = t.hour * 60 + t.minute
        start = t.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            minutes=(mins // minutes) * minutes
        )
        b = buckets.get(start)
        if b is None:
            buckets[start] = Bar(start, p, p, p, p)
        else:
            b.high, b.low, b.close = max(b.high, p), min(b.low, p), p
    return [buckets[k] for k in sorted(buckets)]


def trend_angle(closes, pips_per_bar_45: float) -> float:
    """Signed slope of a least-squares line through closes, in degrees."""
    n = len(closes)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(closes) / n
    num = sum((i - mx) * (c - my) for i, c in enumerate(closes))
    den = sum((i - mx) ** 2 for i in range(n))
    slope_pips = (num / den) / PIP_SIZE
    return math.degrees(math.atan(slope_pips / pips_per_bar_45))


def _no(reason: str) -> dict:
    return {"trade": None, "reason": reason}


def find_trade(bars, scan: dict, cfg: Optional[dict] = None) -> dict:
    """Look for a valid entry after a beacon breakout. Returns a dict with
    either {"trade": order_dict} or {"trade": None, "reason": ...}."""
    c = {**DEFAULTS, **(cfg or {})}
    if not scan:
        return _no("no range scan")

    events = scan.get("events")
    if not isinstance(events, list):
        return _no("invalid range scan")
    ev = next(
        (
            event
            for event in events
            if isinstance(event, dict)
            and event.get("kind") in ("beacon_up", "beacon_down")
        ),
        None,
    )
    if ev is None:
        return _no("no breakout past a beacon level")
    s = 1 if ev["kind"] == "beacon_up" else -1  # +1 buy, -1 sell

    bo = max((i for i, b in enumerate(bars) if b.ts <= ev["ts"]), default=-1)
    if bo < 0:
        return _no("breakout bar not found")

    # Swing origin: lowest low (buy) / highest high (sell) before the breakout.
    lb = max(0, bo - c["lookback_bars"])
    window = range(lb, bo + 1)
    if s == 1:
        o_idx = min(window, key=lambda i: bars[i].low)
        origin = bars[o_idx].low
        extreme, e_idx = bars[bo].high, bo
    else:
        o_idx = max(window, key=lambda i: bars[i].high)
        origin = bars[o_idx].high
        extreme, e_idx = bars[bo].low, bo

    pb_depth, pb_extreme = 0.0, None

    for i in range(bo + 1, len(bars)):
        b = bars[i]
        if b.ts >= scan["end"]:
            break

        # Leg is still extending: move the swing extreme, reset the pullback.
        if (s == 1 and b.high > extreme) or (s == -1 and b.low < extreme):
            extreme = b.high if s == 1 else b.low
            e_idx, pb_depth, pb_extreme = i, 0.0, None
            continue

        leg = s * (extreme - origin)
        if leg / PIP_SIZE < c["min_leg_pips"]:
            continue

        adverse = (extreme - b.low) if s == 1 else (b.high - extreme)
        pb_depth = max(pb_depth, adverse / leg)
        if s == 1:
            pb_extreme = b.low if pb_extreme is None else min(pb_extreme, b.low)
        else:
            pb_extreme = b.high if pb_extreme is None else max(pb_extreme, b.high)

        if pb_depth > c["max_retrace"]:
            return _no(f"pullback too deep ({pb_depth:.2f} of the leg)")
        if pb_depth < c["min_retrace"]:
            continue  # not yet in discount/premium

        # Rejection: bar closes back in the trend direction.
        rejected = (b.close > b.open) if s == 1 else (b.close < b.open)
        if not rejected:
            continue

        # --- Clear-trend checks on the impulse leg -------------------------
        seg = bars[min(o_idx, e_idx): max(o_idx, e_idx) + 1]
        if len(seg) < c["min_leg_bars"]:
            return _no("impulse leg too short to call a trend")
        angle = trend_angle([x.close for x in seg], c["pips_per_bar_45"])
        if s * angle < c["min_angle"]:
            return _no(f"trend not clear (slope {angle:.0f} deg)")

        pre = bars[max(0, o_idx - len(seg)): o_idx]
        if pre and all(x.volume is not None for x in seg + pre):
            leg_vol = sum(x.volume for x in seg) / len(seg)
            pre_vol = sum(x.volume for x in pre) / len(pre)
            if leg_vol < c["volume_factor"] * pre_vol:
                return _no("volume weaker on the breakout leg")

        # --- Levels ---------------------------------------------------------
        level = max(f for f in FIB_LADDER if f <= pb_depth + 1e-9)
        entry = b.close
        sl = pb_extreme - s * price_from_pips(c["sl_buffer_pips"])
        tp = extreme + s * c["tp_extension"] * leg
        risk, reward = s * (entry - sl), s * (tp - entry)
        if risk <= 0 or reward <= 0:
            return _no("entry is already past stop or target")
        rr = reward / risk
        if rr < c["min_rr"]:
            return _no(f"risk/reward too low ({rr:.1f})")

        return {
            "trade": {
                "side": "buy" if s == 1 else "sell",
                "time": b.ts,
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp": round(tp, 2),
                "sl_pips": round(risk / PIP_SIZE, 1),
                "tp_pips": round(reward / PIP_SIZE, 1),
                "rr": round(rr, 2),
                "fib_level": level,
                "zone": "discount" if s == 1 else "premium",
                "swing_origin": round(origin, 2),
                "swing_extreme": round(extreme, 2),
                "leg_pips": round(leg / PIP_SIZE, 1),
                "trend_angle": round(angle, 1),
            }
        }

    return _no("no pullback entry before the session ended")


def place_order(order: dict, broker=None) -> dict:
    """Send the order to `broker(order)` if one is supplied; otherwise only
    log it (paper mode). Nothing is sent to a real account by default."""
    if broker is None:
        print(f'[PAPER] {order["side"].upper()} XAUUSD @ {order["entry"]} '
              f'SL {order["sl"]} TP {order["tp"]} (RR {order["rr"]})')
        return {**order, "status": "paper"}
    return {**order, "status": "sent", "broker_response": broker(order)}


if __name__ == "__main__":
    # Synthetic demo: quiet night, London breakout up, pullback, resumption.
    from datetime import time
    from range import scan_session

    day = datetime.now(EAT).date()
    midnight = datetime.combine(day, time(0, 0), tzinfo=EAT)
    ticks = []
    for m in range(0, 16 * 60):
        if m < 660:
            p = 2650 + 0.4 * math.sin(m / 40)
        elif m < 780:
            p = 2650 + (m - 660) * 14 / 120
        elif m < 870:
            p = 2664 - (m - 780) * 0.1
        else:
            p = 2655 + (m - 870) * 0.14
        p += 0.15 * math.sin(m * 1.7)
        ticks.append((midnight + timedelta(minutes=m), p))

    scan = scan_session(ticks, day, "London")
    result = find_trade(to_bars(ticks), scan)
    if result["trade"]:
        for k, v in result["trade"].items():
            print(f"{k:14s} {v}")
        place_order(result["trade"])
    else:
        print("No trade:", result["reason"])