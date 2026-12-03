"""
XAUUSD HYPOTENUSE-BASED TREND ANALYSIS ENGINE
==============================================

Purpose:
Analyze XAUUSD price movement using geometric measurements
to identify trend direction, trendline changes, and breakouts.

CORE CONCEPT
------------

BEARISH:
    Connect successive swing highs / lower highs.
    Construct a descending resistance trendline.
    Monitor slope, angle, hypotenuse and breakout.

BULLISH:
    Connect successive swing lows / higher lows.
    Construct an ascending support trendline.
    Monitor slope, angle, hypotenuse and breakdown.

GEOMETRY
--------

Normalize time:
    X = elapsed bars / time_scale_bars

Normalize price:
    Y = price movement / ATR
    (ATR is taken at the bar that confirmed the second pivot,
    so a line keeps the same angle and hypotenuse.)

Hypotenuse:
    H = sqrt(X**2 + Y**2)

Angle:
    theta = degrees(atan2(Y, X))

BREAKOUT CONFIRMATION
---------------------

A bullish breakout requires:
    Close > descending resistance + ATR buffer

A bearish breakdown requires:
    Close < ascending support - ATR buffer

The close must cross the line; each new line is tracked separately.

STRUCTURAL REVERSAL
-------------------

Bearish -> Bullish:
    Confirmed higher low + bullish resistance breakout.

Bullish -> Bearish:
    Confirmed lower high + bearish support breakdown.

IMPORTANT
---------

Only confirmed pivots are used.
A pivot requires candles on both sides.
No future candles are used before pivot confirmation.

This module is analytical.
It does not place live trades.
"""

import math

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULTS = {

    # Swing identification
    "pivot_left": 5,
    "pivot_right": 5,

    # ATR calculation
    "atr_period": 14,

    # Geometry normalization
    "time_scale_bars": 20,

    # Breakout confirmation
    "breakout_atr": 0.25,

    # Trendline proximity
    "touch_atr": 0.15,

    # Minimum distance between trendline pivots
    "min_line_bars": 3,

    # Minimum absolute geometric angle
    "min_angle": 5.0,

    # Minimum price movement between pivots, in ATR units
    "min_geometry_y": 0.05,
}


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Pivot:

    index: int
    ts: datetime
    price: float
    kind: str

    confirmed_at: int


@dataclass
class Geometry:

    start_index: int
    end_index: int

    start_price: float
    end_price: float

    delta_bars: int
    delta_price: float

    normalized_x: float
    normalized_y: float

    hypotenuse: float
    angle: float

    slope: float


@dataclass
class Trendline:

    kind: str

    first_pivot: Pivot
    second_pivot: Pivot

    geometry: Geometry

    slope: float

    def price_at(self, index: int) -> float:
        """
        Project the trendline price at a given bar index.
        """

        return (
            self.second_pivot.price
            + self.slope * (index - self.second_pivot.index)
        )


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_config(cfg: dict):

    if cfg["pivot_left"] < 1:
        raise ValueError("pivot_left must be positive.")

    if cfg["pivot_right"] < 1:
        raise ValueError("pivot_right must be positive.")

    if cfg["atr_period"] < 1:
        raise ValueError("atr_period must be positive.")

    if cfg["time_scale_bars"] <= 0:
        raise ValueError("time_scale_bars must be positive.")

    if cfg["breakout_atr"] < 0:
        raise ValueError("breakout_atr cannot be negative.")

    if cfg["touch_atr"] < 0:
        raise ValueError("touch_atr cannot be negative.")

    if cfg["min_line_bars"] < 1:
        raise ValueError("min_line_bars must be positive.")

    if not 0 <= cfg["min_angle"] < 90:
        raise ValueError("min_angle must be between 0 and 90.")

    if cfg["min_geometry_y"] < 0:
        raise ValueError("min_geometry_y cannot be negative.")


# ============================================================
# BAR NORMALIZATION
# ============================================================

def normalize_bars(bars: list) -> list:
    """
    Accept Bar objects from trade_entry.py.

    Normalize timestamps and sort chronologically.

    Expected attributes:
        ts, open, high, low, close
    """

    if not bars:
        raise ValueError("No OHLC bars supplied.")

    result = []

    for bar in bars:
        try:
            ts = bar.ts
            open_price = float(bar.open)
            high = float(bar.high)
            low = float(bar.low)
            close = float(bar.close)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Each bar must provide numeric open, high, low, close "
                "values and a ts value."
            ) from exc

        if not isinstance(ts, datetime):
            raise ValueError("Bar timestamps must be datetime objects.")

        values = (open_price, high, low, close)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("OHLC values must be finite numbers.")

        result.append({
            "ts": ts,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
        })

    timezone_styles = {
        "naive" if bar["ts"].utcoffset() is None else "aware"
        for bar in result
    }
    if len(timezone_styles) > 1:
        raise ValueError(
            "Bar timestamps must not mix timezone-naive and timezone-aware values."
        )

    result.sort(key=lambda b: b["ts"])

    for i, bar in enumerate(result):

        if bar["high"] < max(bar["open"], bar["close"], bar["low"]):
            raise ValueError(f"Invalid high at bar {i}.")

        if bar["low"] > min(bar["open"], bar["close"], bar["high"]):
            raise ValueError(f"Invalid low at bar {i}.")

        if i > 0 and bar["ts"] <= result[i - 1]["ts"]:
            raise ValueError(
                "Bar timestamps must be unique and increasing."
            )

    return result


# ============================================================
# AVERAGE TRUE RANGE
# ============================================================

def calculate_atr(
    bars: list,
    index: int,
    period: int
) -> Optional[float]:
    """
    Calculate simple rolling ATR using historical bars only.

    True Range:
        max(
            high - low,
            abs(high - previous_close),
            abs(low - previous_close)
        )

    Returns None until sufficient data exists.
    """

    if index < period:
        return None

    true_ranges = []

    start = index - period + 1

    for i in range(start, index + 1):

        current = bars[i]

        previous_close = bars[i - 1]["close"]

        tr = max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close)
        )

        true_ranges.append(tr)

    return sum(true_ranges) / period


# ============================================================
# CONFIRMED SWING HIGH
# ============================================================

def is_swing_high(
    bars: list,
    index: int,
    left: int,
    right: int
) -> bool:
    """
    Identify a confirmed swing high.

    The candidate must be higher than the candles
    on its left and at least as high as those on its right.

    The right-side candles must already exist.
    """

    if index < left or index + right >= len(bars):
        return False

    price = bars[index]["high"]

    left_prices = [bars[i]["high"] for i in range(index - left, index)]

    right_prices = [
        bars[i]["high"] for i in range(index + 1, index + right + 1)
    ]

    return price > max(left_prices) and price >= max(right_prices)


# ============================================================
# CONFIRMED SWING LOW
# ============================================================

def is_swing_low(
    bars: list,
    index: int,
    left: int,
    right: int
) -> bool:
    """
    Identify a confirmed swing low.

    The candidate must be lower than candles
    on its left and at least as low as those on its right.
    """

    if index < left or index + right >= len(bars):
        return False

    price = bars[index]["low"]

    left_prices = [bars[i]["low"] for i in range(index - left, index)]

    right_prices = [
        bars[i]["low"] for i in range(index + 1, index + right + 1)
    ]

    return price < min(left_prices) and price <= min(right_prices)


# ============================================================
# PIVOT REGISTRATION
# ============================================================

def confirm_pivots(
    bars: list,
    current_index: int,
    cfg: dict,
    highs: list,
    lows: list
):
    """
    Confirm pivots using only candles available
    at current_index.

    A candidate pivot becomes available only after
    pivot_right candles have closed.
    """

    candidate = current_index - cfg["pivot_right"]

    if candidate < cfg["pivot_left"]:
        return

    if is_swing_high(
        bars, candidate, cfg["pivot_left"], cfg["pivot_right"]
    ):

        highs.append(Pivot(
            index=candidate,
            ts=bars[candidate]["ts"],
            price=bars[candidate]["high"],
            kind="high",
            confirmed_at=current_index
        ))

    if is_swing_low(
        bars, candidate, cfg["pivot_left"], cfg["pivot_right"]
    ):

        lows.append(Pivot(
            index=candidate,
            ts=bars[candidate]["ts"],
            price=bars[candidate]["low"],
            kind="low",
            confirmed_at=current_index
        ))


# ============================================================
# HYPOTENUSE GEOMETRY
# ============================================================

def calculate_geometry(
    first: Pivot,
    second: Pivot,
    atr: float,
    cfg: dict
) -> Geometry:
    """
    Calculate normalized geometric measurements.

    X:
        Time distance normalized by time_scale_bars.

    Y:
        Price distance normalized by ATR.

    H:
        Hypotenuse of the normalized coordinates.

    Angle:
        Signed angle of the geometric movement.

    Slope:
        Raw price movement per bar.
    """

    if atr <= 0:
        raise ValueError("ATR must be positive.")

    delta_bars = second.index - first.index

    if delta_bars <= 0:
        raise ValueError("Second pivot must occur after first pivot.")

    delta_price = second.price - first.price

    x = delta_bars / cfg["time_scale_bars"]

    y = delta_price / atr

    return Geometry(
        start_index=first.index,
        end_index=second.index,
        start_price=first.price,
        end_price=second.price,
        delta_bars=delta_bars,
        delta_price=delta_price,
        normalized_x=x,
        normalized_y=y,
        hypotenuse=math.hypot(x, y),
        angle=math.degrees(math.atan2(y, x)),
        slope=delta_price / delta_bars
    )


# ============================================================
# BUILD BEARISH RESISTANCE TRENDLINE
# ============================================================

def build_resistance(
    highs: list,
    atr: float,
    cfg: dict
) -> Optional[Trendline]:
    """
    Connect the two latest confirmed swing highs.

    A valid bearish resistance line requires:
        1. Two confirmed highs.
        2. Sufficient time separation.
        3. A lower second high.
        4. Sufficient normalized price displacement and angle.
    """

    if len(highs) < 2 or atr is None or atr <= 0:
        return None

    first, second = highs[-2:]

    if second.index - first.index < cfg["min_line_bars"]:
        return None

    if second.price >= first.price:
        return None

    geometry = calculate_geometry(first, second, atr, cfg)

    if abs(geometry.normalized_y) < cfg["min_geometry_y"]:
        return None

    if abs(geometry.angle) < cfg["min_angle"]:
        return None

    return Trendline(
        kind="bearish_resistance",
        first_pivot=first,
        second_pivot=second,
        geometry=geometry,
        slope=geometry.slope
    )


# ============================================================
# BUILD BULLISH SUPPORT TRENDLINE
# ============================================================

def build_support(
    lows: list,
    atr: float,
    cfg: dict
) -> Optional[Trendline]:
    """
    Connect the two latest confirmed swing lows.

    A valid bullish support line requires:
        1. Two confirmed lows.
        2. Sufficient time separation.
        3. A higher second low.
        4. Sufficient normalized price displacement and angle.
    """

    if len(lows) < 2 or atr is None or atr <= 0:
        return None

    first, second = lows[-2:]

    if second.index - first.index < cfg["min_line_bars"]:
        return None

    if second.price <= first.price:
        return None

    geometry = calculate_geometry(first, second, atr, cfg)

    if geometry.normalized_y < cfg["min_geometry_y"]:
        return None

    if abs(geometry.angle) < cfg["min_angle"]:
        return None

    return Trendline(
        kind="bullish_support",
        first_pivot=first,
        second_pivot=second,
        geometry=geometry,
        slope=geometry.slope
    )


# ============================================================
# STRUCTURAL TREND CLASSIFICATION
# ============================================================

def market_structure(highs: list, lows: list) -> str:
    """
    Classify market structure using confirmed pivots.

    Bullish:
        Higher highs AND higher lows.

    Bearish:
        Lower highs AND lower lows.

    Otherwise:
        Neutral / mixed.
    """

    if len(highs) < 2 or len(lows) < 2:
        return "neutral"

    previous_high, latest_high = highs[-2:]

    previous_low, latest_low = lows[-2:]

    if (
        latest_high.price > previous_high.price
        and latest_low.price > previous_low.price
    ):
        return "bullish"

    if (
        latest_high.price < previous_high.price
        and latest_low.price < previous_low.price
    ):
        return "bearish"

    return "neutral"


# ============================================================
# ANGLE CHANGE
# ============================================================

def angle_change(
    previous: Optional[float],
    current: Optional[float]
) -> Optional[float]:
    """
    Calculate change in geometric angle.

    Positive:
        Angle increased.

    Negative:
        Angle decreased.

    None:
        No previous measurement.
    """

    if previous is None or current is None:
        return None

    return current - previous


# ============================================================
# MAIN HYPOTENUSE STRATEGY ENGINE
# ============================================================

def analyze(bars: list, cfg: Optional[dict] = None) -> dict:
    """
    Analyze historical OHLC bars.

    Returns:
        {
            "pivots": {},
            "geometry": [],
            "events": [],
            "latest": {},
            "market_structure": str
        }

    Events:
        resistance_touch
        support_touch
        bullish_breakout
        bearish_breakdown
        bullish_reversal
        bearish_reversal
        angle_change

    No live orders are generated.
    """

    settings = {**DEFAULTS, **(cfg or {})}

    validate_config(settings)

    bars = normalize_bars(bars)

    if len(bars) < (
        settings["atr_period"]
        + settings["pivot_left"]
        + settings["pivot_right"]
        + 2
    ):
        raise ValueError(
            "Insufficient bars for ATR and pivot analysis."
        )

    highs = []
    lows = []

    events = []
    geometry_history = []

    previous_resistance_angle = None
    previous_support_angle = None

    previous_resistance_pair = None
    previous_support_pair = None

    previous_above_resistance = False
    previous_below_support = False

    for i in range(len(bars)):

        # ----------------------------------------------------
        # STEP 1: CONFIRM AVAILABLE PIVOTS
        # ----------------------------------------------------

        confirm_pivots(bars, i, settings, highs, lows)

        # ----------------------------------------------------
        # STEP 2: CALCULATE ATR
        # ----------------------------------------------------

        atr = calculate_atr(bars, i, settings["atr_period"])

        if atr is None or atr <= 0:
            continue

        current = bars[i]

        # ----------------------------------------------------
        # STEP 3: BUILD GEOMETRIC TRENDLINES
        # ATR is fixed at the second pivot's confirmation bar.
        # ----------------------------------------------------

        resistance = None
        support = None

        if highs:

            resistance = build_resistance(
                highs,
                calculate_atr(
                    bars, highs[-1].confirmed_at, settings["atr_period"]
                ),
                settings
            )

        if lows:

            support = build_support(
                lows,
                calculate_atr(
                    bars, lows[-1].confirmed_at, settings["atr_period"]
                ),
                settings
            )

        # ----------------------------------------------------
        # STEP 4: MEASURE RESISTANCE GEOMETRY
        # ----------------------------------------------------

        resistance_price = None
        resistance_angle = None
        resistance_hypotenuse = None

        if resistance:

            resistance_price = resistance.price_at(i)
            resistance_angle = resistance.geometry.angle
            resistance_hypotenuse = resistance.geometry.hypotenuse

            pair = (
                resistance.first_pivot.index,
                resistance.second_pivot.index
            )

            if pair != previous_resistance_pair:

                change = angle_change(
                    previous_resistance_angle,
                    resistance_angle
                )

                if change is not None and change != 0:

                    events.append({
                        "index": i,
                        "ts": current["ts"],
                        "kind": "angle_change",
                        "line": "resistance",
                        "angle": resistance_angle,
                        "change": change
                    })

                # New line: was the previous close already beyond it?
                previous_above_resistance = (
                    bars[i - 1]["close"]
                    > resistance.price_at(i - 1)
                    + settings["breakout_atr"] * atr
                )

                previous_resistance_pair = pair

            previous_resistance_angle = resistance_angle

        # ----------------------------------------------------
        # STEP 5: MEASURE SUPPORT GEOMETRY
        # ----------------------------------------------------

        support_price = None
        support_angle = None
        support_hypotenuse = None

        if support:

            support_price = support.price_at(i)
            support_angle = support.geometry.angle
            support_hypotenuse = support.geometry.hypotenuse

            pair = (
                support.first_pivot.index,
                support.second_pivot.index
            )

            if pair != previous_support_pair:

                change = angle_change(
                    previous_support_angle,
                    support_angle
                )

                if change is not None and change != 0:

                    events.append({
                        "index": i,
                        "ts": current["ts"],
                        "kind": "angle_change",
                        "line": "support",
                        "angle": support_angle,
                        "change": change
                    })

                previous_below_support = (
                    bars[i - 1]["close"]
                    < support.price_at(i - 1)
                    - settings["breakout_atr"] * atr
                )

                previous_support_pair = pair

            previous_support_angle = support_angle

        # ----------------------------------------------------
        # STEP 6: MEASURE DISTANCE FROM TRENDLINES
        # ----------------------------------------------------

        resistance_distance = None
        support_distance = None

        if resistance_price is not None:
            resistance_distance = current["close"] - resistance_price

        if support_price is not None:
            support_distance = current["close"] - support_price

        # ----------------------------------------------------
        # STEP 7: IDENTIFY TRENDLINE TOUCHES
        # The wick reaches the line; the close does not break it.
        # ----------------------------------------------------

        tolerance = settings["touch_atr"] * atr

        if (
            resistance_price is not None
            and current["high"] >= resistance_price - tolerance
            and current["close"] >= resistance_price - tolerance
            and current["close"] <= resistance_price + tolerance
        ):

            events.append({
                "index": i,
                "ts": current["ts"],
                "kind": "resistance_touch",
                "price": current["high"],
                "line_price": resistance_price
            })

        if (
            support_price is not None
            and current["low"] <= support_price + tolerance
            and current["close"] <= support_price + tolerance
            and current["close"] >= support_price - tolerance
        ):

            events.append({
                "index": i,
                "ts": current["ts"],
                "kind": "support_touch",
                "price": current["low"],
                "line_price": support_price
            })

        # ----------------------------------------------------
        # STEP 8: BREAKOUT CONFIRMATION
        # ----------------------------------------------------

        bullish_breakout = False
        bearish_breakdown = False

        if resistance_price is not None:

            above_resistance = (
                current["close"]
                > resistance_price + settings["breakout_atr"] * atr
            )

            bullish_breakout = (
                above_resistance
                and not previous_above_resistance
            )

            if bullish_breakout:

                events.append({
                    "index": i,
                    "ts": current["ts"],
                    "kind": "bullish_breakout",
                    "close": current["close"],
                    "line_price": resistance_price,
                    "distance_atr": resistance_distance / atr,
                    "angle": resistance_angle,
                    "hypotenuse": resistance_hypotenuse
                })

            previous_above_resistance = above_resistance

        if support_price is not None:

            below_support = (
                current["close"]
                < support_price - settings["breakout_atr"] * atr
            )

            bearish_breakdown = (
                below_support
                and not previous_below_support
            )

            if bearish_breakdown:

                events.append({
                    "index": i,
                    "ts": current["ts"],
                    "kind": "bearish_breakdown",
                    "close": current["close"],
                    "line_price": support_price,
                    "distance_atr": support_distance / atr,
                    "angle": support_angle,
                    "hypotenuse": support_hypotenuse
                })

            previous_below_support = below_support

        # ----------------------------------------------------
        # STEP 9: CHECK STRUCTURAL REVERSALS
        # ----------------------------------------------------

        structure = market_structure(highs, lows)

        if bullish_breakout:

            if len(lows) >= 2 and lows[-1].price > lows[-2].price:

                events.append({
                    "index": i,
                    "ts": current["ts"],
                    "kind": "bullish_reversal",
                    "confirmation": "higher_low_and_breakout",
                    "structure": structure
                })

        if bearish_breakdown:

            if len(highs) >= 2 and highs[-1].price < highs[-2].price:

                events.append({
                    "index": i,
                    "ts": current["ts"],
                    "kind": "bearish_reversal",
                    "confirmation": "lower_high_and_breakdown",
                    "structure": structure
                })

        # ----------------------------------------------------
        # STEP 10: SAVE GEOMETRIC HISTORY
        # ----------------------------------------------------

        geometry_history.append({
            "index": i,
            "ts": current["ts"],
            "atr": atr,
            "structure": structure,
            "resistance": resistance_price,
            "resistance_angle": resistance_angle,
            "resistance_hypotenuse": resistance_hypotenuse,
            "support": support_price,
            "support_angle": support_angle,
            "support_hypotenuse": support_hypotenuse,
            "resistance_distance": resistance_distance,
            "support_distance": support_distance,
        })

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    latest = geometry_history[-1] if geometry_history else None

    return {
        "pivots": {
            "highs": [asdict(p) for p in highs],
            "lows": [asdict(p) for p in lows]
        },
        "geometry": geometry_history,
        "events": events,
        "latest": latest,
        "market_structure": market_structure(highs, lows),
        "configuration": settings
    }


# ============================================================
# EVENT SUMMARY
# ============================================================

def print_summary(result: dict):
    """
    Display the latest geometric analysis.
    """

    print("\n========== HYPOTENUSE STRATEGY ==========")

    print("Market structure:", result["market_structure"])

    latest = result["latest"]

    if latest is None:
        print("Insufficient data for geometry.")
        return

    print("\nLATEST GEOMETRY")
    print("Timestamp:", latest["ts"])
    print("ATR:", round(latest["atr"], 3))

    if latest["resistance_angle"] is not None:

        print("\nBEARISH RESISTANCE")
        print("Angle:", round(latest["resistance_angle"], 2))
        print("Hypotenuse:", round(latest["resistance_hypotenuse"], 4))
        print("Projected price:", round(latest["resistance"], 2))

    if latest["support_angle"] is not None:

        print("\nBULLISH SUPPORT")
        print("Angle:", round(latest["support_angle"], 2))
        print("Hypotenuse:", round(latest["support_hypotenuse"], 4))
        print("Projected price:", round(latest["support"], 2))

    print("\nEVENT COUNTS")

    counts = {}

    for event in result["events"]:
        kind = event["kind"]
        counts[kind] = counts.get(kind, 0) + 1

    for kind, count in counts.items():
        print(f"{kind}: {count}")

    print("=========================================\n")


# ============================================================
# OPTIONAL CSV EXPORT
# ============================================================

def export_geometry(
    result: dict,
    path: str = "hypotenuse_geometry.csv"
):
    """
    Export geometric measurements to CSV.
    """

    import csv

    rows = result["geometry"]

    if not rows:
        raise ValueError("No geometry data to export.")

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))

        writer.writeheader()

        writer.writerows(rows)

    return path


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("Hypotenuse Strategy Engine initialized.")
    print("Waiting for OHLC price data.")
    print("Import analyze(bars) to process historical data.")
    print("Example:")
    print("result = analyze(bars)")
    print("print_summary(result)")