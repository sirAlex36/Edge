
"""
Trading Sessions Module
-----------------------
London and New York trading sessions expressed in Nairobi time (EAT).

Features:
- Automatic daylight-saving adjustments for London and New York.
- Nairobi timezone (EAT, UTC+3) throughout the year.
- Active trading session detection.
- Session high and low calculations.
- XAUUSD pip-to-price conversions.

Gold convention used:
1 pip = 0.1 price movement.
15 pips = 1.5 price movement.
"""

from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from typing import Iterable, Optional


# ============================================================
# TIMEZONE CONFIGURATION
# ============================================================

EAT = ZoneInfo("Africa/Nairobi")

LONDON_TZ = ZoneInfo("Europe/London")
NEW_YORK_TZ = ZoneInfo("America/New_York")


# ============================================================
# XAUUSD PIP CONFIGURATION
# ============================================================

# Gold: 1 pip = 0.1 price movement
PIP_SIZE = 0.1


def pips(price_move: float) -> float:
    """
    Convert raw XAUUSD price movement into pips.

    Example:
        1.5 price movement = 15 pips
    """
    return price_move / PIP_SIZE


def price_from_pips(n_pips: float) -> float:
    """
    Convert XAUUSD pips into raw price movement.

    Example:
        15 pips = 1.5 price movement
    """
    return n_pips * PIP_SIZE


# ============================================================
# TRADING SESSION DEFINITIONS
# ============================================================

# Session definitions use each market's local timezone.
# Local market hours: 08:00 - 17:00.

SESSION_DEFS = {
    "London": (
        LONDON_TZ,
        time(8, 0),
        time(17, 0)
    ),

    "New York": (
        NEW_YORK_TZ,
        time(8, 0),
        time(17, 0)
    ),
}


# ============================================================
# GET TRADING SESSIONS
# ============================================================

def get_sessions(day: date) -> dict:
    """
    Return trading session start and end times in EAT.

    Args:
        day: Market calendar date.

    Returns:
        {
            "London": (start_datetime, end_datetime),
            "New York": (start_datetime, end_datetime)
        }

    Daylight-saving adjustments are handled automatically.

    A session ending after midnight EAT will have an end
    datetime on the following calendar date.
    """

    sessions = {}

    for name, (timezone, open_time, close_time) in SESSION_DEFS.items():

        start = datetime.combine(
            day,
            open_time,
            tzinfo=timezone
        ).astimezone(EAT)

        end = datetime.combine(
            day,
            close_time,
            tzinfo=timezone
        ).astimezone(EAT)

        sessions[name] = (start, end)

    return sessions


# ============================================================
# DETECT ACTIVE TRADING SESSIONS
# ============================================================

def active_sessions(ts: datetime) -> list:
    """
    Identify trading sessions currently open.

    Args:
        ts: Timestamp to check.
            Naive timestamps are treated as EAT.

    Returns:
        List of currently active session names.

    Checks yesterday's and today's market dates to account
    for sessions extending past midnight in EAT.
    """

    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=EAT)

    ts = ts.astimezone(EAT)

    active = []

    for day_offset in (-1, 0):

        market_day = ts.date() + timedelta(days=day_offset)

        sessions = get_sessions(market_day)

        for name, (start, end) in sessions.items():

            if start <= ts < end and name not in active:
                active.append(name)

    return active


# ============================================================
# SESSION HIGH AND LOW
# ============================================================

def session_range(
    prices: Iterable,
    day: date,
    name: str
) -> Optional[tuple]:
    """
    Calculate the highest and lowest prices within a session.

    Args:
        prices:
            Iterable of (timestamp, price) tuples.

        day:
            Market calendar date.

        name:
            Session name ("London" or "New York").

    Returns:
        (session_high, session_low)

        Returns None if no price data exists in the session.

    Naive timestamps are treated as EAT.
    Aware timestamps are converted to EAT.
    """

    if name not in SESSION_DEFS:
        raise ValueError(
            f"Unknown session: {name}. "
            f"Available sessions: {list(SESSION_DEFS.keys())}"
        )

    start, end = get_sessions(day)[name]

    session_prices = []

    for ts, price in prices:

        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=EAT)

        else:
            ts = ts.astimezone(EAT)

        if start <= ts < end:
            session_prices.append(float(price))

    if not session_prices:
        return None

    return (
        max(session_prices),
        min(session_prices)
    )


# ============================================================
# GET SESSION INFORMATION
# ============================================================

def print_sessions(day: date = None) -> None:
    """
    Print London and New York sessions in Nairobi time.
    """

    if day is None:
        day = datetime.now(EAT).date()

    print("\n========== TRADING SESSIONS ==========")
    print(f"Date: {day}")
    print("Timezone: Africa/Nairobi (EAT)\n")

    for name, (start, end) in get_sessions(day).items():

        print(
            f"{name:9s} "
            f"{start:%a %H:%M} -> "
            f"{end:%a %H:%M} EAT"
        )

    print("======================================\n")


# ============================================================
# GET CURRENT TRADING STATUS
# ============================================================

def trading_status() -> None:
    """
    Display current Nairobi time and active trading sessions.
    """

    now = datetime.now(EAT)

    active = active_sessions(now)

    print(f"Current EAT time: {now:%Y-%m-%d %H:%M:%S}")

    if active:
        print("Active sessions:", ", ".join(active))
    else:
        print("Active sessions: None")


# ============================================================
# TEST PIP CONVERSIONS
# ============================================================

def test_pip_conversion() -> None:
    """
    Display sample XAUUSD pip conversions.
    """

    print("\n========== XAUUSD PIP CONVERSION ==========")

    test_values = [5, 10, 15, 20, 30, 50, 100]

    for value in test_values:

        movement = price_from_pips(value)

        print(
            f"{value:3d} pips = "
            f"{movement:.2f} price movement"
        )

    print("===========================================\n")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    # Current Nairobi date
    today = datetime.now(EAT).date()

    # Display today's trading sessions
    print_sessions(today)

    # Display active trading sessions
    trading_status()

    # Test gold pip conversions
    test_pip_conversion()
