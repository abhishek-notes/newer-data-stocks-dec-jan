#!/usr/bin/env python3
"""
Market Truth Extraction - High-Speed Single Day Processing
============================================================

Extracts market truths from Bank Nifty options data using Polars + Numba.

Truths Extracted:
1. Burst events (3-factor detection)
2. Liquidity events (pull/replenish)
3. Per-second state vectors (RV, OBI, spread, depth)
4. Regime classification (8 states)

Usage:
    python extract_market_truths.py --date 2025-08-01 --underlying BANKNIFTY

Output (saved to same data directory):
    - truths_BANKNIFTY_2025-08-01.parquet  (per-second features + state)
    - bursts_BANKNIFTY_2025-08-01.parquet  (burst events)
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional
from datetime import datetime, time
import polars as pl
import numpy as np
from numba import njit
import argparse
import time as time_mod

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED")

STRIKE_STEPS = {'NIFTY': 50, 'BANKNIFTY': 100}

# Burst detection parameters by DTE bucket (BANKNIFTY)
BURST_PARAMS = {
    0: {'B_points': 20, 'B_step': 6, 'k1': 1.6, 'k2': 1.2, 'end_points': 5},
    2: {'B_points': 25, 'B_step': 8, 'k1': 1.8, 'k2': 1.3, 'end_points': 6},
    4: {'B_points': 35, 'B_step': 10, 'k1': 2.0, 'k2': 1.4, 'end_points': 8},
    6: {'B_points': 45, 'B_step': 12, 'k1': 2.2, 'k2': 1.5, 'end_points': 10},
}

# Liquidity detection
PULL_DROP_PCT = 0.35   # 35% drop = pull
REPLENISH_RISE_PCT = 0.25   # 25% rise = replenish
VOL_SMALL = 5   # Minimal volume threshold

# ============================================================================
# NUMBA OPTIMIZED FUNCTIONS
# ============================================================================

@njit(cache=True)
def compute_log_returns(prices: np.ndarray) -> np.ndarray:
    """Compute log returns: ln(p_t / p_{t-1})"""
    n = len(prices)
    returns = np.zeros(n)
    for i in range(1, n):
        if prices[i-1] > 0:
            returns[i] = np.log(prices[i] / prices[i-1])
    return returns


@njit(cache=True)
def compute_rv_windows(returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute RV_10, RV_30, RV_120 for all timestamps
    Using RMS volatility: sqrt(mean(r^2))
    """
    n = len(returns)
    rv_10 = np.zeros(n)
    rv_30 = np.zeros(n)
    rv_120 = np.zeros(n)
    
    for i in range(n):
        # RV_10
        if i >= 10:
            sum_sq = 0.0
            for j in range(i-9, i+1):
                sum_sq += returns[j] ** 2
            rv_10[i] = np.sqrt(sum_sq / 10)
        
        # RV_30
        if i >= 30:
            sum_sq = 0.0
            for j in range(i-29, i+1):
                sum_sq += returns[j] ** 2
            rv_30[i] = np.sqrt(sum_sq / 30)
        
        # RV_120
        if i >= 120:
            sum_sq = 0.0
            for j in range(i-119, i+1):
                sum_sq += returns[j] ** 2
            rv_120[i] = np.sqrt(sum_sq / 120)
    
    return rv_10, rv_30, rv_120


@njit(cache=True)
def detect_bursts(
    spots: np.ndarray,
    rv_10: np.ndarray,
    rv_120: np.ndarray,
    B_points: float,
    B_step: float,
    k1: float,
    k2: float,
    end_points: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    3-factor burst detection
    
    Returns:
        burst_start: 1 if burst starts at this second
        burst_end: 1 if burst ends at this second
        in_burst: 1 if currently in a burst
    """
    n = len(spots)
    burst_start = np.zeros(n, dtype=np.int8)
    burst_end = np.zeros(n, dtype=np.int8)
    in_burst_arr = np.zeros(n, dtype=np.int8)
    
    in_burst = False
    
    for t in range(120, n):
        if not in_burst:
            # Check burst start conditions
            
            # A: Displacement (moved >= B_points in last 10s)
            displacement = abs(spots[t] - spots[t-10])
            cond_a = displacement >= B_points
            
            # B: Volatility expansion (RV_10 > k1 * RV_120)
            cond_b = rv_120[t] > 0 and rv_10[t] > k1 * rv_120[t]
            
            # C: Acceleration (max step in last 3s >= B_step)
            max_step = 0.0
            for i in range(3):
                step = abs(spots[t-i] - spots[t-i-1])
                if step > max_step:
                    max_step = step
            cond_c = max_step >= B_step
            
            if cond_a and cond_b and cond_c:
                in_burst = True
                burst_start[t] = 1
        else:
            # Check burst end conditions
            
            # Recent movement small
            recent_move = abs(spots[t] - spots[t-5])
            cond_end_1 = recent_move < end_points
            
            # Vol contracted
            cond_end_2 = rv_120[t] > 0 and rv_10[t] < k2 * rv_120[t]
            
            if cond_end_1 and cond_end_2:
                in_burst = False
                burst_end[t] = 1
        
        if in_burst:
            in_burst_arr[t] = 1
    
    return burst_start, burst_end, in_burst_arr


@njit(cache=True)
def detect_pull_replenish(
    bid_depth: np.ndarray,
    ask_depth: np.ndarray,
    spread: np.ndarray,
    vol_delta: np.ndarray,
    p_drop: float,
    p_rise: float,
    vol_small: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect pull and replenish events
    
    Pull: depth drops 35%+ without trades, spread widens
    Replenish: depth rises 25%+, spread stable/tightens
    """
    n = len(spread)
    pull_event = np.zeros(n, dtype=np.int8)
    replenish_event = np.zeros(n, dtype=np.int8)
    
    for t in range(1, n):
        bid_prev = bid_depth[t-1]
        ask_prev = ask_depth[t-1]
        
        if bid_prev > 0:
            bid_chg = (bid_depth[t] - bid_prev) / bid_prev
        else:
            bid_chg = 0.0
        
        if ask_prev > 0:
            ask_chg = (ask_depth[t] - ask_prev) / ask_prev
        else:
            ask_chg = 0.0
        
        v = vol_delta[t]
        spread_widened = spread[t] > spread[t-1]
        spread_ok = spread[t] <= spread[t-1]
        
        # Pull: depth drops significantly without trades
        bid_pull = (bid_chg <= -p_drop) and (v <= vol_small) and spread_widened
        ask_pull = (ask_chg <= -p_drop) and (v <= vol_small) and spread_widened
        if bid_pull or ask_pull:
            pull_event[t] = 1
        
        # Replenish: depth increases with stable spread
        bid_replenish = (bid_chg >= p_rise) and spread_ok
        ask_replenish = (ask_chg >= p_rise) and spread_ok
        if bid_replenish or ask_replenish:
            replenish_event[t] = 1
    
    return pull_event, replenish_event


@njit(cache=True)
def classify_market_states(
    rv_10: np.ndarray,
    rv_30: np.ndarray,
    rv_120: np.ndarray,
    obi: np.ndarray,
    spread: np.ndarray,
    in_burst: np.ndarray,
    pull_events: np.ndarray,
    replenish_events: np.ndarray
) -> np.ndarray:
    """
    Classify each second into one of 8 market states:
    
    0: Unknown
    1: Quiet Chop
    2: Fragile Chop
    3: Liquidity Vacuum
    4: Aggressive Trend
    5: Forced Hedging / Gamma Cascade
    6: Fear Spike
    7: Fear Exhaustion
    8: No-Trade Zone
    """
    n = len(rv_10)
    states = np.zeros(n, dtype=np.int8)
    
    # Rolling counts for pull/replenish (last 30s)
    for t in range(30, n):
        # Count recent pulls and replenishes
        recent_pulls = 0
        recent_replenishes = 0
        for i in range(t-29, t+1):
            recent_pulls += pull_events[i]
            recent_replenishes += replenish_events[i]
        
        # Vol compression check
        vol_compression = (rv_10[t] < rv_30[t]) and (rv_30[t] < rv_120[t])
        vol_expansion = (rv_10[t] > rv_30[t]) and (rv_30[t] > rv_120[t])
        
        # OBI balance
        obi_balanced = abs(obi[t]) < 0.20
        obi_extreme = abs(obi[t]) > 0.40
        
        # Flicker regime (HFT churn)
        flicker = (recent_pulls >= 5) and (recent_replenishes >= 5)
        
        # Classify state
        if in_burst[t] == 1:
            # In a burst - could be trend or fear
            if obi[t] < -0.30:  # Strong sell imbalance
                states[t] = 6  # Fear Spike
            else:
                states[t] = 4  # Aggressive Trend
        
        elif recent_pulls > 3 and recent_replenishes < 2:
            states[t] = 3  # Liquidity Vacuum
        
        elif flicker:
            states[t] = 8  # No-Trade Zone (HFT churn)
        
        elif vol_compression and obi_balanced:
            states[t] = 1  # Quiet Chop
        
        elif vol_compression and not obi_balanced:
            states[t] = 2  # Fragile Chop
        
        elif vol_expansion and recent_replenishes > recent_pulls:
            states[t] = 7  # Fear Exhaustion
        
        else:
            states[t] = 0  # Unknown
    
    return states


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def get_atm_strike(spot: float, step: int) -> int:
    """Get ATM strike"""
    return int(round(spot / step) * step)


def load_and_process_day(date_str: str, underlying: str = "BANKNIFTY") -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame]]:
    """
    Load data for one day and extract all market truths
    
    Returns:
        truths_df: Per-second features and state
        bursts_df: Burst events
    """
    start_time = time_mod.time()
    
    # Load data
    data_dir = DATA_PATH / date_str / underlying
    if not data_dir.exists():
        print(f"❌ No data for {date_str}/{underlying}")
        return None, None
    
    parquet_files = [f for f in data_dir.glob("part-*.parquet")]  # Only raw data files
    if not parquet_files:
        print(f"❌ No raw data parquet files (part-*.parquet) in {data_dir}")
        return None, None
    
    print(f"\n📅 Processing {date_str} {underlying}")
    print(f"   Loading from: {data_dir}")
    
    # Load with Polars for speed
    df = pl.scan_parquet(parquet_files[0]).collect()
    total_rows = len(df)
    load_time = time_mod.time() - start_time
    print(f"   ✅ Loaded {total_rows:,} rows in {load_time:.2f}s ({total_rows/load_time/1e6:.1f}M rows/sec)")
    
    # Get unique spot prices (one per timestamp)
    proc_start = time_mod.time()
    
    # Extract spot stream (one value per second)
    spot_df = (
        df.select(['timestamp', 'spot_price'])
        .filter(pl.col('spot_price').is_not_nan())  # Filter out NaN
        .filter(pl.col('spot_price').is_not_null())  # Filter out null
        .unique('timestamp')
        .sort('timestamp')
    )
    
    # Keep timestamps as Polars series for proper serialization
    timestamps_series = spot_df['timestamp']
    spots = spot_df['spot_price'].to_numpy().astype(np.float64)
    n_seconds = len(spots)
    
    if n_seconds < 120:
        print(f"❌ Not enough valid spot data (only {n_seconds} seconds)")
        return None, None
    
    print(f"   📊 {n_seconds:,} unique seconds")
    
    # Calculate DTE (Days To Expiry)
    first_expiry = df.select('expiry').unique().sort('expiry').head(1).item()
    trade_date = datetime.strptime(date_str, '%Y-%m-%d').date()
    dte = (first_expiry - trade_date).days
    print(f"   📆 DTE: {dte} (expiry: {first_expiry})")
    
    # Get burst params based on DTE
    if dte <= 0:
        params = BURST_PARAMS[0]
    elif dte <= 2:
        params = BURST_PARAMS[2]
    elif dte <= 4:
        params = BURST_PARAMS[4]
    else:
        params = BURST_PARAMS[6]
    
    # ====== COMPUTE VOLATILITY (NUMBA) ======
    returns = compute_log_returns(spots)
    rv_10, rv_30, rv_120 = compute_rv_windows(returns)
    
    # ====== DETECT BURSTS (NUMBA) ======
    burst_start, burst_end, in_burst = detect_bursts(
        spots, rv_10, rv_120,
        params['B_points'], params['B_step'],
        params['k1'], params['k2'], params['end_points']
    )
    n_bursts = np.sum(burst_start)
    print(f"   💥 Detected {n_bursts} burst events")
    
    # ====== GET ATM OPTIONS DATA ======
    # Find median spot for ATM
    median_spot = np.median(spots)
    strike_step = STRIKE_STEPS[underlying]
    atm_strike = get_atm_strike(median_spot, strike_step)
    print(f"   🎯 ATM strike: {atm_strike} (spot: {median_spot:.2f})")
    
    # Filter to ATM CE and PE
    atm_df = df.filter(pl.col('strike') == atm_strike)
    atm_ce = atm_df.filter(pl.col('opt_type') == 'CE').sort('timestamp')
    atm_pe = atm_df.filter(pl.col('opt_type') == 'PE').sort('timestamp')
    
    # Get per-second aggregates for ATM CE
    ce_agg = atm_ce.group_by('timestamp').agg([
        pl.col('mid_price').last().alias('ce_mid'),
        pl.col('vol_delta').sum().alias('ce_vol_delta'),
        (pl.col('bq0') + pl.col('bq1') + pl.col('bq2') + pl.col('bq3') + pl.col('bq4')).last().alias('ce_bid_depth'),
        (pl.col('sq0') + pl.col('sq1') + pl.col('sq2') + pl.col('sq3') + pl.col('sq4')).last().alias('ce_ask_depth'),
        (pl.col('sp0') - pl.col('bp0')).last().alias('ce_spread'),
    ]).sort('timestamp')
    
    # Get per-second aggregates for ATM PE
    pe_agg = atm_pe.group_by('timestamp').agg([
        pl.col('mid_price').last().alias('pe_mid'),
        pl.col('vol_delta').sum().alias('pe_vol_delta'),
        (pl.col('bq0') + pl.col('bq1') + pl.col('bq2') + pl.col('bq3') + pl.col('bq4')).last().alias('pe_bid_depth'),
        (pl.col('sq0') + pl.col('sq1') + pl.col('sq2') + pl.col('sq3') + pl.col('sq4')).last().alias('pe_ask_depth'),
        (pl.col('sp0') - pl.col('bp0')).last().alias('pe_spread'),
    ]).sort('timestamp')
    
    # Join with spot data
    combined = (
        spot_df
        .join(ce_agg, on='timestamp', how='left')
        .join(pe_agg, on='timestamp', how='left')
        .fill_null(0)
    )
    
    # Extract arrays for Numba
    ce_bid_depth = combined['ce_bid_depth'].to_numpy().astype(np.float64)
    ce_ask_depth = combined['ce_ask_depth'].to_numpy().astype(np.float64)
    ce_spread = combined['ce_spread'].to_numpy().astype(np.float64)
    ce_vol_delta = combined['ce_vol_delta'].to_numpy().astype(np.float64)
    
    # ====== DETECT PULL/REPLENISH (NUMBA) ======
    pull_events, replenish_events = detect_pull_replenish(
        ce_bid_depth, ce_ask_depth, ce_spread, ce_vol_delta,
        PULL_DROP_PCT, REPLENISH_RISE_PCT, VOL_SMALL
    )
    n_pulls = np.sum(pull_events)
    n_replenishes = np.sum(replenish_events)
    print(f"   📉 Pulls: {n_pulls}, Replenishes: {n_replenishes}")
    
    # ====== COMPUTE OBI ======
    total_bid = ce_bid_depth + combined['pe_bid_depth'].to_numpy().astype(np.float64)
    total_ask = ce_ask_depth + combined['pe_ask_depth'].to_numpy().astype(np.float64)
    obi = (total_bid - total_ask) / (total_bid + total_ask + 1e-10)
    
    # ====== CLASSIFY STATES (NUMBA) ======
    states = classify_market_states(
        rv_10, rv_30, rv_120, obi, ce_spread,
        in_burst, pull_events, replenish_events
    )
    
    # Count states
    state_names = ['Unknown', 'Quiet Chop', 'Fragile Chop', 'Vacuum', 
                   'Trend', 'Gamma Cascade', 'Fear Spike', 'Fear Exhaustion', 'No-Trade']
    print(f"   📊 State distribution:")
    for i in range(9):
        count = np.sum(states == i)
        pct = count / len(states) * 100
        if count > 0:
            print(f"      {state_names[i]}: {count:,} ({pct:.1f}%)")
    
    proc_time = time_mod.time() - proc_start
    total_time = time_mod.time() - start_time
    print(f"   ⏱️ Processing: {proc_time:.2f}s, Total: {total_time:.2f}s")
    print(f"   🚀 Speed: {n_seconds/proc_time/1e3:.1f}K seconds/sec processing")
    
    # ====== BUILD OUTPUT DATAFRAMES ======
    
    # Per-second truths
    truths_df = pl.DataFrame({
        'timestamp': timestamps_series,
        'spot': spots,
        'rv_10': rv_10,
        'rv_30': rv_30,
        'rv_120': rv_120,
        'obi': obi,
        'ce_spread': ce_spread,
        'ce_bid_depth': ce_bid_depth,
        'ce_ask_depth': ce_ask_depth,
        'burst_start': burst_start,
        'burst_end': burst_end,
        'in_burst': in_burst,
        'pull_event': pull_events,
        'replenish_event': replenish_events,
        'market_state': states,
        'dte': dte,
    })
    
    # Burst events table
    burst_indices = np.where(burst_start == 1)[0]
    if len(burst_indices) > 0:
        burst_records = []
        for i, start_idx in enumerate(burst_indices):
            start_idx = int(start_idx)  # Convert numpy.int64 to Python int
            # Find end
            end_idx = start_idx
            for j in range(start_idx, min(start_idx + 300, len(burst_end))):
                if burst_end[j] == 1:
                    end_idx = j
                    break
            if end_idx == start_idx:
                end_idx = min(start_idx + 60, len(spots) - 1)  # Default 60s max
            
            burst_records.append({
                'burst_id': i,
                'start_time': timestamps_series[start_idx],
                'end_time': timestamps_series[end_idx],
                'duration_sec': end_idx - start_idx,
                'size_points': float(abs(spots[end_idx] - spots[start_idx])),
                'direction': 1 if spots[end_idx] > spots[start_idx] else -1,
                'start_spot': float(spots[start_idx]),
                'end_spot': float(spots[end_idx]),
                'dte': dte,
            })
        
        bursts_df = pl.DataFrame(burst_records)
    else:
        bursts_df = pl.DataFrame(schema={
            'burst_id': pl.Int32,
            'start_time': pl.Datetime,
            'end_time': pl.Datetime,
            'duration_sec': pl.Int32,
            'size_points': pl.Float64,
            'direction': pl.Int32,
            'start_spot': pl.Float64,
            'end_spot': pl.Float64,
            'dte': pl.Int32,
        })
    
    return truths_df, bursts_df


def save_truths(truths_df: pl.DataFrame, bursts_df: pl.DataFrame, 
                date_str: str, underlying: str):
    """Save truth tables to the data directory"""
    output_dir = DATA_PATH / date_str / underlying
    
    truths_path = output_dir / f"truths_{underlying}_{date_str}.parquet"
    bursts_path = output_dir / f"bursts_{underlying}_{date_str}.parquet"
    
    truths_df.write_parquet(truths_path)
    bursts_df.write_parquet(bursts_path)
    
    print(f"\n💾 Saved outputs:")
    print(f"   {truths_path}")
    print(f"   {bursts_path}")


def main():
    parser = argparse.ArgumentParser(description='Extract market truths from options data')
    parser.add_argument('--date', type=str, default='2025-08-01',
                        help='Date to process (YYYY-MM-DD)')
    parser.add_argument('--underlying', type=str, default='BANKNIFTY',
                        choices=['BANKNIFTY', 'NIFTY'])
    parser.add_argument('--save', action='store_true',
                        help='Save output to parquet files')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("MARKET TRUTH EXTRACTION")
    print("=" * 60)
    
    truths_df, bursts_df = load_and_process_day(args.date, args.underlying)
    
    if truths_df is not None:
        print(f"\n📋 Summary:")
        print(f"   Seconds: {len(truths_df):,}")
        print(f"   Bursts: {len(bursts_df)}")
        
        if args.save:
            save_truths(truths_df, bursts_df, args.date, args.underlying)
        else:
            print("\n💡 Use --save to save outputs to parquet files")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
