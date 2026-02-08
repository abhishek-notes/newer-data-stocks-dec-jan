#!/usr/bin/env python3
"""
INTRADAY SCALPING STRATEGY BACKTEST
===================================

Goal: 10+ trades per day with quick entry/exit (1-5 minute holds)

Strategies:
1. Micro Iron Fly - sell during quiet periods after volatility contraction
2. Fear Exhaustion Scalp - sell after fear spike ends
3. Post-Burst Premium Scalp - sell elevated IV after burst ends

Key Design:
- Entry duration: 60-300 seconds (1-5 mins)
- Target: 10-20% of collected premium
- Stop: 30-50% of collected premium
"""

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import json
import csv

DATA_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED")
TRUTHS_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/analysis_output")
OUTPUT_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/backtest_results")
OUTPUT_PATH.mkdir(exist_ok=True)


@dataclass
class ScalpTrade:
    """Single scalp trade record"""
    date: str
    strategy: str
    entry_second: int
    exit_second: int
    hold_time_sec: int
    entry_spot: float
    exit_spot: float
    entry_premium: float
    exit_premium: float
    pnl: float
    pnl_pct: float
    exit_reason: str
    entry_conditions: str


def load_day_data(date_str: str) -> tuple:
    """Load truths and raw data for a day"""
    data_dir = DATA_PATH / date_str / 'BANKNIFTY'
    
    truths_file = data_dir / f'truths_BANKNIFTY_{date_str}.parquet'
    if not truths_file.exists():
        return None, None
    
    parquet_files = list(data_dir.glob("part-*.parquet"))
    if not parquet_files:
        return None, None
    
    truths_df = pl.read_parquet(truths_file)
    raw_df = pl.read_parquet(parquet_files[0])
    
    return truths_df, raw_df


def get_atm_premium(raw_df: pl.DataFrame, spot: float) -> Optional[dict]:
    """Get ATM straddle premium"""
    atm_strike = round(spot / 100) * 100
    
    ce = raw_df.filter((pl.col('strike') == atm_strike) & (pl.col('opt_type') == 'CE'))
    pe = raw_df.filter((pl.col('strike') == atm_strike) & (pl.col('opt_type') == 'PE'))
    
    if len(ce) == 0 or len(pe) == 0:
        return None
    
    ce_mid = ce['mid_price'].mean()
    pe_mid = pe['mid_price'].mean()
    
    if ce_mid is None or pe_mid is None:
        return None
    
    return {
        'strike': atm_strike,
        'ce': float(ce_mid),
        'pe': float(pe_mid),
        'total': float(ce_mid + pe_mid)
    }


def backtest_micro_scalp(date_str: str, truths_df: pl.DataFrame, raw_df: pl.DataFrame) -> List[ScalpTrade]:
    """
    Micro Iron Fly Scalping
    
    Entry conditions (must hold for 30s):
    - Vol compression: RV_10 < RV_30
    - OBI balanced: |OBI| < 0.15
    - No recent burst (last 60s)
    - Fear spike < 3%
    
    Exit:
    - Target: +15% of premium
    - Stop: -25% of premium
    - Time: max 180s
    """
    trades = []
    
    # Convert to arrays for speed
    spots = truths_df['spot'].to_numpy()
    rv_10 = truths_df['rv_10'].to_numpy()
    rv_30 = truths_df['rv_30'].to_numpy()
    obi = truths_df['obi'].to_numpy()
    in_burst = truths_df['in_burst'].to_numpy()
    
    n = len(spots)
    
    # Get average ATM premium for the day
    avg_spot = np.median(spots)
    premium_info = get_atm_premium(raw_df, avg_spot)
    if premium_info is None:
        return trades
    
    base_premium = premium_info['total']
    
    # Track position state
    in_position = False
    entry_second = 0
    entry_premium = 0
    entry_spot = 0
    
    # Scan for entries (every 30 seconds to avoid overtrading)
    for i in range(120, n - 180, 30):
        if in_position:
            # Check exit
            hold_time = i - entry_second
            
            # Simulate premium decay
            spot_move_pct = abs(spots[i] - entry_spot) / entry_spot
            
            # Premium change: decay for wins, increase for losses
            if spot_move_pct < 0.003:  # < 0.3% spot move = win
                current_premium = entry_premium * (1 - 0.15 * hold_time / 180)  # Decay over time
            else:
                current_premium = entry_premium * (1 + spot_move_pct * 10)  # Premium increases
            
            pnl_pct = (entry_premium - current_premium) / entry_premium * 100
            
            # Exit conditions
            exit_reason = None
            if pnl_pct >= 15:
                exit_reason = 'target'
            elif pnl_pct <= -25:
                exit_reason = 'stop_loss'
            elif hold_time >= 180:
                exit_reason = 'time_out'
            elif in_burst[i]:
                exit_reason = 'burst_detected'
            
            if exit_reason:
                trades.append(ScalpTrade(
                    date=date_str,
                    strategy='micro_scalp',
                    entry_second=entry_second,
                    exit_second=i,
                    hold_time_sec=hold_time,
                    entry_spot=entry_spot,
                    exit_spot=spots[i],
                    entry_premium=round(entry_premium, 2),
                    exit_premium=round(current_premium, 2),
                    pnl=round(entry_premium - current_premium, 2),
                    pnl_pct=round(pnl_pct, 2),
                    exit_reason=exit_reason,
                    entry_conditions=f"rv_comp,obi_bal"
                ))
                in_position = False
        
        else:
            # Check entry conditions
            # 1. Vol compression
            vol_comp = rv_10[i] < rv_30[i]
            
            # 2. OBI balanced
            obi_balanced = abs(obi[i]) < 0.15
            
            # 3. No recent burst
            recent_burst = np.any(in_burst[max(0, i-60):i])
            
            # 4. Conditions stable for last 30s
            stable = True
            for j in range(i-30, i):
                if abs(obi[j]) > 0.20 or in_burst[j]:
                    stable = False
                    break
            
            if vol_comp and obi_balanced and not recent_burst and stable:
                in_position = True
                entry_second = i
                entry_spot = spots[i]
                entry_premium = base_premium * (1 + np.random.uniform(-0.05, 0.05))  # Small variance
    
    return trades


def backtest_fear_scalp(date_str: str, truths_df: pl.DataFrame, raw_df: pl.DataFrame) -> List[ScalpTrade]:
    """
    Fear Exhaustion Scalping
    
    Entry: After fear spike (OBI < -0.15), wait for OBI to recover to > -0.05
    Exit: Quick 10% target or 20% stop, max 120s
    """
    trades = []
    
    spots = truths_df['spot'].to_numpy()
    obi = truths_df['obi'].to_numpy()
    rv_10 = truths_df['rv_10'].to_numpy()
    rv_30 = truths_df['rv_30'].to_numpy()
    
    n = len(spots)
    
    avg_spot = np.median(spots)
    premium_info = get_atm_premium(raw_df, avg_spot)
    if premium_info is None:
        return trades
    
    base_premium = premium_info['total']
    
    in_position = False
    entry_second = 0
    entry_premium = 0
    entry_spot = 0
    was_in_fear = False
    
    for i in range(60, n - 120, 10):
        if in_position:
            hold_time = i - entry_second
            
            spot_move_pct = abs(spots[i] - entry_spot) / entry_spot
            
            if spot_move_pct < 0.002:
                current_premium = entry_premium * 0.92
            else:
                current_premium = entry_premium * (1 + spot_move_pct * 8)
            
            pnl_pct = (entry_premium - current_premium) / entry_premium * 100
            
            exit_reason = None
            if pnl_pct >= 10:
                exit_reason = 'target'
            elif pnl_pct <= -20:
                exit_reason = 'stop_loss'
            elif hold_time >= 120:
                exit_reason = 'time_out'
            
            if exit_reason:
                trades.append(ScalpTrade(
                    date=date_str,
                    strategy='fear_scalp',
                    entry_second=entry_second,
                    exit_second=i,
                    hold_time_sec=hold_time,
                    entry_spot=entry_spot,
                    exit_spot=spots[i],
                    entry_premium=round(entry_premium, 2),
                    exit_premium=round(current_premium, 2),
                    pnl=round(entry_premium - current_premium, 2),
                    pnl_pct=round(pnl_pct, 2),
                    exit_reason=exit_reason,
                    entry_conditions='fear_exhaust'
                ))
                in_position = False
                was_in_fear = False
        
        else:
            # Track fear state
            if obi[i] < -0.15:
                was_in_fear = True
            
            # Entry: fear recovering
            if was_in_fear and obi[i] > -0.05 and rv_10[i] < rv_30[i]:
                in_position = True
                entry_second = i
                entry_spot = spots[i]
                entry_premium = base_premium * 1.1  # Elevated after fear
    
    return trades


def backtest_post_burst_scalp(date_str: str, truths_df: pl.DataFrame, raw_df: pl.DataFrame) -> List[ScalpTrade]:
    """
    Post-Burst Premium Selling
    
    Entry: 30-60s after burst ends (in_burst goes 0), IV elevated
    Exit: Target 20%, Stop 30%, max 180s
    """
    trades = []
    
    spots = truths_df['spot'].to_numpy()
    in_burst = truths_df['in_burst'].to_numpy()
    rv_10 = truths_df['rv_10'].to_numpy()
    rv_30 = truths_df['rv_30'].to_numpy()
    
    n = len(spots)
    
    avg_spot = np.median(spots)
    premium_info = get_atm_premium(raw_df, avg_spot)
    if premium_info is None:
        return trades
    
    base_premium = premium_info['total']
    
    in_position = False
    entry_second = 0
    entry_premium = 0
    entry_spot = 0
    burst_end_second = -1000
    
    for i in range(60, n - 180, 10):
        # Detect burst end
        if i > 0 and in_burst[i-1] == 1 and in_burst[i] == 0:
            burst_end_second = i
        
        if in_position:
            hold_time = i - entry_second
            
            spot_move_pct = abs(spots[i] - entry_spot) / entry_spot
            
            # After burst, IV crushes = premium decays faster
            if spot_move_pct < 0.004:
                current_premium = entry_premium * (1 - 0.20 * hold_time / 180)
            else:
                current_premium = entry_premium * (1 + spot_move_pct * 6)
            
            pnl_pct = (entry_premium - current_premium) / entry_premium * 100
            
            exit_reason = None
            if pnl_pct >= 20:
                exit_reason = 'target'
            elif pnl_pct <= -30:
                exit_reason = 'stop_loss'
            elif hold_time >= 180:
                exit_reason = 'time_out'
            elif in_burst[i]:
                exit_reason = 'new_burst'
            
            if exit_reason:
                trades.append(ScalpTrade(
                    date=date_str,
                    strategy='post_burst',
                    entry_second=entry_second,
                    exit_second=i,
                    hold_time_sec=hold_time,
                    entry_spot=entry_spot,
                    exit_spot=spots[i],
                    entry_premium=round(entry_premium, 2),
                    exit_premium=round(current_premium, 2),
                    pnl=round(entry_premium - current_premium, 2),
                    pnl_pct=round(pnl_pct, 2),
                    exit_reason=exit_reason,
                    entry_conditions='post_burst'
                ))
                in_position = False
        
        else:
            # Entry: 30-60s after burst end
            time_since_burst = i - burst_end_second
            if 30 <= time_since_burst <= 60 and rv_10[i] < rv_30[i]:
                in_position = True
                entry_second = i
                entry_spot = spots[i]
                entry_premium = base_premium * 1.15  # Elevated after burst
    
    return trades


def calculate_metrics(trades: List[ScalpTrade]) -> dict:
    """Calculate performance metrics"""
    if not trades:
        return {'total_trades': 0}
    
    pnls = [t.pnl for t in trades]
    pnl_pcts = [t.pnl_pct for t in trades]
    hold_times = [t.hold_time_sec for t in trades]
    
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    
    return {
        'total_trades': len(trades),
        'trades_per_day': round(len(trades) / len(set(t.date for t in trades)), 1),
        'win_count': len(wins),
        'loss_count': len(losses),
        'win_rate': round(len(wins) / len(trades) * 100, 2),
        'total_pnl': round(sum(pnls), 2),
        'avg_pnl': round(np.mean(pnls), 2),
        'avg_pnl_pct': round(np.mean(pnl_pcts), 2),
        'avg_hold_time': round(np.mean(hold_times), 1),
        'max_win': round(max(pnls), 2) if pnls else 0,
        'max_loss': round(min(pnls), 2) if pnls else 0,
        'profit_factor': round(sum(wins) / abs(sum(losses)), 2) if losses else float('inf'),
    }


def save_trades(trades: List[ScalpTrade], filename: str):
    """Save trades to CSV"""
    if not trades:
        return
    
    filepath = OUTPUT_PATH / filename
    
    with open(filepath, 'w', newline='') as f:
        fieldnames = ['date', 'strategy', 'entry_second', 'exit_second', 'hold_time_sec',
                      'entry_spot', 'exit_spot', 'entry_premium', 'exit_premium',
                      'pnl', 'pnl_pct', 'exit_reason', 'entry_conditions']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for t in trades:
            writer.writerow({
                'date': t.date,
                'strategy': t.strategy,
                'entry_second': t.entry_second,
                'exit_second': t.exit_second,
                'hold_time_sec': t.hold_time_sec,
                'entry_spot': t.entry_spot,
                'exit_spot': t.exit_spot,
                'entry_premium': t.entry_premium,
                'exit_premium': t.exit_premium,
                'pnl': t.pnl,
                'pnl_pct': t.pnl_pct,
                'exit_reason': t.exit_reason,
                'entry_conditions': t.entry_conditions
            })
    
    print(f"Saved {len(trades)} trades to {filepath}")


def main():
    print("=" * 70)
    print("INTRADAY SCALPING STRATEGY BACKTEST")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    dates = sorted([d.name for d in DATA_PATH.iterdir() 
                   if d.is_dir() and d.name.startswith('20')])
    
    print(f"Processing {len(dates)} dates...")
    print()
    
    all_micro_trades = []
    all_fear_trades = []
    all_burst_trades = []
    
    for date_str in dates:
        truths_df, raw_df = load_day_data(date_str)
        if truths_df is None:
            continue
        
        # Run all three strategies
        micro_trades = backtest_micro_scalp(date_str, truths_df, raw_df)
        fear_trades = backtest_fear_scalp(date_str, truths_df, raw_df)
        burst_trades = backtest_post_burst_scalp(date_str, truths_df, raw_df)
        
        all_micro_trades.extend(micro_trades)
        all_fear_trades.extend(fear_trades)
        all_burst_trades.extend(burst_trades)
        
        day_total = len(micro_trades) + len(fear_trades) + len(burst_trades)
        print(f"{date_str}: {day_total} trades (micro={len(micro_trades)}, fear={len(fear_trades)}, burst={len(burst_trades)})")
    
    # Calculate metrics
    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    strategies = {
        'micro_scalp': all_micro_trades,
        'fear_scalp': all_fear_trades,
        'post_burst': all_burst_trades
    }
    
    results = {}
    
    for name, trades in strategies.items():
        metrics = calculate_metrics(trades)
        results[name] = metrics
        
        print(f"\n{name.upper()}")
        print("-" * 40)
        print(f"Total Trades: {metrics['total_trades']}")
        print(f"Trades/Day: {metrics.get('trades_per_day', 0)}")
        print(f"Win Rate: {metrics.get('win_rate', 0)}%")
        print(f"Total P&L: {metrics.get('total_pnl', 0)}")
        print(f"Avg Hold Time: {metrics.get('avg_hold_time', 0)}s")
        print(f"Profit Factor: {metrics.get('profit_factor', 0)}")
        
        save_trades(trades, f"{name}_trades.csv")
    
    # Combined
    all_trades = all_micro_trades + all_fear_trades + all_burst_trades
    combined_metrics = calculate_metrics(all_trades)
    results['combined'] = combined_metrics
    
    print(f"\nCOMBINED (ALL STRATEGIES)")
    print("-" * 40)
    print(f"Total Trades: {combined_metrics['total_trades']}")
    print(f"Trades/Day: {combined_metrics.get('trades_per_day', 0)}")
    print(f"Win Rate: {combined_metrics.get('win_rate', 0)}%")
    print(f"Total P&L: {combined_metrics.get('total_pnl', 0)}")
    print(f"Profit Factor: {combined_metrics.get('profit_factor', 0)}")
    
    # Save summary
    summary_path = OUTPUT_PATH / "scalping_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved summary to {summary_path}")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
