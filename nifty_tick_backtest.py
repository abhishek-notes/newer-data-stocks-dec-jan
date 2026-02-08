#!/usr/bin/env python3
"""
TICK-BY-TICK NIFTY SCALPING BACKTEST
====================================

Precise simulation using actual option prices at every tick.

Features:
- Uses real bid/ask prices for entry/exit
- Tracks position second-by-second
- Accounts for slippage (crosses spread to enter/exit)
- Tests on NIFTY weekly expiry data
"""

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Tuple
import json
import csv

# NIFTY data path
DATA_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/mac copy")
OUTPUT_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/backtest_results")
OUTPUT_PATH.mkdir(exist_ok=True)


@dataclass
class TickTrade:
    """Single trade with tick-level precision"""
    date: str
    entry_ts: str
    exit_ts: str
    hold_ticks: int
    hold_seconds: float
    strike: int
    opt_type: str
    direction: str  # 'SELL' or 'BUY'
    entry_price: float  # Actual execution price
    exit_price: float
    entry_bid: float
    entry_ask: float
    exit_bid: float
    exit_ask: float
    pnl: float
    pnl_pct: float
    exit_reason: str
    slippage: float


def load_nifty_day(date_str: str) -> Optional[pl.DataFrame]:
    """Load NIFTY data for a day"""
    nifty_dir = DATA_PATH / date_str / 'NIFTY'
    
    if not nifty_dir.exists():
        return None
    
    parquet_files = list(nifty_dir.glob("*.parquet"))
    if not parquet_files:
        return None
    
    df = pl.read_parquet(parquet_files[0])
    
    # Filter for weekly expiry only
    if 'is_weekly' in df.columns:
        df = df.filter(pl.col('is_weekly') == True)
    
    # Add mid price
    if 'bp0' in df.columns and 'sp0' in df.columns:
        df = df.with_columns([
            ((pl.col('bp0') + pl.col('sp0')) / 2).alias('mid_price'),
            (pl.col('sp0') - pl.col('bp0')).alias('spread')
        ])
    
    return df


def get_atm_strike(df: pl.DataFrame, spot_price: float = None) -> int:
    """Get ATM strike"""
    if spot_price is None:
        # Infer from option prices
        strikes = df['strike'].unique().to_list()
        strikes = sorted(strikes)
        # ATM is roughly where premium is balanced
        return strikes[len(strikes) // 2]
    
    return round(spot_price / 50) * 50  # NIFTY has 50-point strikes


def backtest_scalping_tick_by_tick(
    date_str: str,
    df: pl.DataFrame,
    entry_hold_sec: int = 60,
    target_pct: float = 10.0,
    stop_pct: float = 20.0,
    max_hold_sec: int = 180
) -> List[TickTrade]:
    """
    Tick-by-tick scalping backtest
    
    Strategy: Sell ATM straddle when conditions are met
    - Entry: Wait for stable conditions
    - Exit: Target %, Stop %, or time limit
    """
    trades = []
    
    # Sort by timestamp
    df = df.sort('timestamp')
    
    # Get ATM strike
    atm_strike = get_atm_strike(df)
    
    # Filter for ATM options only
    atm_ce = df.filter(
        (pl.col('strike') == atm_strike) & 
        (pl.col('opt_type') == 'CE')
    ).to_dicts()
    
    atm_pe = df.filter(
        (pl.col('strike') == atm_strike) & 
        (pl.col('opt_type') == 'PE')
    ).to_dicts()
    
    if len(atm_ce) < 100 or len(atm_pe) < 100:
        return trades
    
    # Create time-aligned ticks
    ce_by_ts = {str(row['timestamp']): row for row in atm_ce}
    pe_by_ts = {str(row['timestamp']): row for row in atm_pe}
    
    # Get common timestamps
    common_ts = sorted(set(ce_by_ts.keys()) & set(pe_by_ts.keys()))
    
    if len(common_ts) < 200:
        return trades
    
    # Scalping parameters
    in_position = False
    entry_idx = 0
    entry_ts = None
    entry_ce_price = 0
    entry_pe_price = 0
    entry_straddle = 0
    
    # Scan through ticks
    for i, ts in enumerate(common_ts):
        ce = ce_by_ts[ts]
        pe = pe_by_ts[ts]
        
        # Get prices (use bid/ask for realistic execution)
        ce_bid = ce.get('bp0', 0)
        ce_ask = ce.get('sp0', 0)
        pe_bid = pe.get('bp0', 0)
        pe_ask = pe.get('sp0', 0)
        
        if ce_bid <= 0 or pe_bid <= 0 or ce_ask <= 0 or pe_ask <= 0:
            continue
        
        ce_mid = (ce_bid + ce_ask) / 2
        pe_mid = (pe_bid + pe_ask) / 2
        straddle_mid = ce_mid + pe_mid
        
        if in_position:
            # Check exit conditions
            hold_ticks = i - entry_idx
            
            # Calculate time elapsed
            try:
                entry_dt = datetime.fromisoformat(entry_ts.replace(' ', 'T'))
                curr_dt = datetime.fromisoformat(ts.replace(' ', 'T'))
                hold_sec = (curr_dt - entry_dt).total_seconds()
            except:
                hold_sec = hold_ticks * 0.5  # Assume 2 ticks/sec
            
            # Current straddle value (to buy back)
            # We SOLD at entry, so to close we BUY at ask
            current_straddle = ce_ask + pe_ask
            
            # P&L for short straddle
            pnl = entry_straddle - current_straddle
            pnl_pct = pnl / entry_straddle * 100
            
            # Check exit triggers
            exit_reason = None
            
            if pnl_pct >= target_pct:
                exit_reason = 'target'
            elif pnl_pct <= -stop_pct:
                exit_reason = 'stop_loss'
            elif hold_sec >= max_hold_sec:
                exit_reason = 'time_out'
            
            if exit_reason:
                # Calculate slippage (we sold at bid, bought at ask)
                slippage = (ce_ask - ce_bid + pe_ask - pe_bid) / 2
                
                trades.append(TickTrade(
                    date=date_str,
                    entry_ts=entry_ts,
                    exit_ts=ts,
                    hold_ticks=hold_ticks,
                    hold_seconds=hold_sec,
                    strike=atm_strike,
                    opt_type='STRADDLE',
                    direction='SELL',
                    entry_price=entry_straddle,
                    exit_price=current_straddle,
                    entry_bid=entry_ce_price + entry_pe_price,
                    entry_ask=0,  # We sold at bid
                    exit_bid=ce_bid + pe_bid,
                    exit_ask=current_straddle,
                    pnl=round(pnl, 2),
                    pnl_pct=round(pnl_pct, 2),
                    exit_reason=exit_reason,
                    slippage=round(slippage, 2)
                ))
                
                in_position = False
        
        else:
            # Check entry conditions
            # Entry condition: Spread is reasonable, wait some time between trades
            ce_spread = ce_ask - ce_bid
            pe_spread = pe_ask - pe_bid
            
            # Reasonable spreads: < 2% of price
            ce_spread_ok = ce_spread < ce_mid * 0.02
            pe_spread_ok = pe_spread < pe_mid * 0.02
            
            # Wait at least 60 ticks between trades
            if len(trades) > 0:
                last_exit = trades[-1].exit_ts
                try:
                    last_dt = datetime.fromisoformat(last_exit.replace(' ', 'T'))
                    curr_dt = datetime.fromisoformat(ts.replace(' ', 'T'))
                    since_last = (curr_dt - last_dt).total_seconds()
                    if since_last < 60:  # Wait 60 sec between trades
                        continue
                except:
                    pass
            
            # Check for stable conditions (no large price moves in last 10 ticks)
            stable = True
            if i >= 10:
                prev_ts = common_ts[i - 10]
                if prev_ts in ce_by_ts and prev_ts in pe_by_ts:
                    prev_ce = ce_by_ts[prev_ts]
                    prev_pe = pe_by_ts[prev_ts]
                    prev_mid = (prev_ce.get('bp0', 0) + prev_ce.get('sp0', 0)) / 2 + \
                               (prev_pe.get('bp0', 0) + prev_pe.get('sp0', 0)) / 2
                    if abs(straddle_mid - prev_mid) > prev_mid * 0.03:  # > 3% move
                        stable = False
            
            if ce_spread_ok and pe_spread_ok and stable and i > 100:
                # Enter: SELL straddle at bid
                in_position = True
                entry_idx = i
                entry_ts = ts
                entry_ce_price = ce_bid  # Sell at bid
                entry_pe_price = pe_bid
                entry_straddle = entry_ce_price + entry_pe_price
    
    return trades


def calculate_metrics(trades: List[TickTrade]) -> dict:
    """Calculate performance metrics"""
    if not trades:
        return {'total_trades': 0}
    
    pnls = [t.pnl for t in trades]
    pnl_pcts = [t.pnl_pct for t in trades]
    hold_secs = [t.hold_seconds for t in trades]
    slippages = [t.slippage for t in trades]
    
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    
    days = len(set(t.date for t in trades))
    
    return {
        'total_trades': len(trades),
        'days_traded': days,
        'trades_per_day': round(len(trades) / days, 1) if days > 0 else 0,
        'win_count': len(wins),
        'loss_count': len(losses),
        'win_rate': round(len(wins) / len(trades) * 100, 2),
        'total_pnl': round(sum(pnls), 2),
        'avg_pnl': round(np.mean(pnls), 2),
        'avg_pnl_pct': round(np.mean(pnl_pcts), 2),
        'avg_hold_sec': round(np.mean(hold_secs), 1),
        'avg_slippage': round(np.mean(slippages), 2),
        'max_win': round(max(pnls), 2) if pnls else 0,
        'max_loss': round(min(pnls), 2) if pnls else 0,
        'profit_factor': round(sum(wins) / abs(sum(losses)), 2) if losses else float('inf'),
    }


def save_trades(trades: List[TickTrade], filename: str):
    """Save trades to CSV"""
    if not trades:
        return
    
    filepath = OUTPUT_PATH / filename
    
    with open(filepath, 'w', newline='') as f:
        fieldnames = ['date', 'entry_ts', 'exit_ts', 'hold_ticks', 'hold_seconds',
                      'strike', 'opt_type', 'direction', 'entry_price', 'exit_price',
                      'pnl', 'pnl_pct', 'exit_reason', 'slippage']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for t in trades:
            writer.writerow({
                'date': t.date,
                'entry_ts': t.entry_ts,
                'exit_ts': t.exit_ts,
                'hold_ticks': t.hold_ticks,
                'hold_seconds': t.hold_seconds,
                'strike': t.strike,
                'opt_type': t.opt_type,
                'direction': t.direction,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'pnl': t.pnl,
                'pnl_pct': t.pnl_pct,
                'exit_reason': t.exit_reason,
                'slippage': t.slippage
            })
    
    print(f"Saved {len(trades)} trades to {filepath}")


def main():
    print("=" * 70)
    print("TICK-BY-TICK NIFTY SCALPING BACKTEST")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Get all dates
    dates = sorted([d.name for d in DATA_PATH.iterdir() 
                   if d.is_dir() and d.name.startswith('201') and (DATA_PATH / d.name / 'NIFTY').exists()])
    
    print(f"Found {len(dates)} dates with NIFTY data")
    print()
    
    # Test parameters
    params = [
        {'target_pct': 10, 'stop_pct': 20, 'max_hold_sec': 180},
        {'target_pct': 15, 'stop_pct': 25, 'max_hold_sec': 300},
        {'target_pct': 5, 'stop_pct': 10, 'max_hold_sec': 120},
    ]
    
    all_results = {}
    
    for param in params:
        param_name = f"t{param['target_pct']}_s{param['stop_pct']}_h{param['max_hold_sec']}"
        print(f"\n{'='*50}")
        print(f"Testing: Target {param['target_pct']}%, Stop {param['stop_pct']}%, Max Hold {param['max_hold_sec']}s")
        print(f"{'='*50}")
        
        all_trades = []
        
        for date_str in dates[:30]:  # Test first 30 days
            print(f"  {date_str}...", end=" ")
            
            df = load_nifty_day(date_str)
            if df is None:
                print("NO DATA")
                continue
            
            trades = backtest_scalping_tick_by_tick(
                date_str, df,
                target_pct=param['target_pct'],
                stop_pct=param['stop_pct'],
                max_hold_sec=param['max_hold_sec']
            )
            
            all_trades.extend(trades)
            print(f"{len(trades)} trades")
        
        # Calculate metrics
        metrics = calculate_metrics(all_trades)
        all_results[param_name] = metrics
        
        print(f"\nResults for {param_name}:")
        print(f"  Trades: {metrics['total_trades']}")
        print(f"  Trades/Day: {metrics.get('trades_per_day', 0)}")
        print(f"  Win Rate: {metrics.get('win_rate', 0)}%")
        print(f"  Total P&L: {metrics.get('total_pnl', 0)}")
        print(f"  Avg Hold: {metrics.get('avg_hold_sec', 0)}s")
        print(f"  Avg Slippage: {metrics.get('avg_slippage', 0)}")
        print(f"  Profit Factor: {metrics.get('profit_factor', 0)}")
        
        save_trades(all_trades, f"nifty_tick_{param_name}.csv")
    
    # Save summary
    summary_path = OUTPUT_PATH / "nifty_tick_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nSaved summary to {summary_path}")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
