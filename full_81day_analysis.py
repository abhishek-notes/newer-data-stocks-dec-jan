#!/usr/bin/env python3
"""
FULL 81-DAY MARKET TRUTH ANALYSIS
==================================

Runs comprehensive analysis on ALL days, saving verifiable results.

Computes for each day:
1. Lee-Ready Trade Classification
2. GEX (Gamma Exposure)
3. VRP (Volatility Risk Premium)
4. Fear Edge Detection
5. Playbook Validation

Saves:
- Per-day JSON results
- Aggregate CSV for verification
"""

import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
from scipy.stats import norm
from numba import njit
import json
import csv
import traceback

DATA_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED")
OUTPUT_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/analysis_output")
OUTPUT_PATH.mkdir(exist_ok=True)


# =============================================================================
# NUMBA FUNCTIONS
# =============================================================================

@njit(cache=True)
def lee_ready_classify(prices: np.ndarray, mids: np.ndarray) -> tuple:
    """Lee-Ready: classify as buyer/seller based on price vs mid"""
    n = len(prices)
    buyers = 0
    sellers = 0
    neutral = 0
    last_dir = 0
    
    for i in range(n):
        if prices[i] > mids[i]:
            buyers += 1
            last_dir = 1
        elif prices[i] < mids[i]:
            sellers += 1
            last_dir = -1
        else:
            if i > 0 and prices[i] > prices[i-1]:
                buyers += 1
            elif i > 0 and prices[i] < prices[i-1]:
                sellers += 1
            else:
                neutral += 1
    
    return buyers, sellers, neutral


@njit(cache=True)
def detect_fear_states(
    spot: np.ndarray,
    rv_10: np.ndarray,
    rv_30: np.ndarray,
    obi: np.ndarray,
    pulls: np.ndarray,
    replenishes: np.ndarray
) -> tuple:
    """Detect fear spike and exhaustion"""
    n = len(spot)
    fear_spike_count = 0
    fear_exhaustion_count = 0
    
    for i in range(60, n):
        # Check for new low in last 30s
        is_new_low = True
        for j in range(i - 30, i):
            if spot[j] < spot[i]:
                is_new_low = False
                break
        
        # RV conditions
        rv_expanding = rv_10[i] > rv_30[i] * 1.3 if rv_30[i] > 0 else False
        rv_contracting = rv_10[i] < rv_30[i] if rv_30[i] > 0 else False
        
        # OBI conditions
        obi_negative = obi[i] < -0.25
        
        # Count recent pulls/replenishes
        recent_pulls = 0
        recent_replenishes = 0
        for j in range(max(0, i - 30), i + 1):
            recent_pulls += int(pulls[j])
            recent_replenishes += int(replenishes[j])
        
        # Fear Spike: expanding RV + negative OBI + pulls dominate
        if rv_expanding and obi_negative and recent_pulls > recent_replenishes:
            fear_spike_count += 1
        
        # Fear Exhaustion: contracting RV + no new low + replenishes resume
        if rv_contracting and not is_new_low and recent_replenishes > recent_pulls * 1.5:
            fear_exhaustion_count += 1
    
    return fear_spike_count, fear_exhaustion_count


# =============================================================================
# BSM CALCULATIONS
# =============================================================================

def calculate_iv_bsm(option_price, spot, strike, dte_days, is_call, r=0.05):
    """Calculate IV using Black-Scholes Newton-Raphson"""
    if option_price <= 0 or spot <= 0 or dte_days <= 0:
        return np.nan
    
    T = max(dte_days / 365.0, 0.001)
    sigma = 0.3
    
    for _ in range(50):
        try:
            d1 = (np.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            
            if is_call:
                price = spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)
            else:
                price = strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            
            vega = spot * np.sqrt(T) * norm.pdf(d1)
            
            if vega < 0.0001:
                break
            
            diff = option_price - price
            sigma = sigma + diff / vega
            
            if abs(diff) < 0.01:
                break
            
            sigma = max(0.01, min(5.0, sigma))
        except:
            break
    
    return sigma if 0.01 < sigma < 5.0 else np.nan


def calculate_gamma(spot, strike, iv, dte_days, r=0.05):
    """Calculate gamma from BSM"""
    if iv <= 0 or dte_days <= 0:
        return 0.0
    
    T = max(dte_days / 365.0, 0.001)
    
    try:
        d1 = (np.log(spot / strike) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
        gamma = norm.pdf(d1) / (spot * iv * np.sqrt(T))
        return gamma
    except:
        return 0.0


# =============================================================================
# SINGLE DAY ANALYSIS
# =============================================================================

def analyze_day_full(date_str: str) -> dict:
    """Complete analysis for one day"""
    result = {
        'date': date_str,
        'status': 'pending',
        'error': None,
        'rows_loaded': 0,
        'truths_rows': 0,
        'dte': None,
        'spot_median': None,
        'atm_strike': None,
        
        # Lee-Ready
        'lr_buyers': None,
        'lr_sellers': None,
        'lr_neutral': None,
        'lr_buyers_pct': None,
        
        # GEX
        'gex_total': None,
        'gex_sign': None,
        'gex_flip_level': None,
        
        # VRP
        'atm_iv': None,
        'rv_annualized': None,
        'vrp': None,
        'vrp_signal': None,
        
        # Fear Edge
        'fear_spike_sec': None,
        'fear_exhaustion_sec': None,
        'fear_spike_pct': None,
        'fear_exhaustion_pct': None,
        
        # Playbook
        'sell_premium_allowed_pct': None,
        'no_trade_pct': None,
        
        # Burst Stats
        'total_bursts': None,
        'total_pulls': None,
        'total_replenishes': None,
    }
    
    try:
        data_dir = DATA_PATH / date_str / 'BANKNIFTY'
        
        # Load raw data
        parquet_files = list(data_dir.glob("part-*.parquet"))
        if not parquet_files:
            result['status'] = 'no_raw_data'
            return result
        
        raw_df = pl.read_parquet(parquet_files[0])
        result['rows_loaded'] = len(raw_df)
        
        # Load truths
        truths_file = data_dir / f'truths_BANKNIFTY_{date_str}.parquet'
        if not truths_file.exists():
            result['status'] = 'no_truths'
            return result
        
        truths_df = pl.read_parquet(truths_file)
        result['truths_rows'] = len(truths_df)
        
        # Basic info
        result['dte'] = int(truths_df['dte'][0])
        result['spot_median'] = float(truths_df['spot'].median())
        result['atm_strike'] = int(round(result['spot_median'] / 100) * 100)
        
        # Burst stats
        result['total_bursts'] = int(truths_df['burst_start'].sum())
        result['total_pulls'] = int(truths_df['pull_event'].sum())
        result['total_replenishes'] = int(truths_df['replenish_event'].sum())
        
        # ===== LEE-READY =====
        atm_df = raw_df.filter(pl.col('strike') == result['atm_strike'])
        
        if len(atm_df) > 0:
            prices = atm_df['price'].to_numpy().astype(np.float64)
            mids = atm_df['mid_price'].to_numpy().astype(np.float64)
            
            # Handle NaN mids
            valid_mask = ~np.isnan(mids) & ~np.isnan(prices) & (prices > 0)
            prices = prices[valid_mask]
            mids = mids[valid_mask]
            
            if len(prices) > 0:
                buyers, sellers, neutral = lee_ready_classify(prices, mids)
                total = buyers + sellers + neutral
                
                result['lr_buyers'] = int(buyers)
                result['lr_sellers'] = int(sellers)
                result['lr_neutral'] = int(neutral)
                result['lr_buyers_pct'] = round(buyers / total * 100, 2) if total > 0 else None
        
        # ===== GEX =====
        if result['dte'] > 0:  # Cannot compute GEX on 0 DTE effectively
            strike_data = (
                raw_df.group_by(['strike', 'opt_type'])
                .agg([
                    pl.col('oi').last().alias('oi'),
                    pl.col('mid_price').last().alias('mid'),
                ])
                .filter(pl.col('oi') > 0)
            )
            
            spot = result['spot_median']
            contract_size = 15
            total_gex = 0.0
            gex_by_strike = {}
            
            for row in strike_data.iter_rows(named=True):
                strike = row['strike']
                mid = row['mid']
                oi = row['oi']
                is_call = row['opt_type'] == 'CE'
                
                if mid is None or mid <= 0:
                    continue
                
                iv = calculate_iv_bsm(mid, spot, strike, result['dte'], is_call)
                if np.isnan(iv):
                    continue
                
                gamma = calculate_gamma(spot, strike, iv, result['dte'])
                
                # Dealers typically short calls, long puts
                if is_call:
                    gex = -oi * gamma * contract_size * spot * spot / 1e9
                else:
                    gex = oi * gamma * contract_size * spot * spot / 1e9
                
                if strike not in gex_by_strike:
                    gex_by_strike[strike] = 0.0
                gex_by_strike[strike] += gex
                total_gex += gex
            
            result['gex_total'] = round(total_gex, 2)
            result['gex_sign'] = 'POSITIVE' if total_gex > 0 else 'NEGATIVE'
            
            # Find flip level
            sorted_strikes = sorted(gex_by_strike.keys())
            cumulative = 0.0
            for strike in sorted_strikes:
                prev = cumulative
                cumulative += gex_by_strike.get(strike, 0)
                if prev * cumulative < 0:
                    result['gex_flip_level'] = int(strike)
                    break
        
        # ===== VRP =====
        if result['dte'] > 0:
            # Get ATM CE and PE
            atm_ce = raw_df.filter(
                (pl.col('strike') == result['atm_strike']) & 
                (pl.col('opt_type') == 'CE')
            )
            atm_pe = raw_df.filter(
                (pl.col('strike') == result['atm_strike']) & 
                (pl.col('opt_type') == 'PE')
            )
            
            if len(atm_ce) > 0 and len(atm_pe) > 0:
                ce_mid = atm_ce['mid_price'].median()
                pe_mid = atm_pe['mid_price'].median()
                
                if ce_mid is not None and pe_mid is not None:
                    ce_iv = calculate_iv_bsm(ce_mid, result['spot_median'], 
                                             result['atm_strike'], result['dte'], True)
                    pe_iv = calculate_iv_bsm(pe_mid, result['spot_median'], 
                                             result['atm_strike'], result['dte'], False)
                    
                    if not np.isnan(ce_iv) and not np.isnan(pe_iv):
                        atm_iv = (ce_iv + pe_iv) / 2
                        result['atm_iv'] = round(atm_iv * 100, 2)
                        
                        # RV from truths
                        rv_values = truths_df.filter(pl.col('rv_10') > 0)['rv_10'].to_numpy()
                        if len(rv_values) > 0:
                            rv_per_sec = np.mean(rv_values)
                            rv_annual = rv_per_sec * np.sqrt(252 * 6.25 * 3600)
                            result['rv_annualized'] = round(rv_annual * 100, 2)
                            
                            vrp = atm_iv - rv_annual
                            result['vrp'] = round(vrp * 100, 2)
                            result['vrp_signal'] = 'SELL_VOL' if vrp > 0 else 'BUY_VOL'
        
        # ===== FEAR EDGE =====
        spots = truths_df['spot'].to_numpy()
        rv_10 = truths_df['rv_10'].to_numpy()
        rv_30 = truths_df['rv_30'].to_numpy()
        obi = truths_df['obi'].to_numpy()
        pulls = truths_df['pull_event'].to_numpy().astype(np.float64)
        replenishes = truths_df['replenish_event'].to_numpy().astype(np.float64)
        
        fear_spike, fear_exhaust = detect_fear_states(
            spots, rv_10, rv_30, obi, pulls, replenishes
        )
        
        n = len(spots)
        result['fear_spike_sec'] = int(fear_spike)
        result['fear_exhaustion_sec'] = int(fear_exhaust)
        result['fear_spike_pct'] = round(fear_spike / n * 100, 2)
        result['fear_exhaustion_pct'] = round(fear_exhaust / n * 100, 2)
        
        # ===== PLAYBOOK =====
        # Sell premium allowed: Quiet Chop (1) or Fear Exhaustion (7)
        sell_allowed = truths_df.filter(
            (pl.col('market_state') == 1) | (pl.col('market_state') == 7)
        )
        no_trade = truths_df.filter(
            (pl.col('market_state') == 3) |  # Vacuum
            (pl.col('market_state') == 6) |  # Fear Spike
            (pl.col('market_state') == 8)    # No-Trade
        )
        
        result['sell_premium_allowed_pct'] = round(len(sell_allowed) / n * 100, 2)
        result['no_trade_pct'] = round(len(no_trade) / n * 100, 2)
        
        result['status'] = 'success'
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        traceback.print_exc()
    
    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("FULL 81-DAY MARKET TRUTH ANALYSIS")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Get all dates
    dates = sorted([d.name for d in DATA_PATH.iterdir() 
                   if d.is_dir() and d.name.startswith('20')])
    
    print(f"Found {len(dates)} dates to process")
    print()
    
    all_results = []
    success_count = 0
    error_count = 0
    
    for i, date_str in enumerate(dates):
        print(f"[{i+1}/{len(dates)}] {date_str}...", end=" ", flush=True)
        
        result = analyze_day_full(date_str)
        all_results.append(result)
        
        if result['status'] == 'success':
            success_count += 1
            print(f"DTE={result['dte']}, GEX={result['gex_total']}, VRP={result['vrp']}%")
        else:
            error_count += 1
            print(f"FAILED: {result['status']}")
    
    print()
    print(f"Completed: {success_count} success, {error_count} failed")
    
    # Save all results to JSON
    json_path = OUTPUT_PATH / "all_days_market_truths.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"Saved JSON: {json_path}")
    
    # Save to CSV for easy verification
    csv_path = OUTPUT_PATH / "all_days_market_truths.csv"
    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Saved CSV: {csv_path}")
    
    # Print summary statistics
    print()
    print("=" * 70)
    print("AGGREGATE STATISTICS")
    print("=" * 70)
    
    successful = [r for r in all_results if r['status'] == 'success']
    
    if successful:
        # DTE distribution
        dte_counts = {}
        for r in successful:
            dte = r['dte']
            bucket = '0' if dte == 0 else ('1-2' if dte <= 2 else ('3-6' if dte <= 6 else '7+'))
            dte_counts[bucket] = dte_counts.get(bucket, 0) + 1
        
        print("\nDTE Distribution:")
        for bucket in ['0', '1-2', '3-6', '7+']:
            print(f"  {bucket} DTE: {dte_counts.get(bucket, 0)} days")
        
        # VRP by DTE bucket
        print("\nVRP by DTE Bucket:")
        for bucket in ['0', '1-2', '3-6', '7+']:
            vrps = [r['vrp'] for r in successful 
                   if r['vrp'] is not None and bucket_match(r['dte'], bucket)]
            if vrps:
                print(f"  {bucket} DTE: avg VRP = {np.mean(vrps):.2f}%, range = [{min(vrps):.2f}%, {max(vrps):.2f}%]")
        
        # GEX by DTE bucket
        print("\nGEX by DTE Bucket:")
        for bucket in ['0', '1-2', '3-6', '7+']:
            gexs = [r['gex_total'] for r in successful 
                   if r['gex_total'] is not None and bucket_match(r['dte'], bucket)]
            if gexs:
                pos = sum(1 for g in gexs if g > 0)
                neg = len(gexs) - pos
                print(f"  {bucket} DTE: {pos} POSITIVE, {neg} NEGATIVE days")
        
        # Lee-Ready aggregate
        print("\nLee-Ready Trade Classification:")
        lr_buyers = [r['lr_buyers_pct'] for r in successful if r['lr_buyers_pct'] is not None]
        if lr_buyers:
            print(f"  Avg Buyers %: {np.mean(lr_buyers):.2f}%")
            print(f"  Range: [{min(lr_buyers):.2f}%, {max(lr_buyers):.2f}%]")
        
        # Fear Edge
        print("\nFear Edge (avg across all days):")
        spikes = [r['fear_spike_pct'] for r in successful if r['fear_spike_pct'] is not None]
        exhausts = [r['fear_exhaustion_pct'] for r in successful if r['fear_exhaustion_pct'] is not None]
        if spikes:
            print(f"  Fear Spike: avg {np.mean(spikes):.2f}% of day")
        if exhausts:
            print(f"  Fear Exhaustion: avg {np.mean(exhausts):.2f}% of day")
    
    print()
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


def bucket_match(dte, bucket):
    if bucket == '0':
        return dte == 0
    elif bucket == '1-2':
        return 1 <= dte <= 2
    elif bucket == '3-6':
        return 3 <= dte <= 6
    else:
        return dte > 6


if __name__ == "__main__":
    main()
