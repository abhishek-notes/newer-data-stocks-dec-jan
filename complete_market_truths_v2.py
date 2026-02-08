#!/usr/bin/env python3
"""
COMPLETE MARKET TRUTH ANALYSIS v2 - FIXED CALIBRATION
======================================================

Fixes:
1. TPS/VS thresholds recalibrated for realistic trade vs vacuum classification
2. Fear Spike criteria relaxed
3. VPIN uses OBI as proxy (data limitation accepted)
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
# NUMBA FUNCTIONS - FIXED
# =============================================================================

@njit(cache=True)
def compute_hurst(prices: np.ndarray, max_lag: int = 100) -> float:
    """Hurst exponent using R/S method"""
    n = len(prices)
    if n < max_lag * 2:
        return 0.5
    
    lags = []
    rs_vals = []
    
    for lag in range(10, min(max_lag, n // 4), 10):
        rs_list = []
        
        for start in range(0, n - lag, lag):
            subset = prices[start:start + lag]
            if len(subset) < lag:
                continue
            
            returns = np.zeros(lag - 1)
            for i in range(1, lag):
                if subset[i-1] > 0:
                    returns[i-1] = np.log(subset[i] / subset[i-1])
            
            mean_ret = np.mean(returns)
            adjusted = returns - mean_ret
            cumsum = np.cumsum(adjusted)
            
            R = np.max(cumsum) - np.min(cumsum)
            S = np.std(returns)
            
            if S > 0:
                rs_list.append(R / S)
        
        if len(rs_list) > 0:
            lags.append(lag)
            rs_vals.append(np.mean(np.array(rs_list)))
    
    if len(lags) < 3:
        return 0.5
    
    log_lags = np.log(np.array(lags))
    log_rs = np.log(np.array(rs_vals))
    
    n_pts = len(log_lags)
    sum_x = np.sum(log_lags)
    sum_y = np.sum(log_rs)
    sum_xy = np.sum(log_lags * log_rs)
    sum_xx = np.sum(log_lags * log_lags)
    
    denom = n_pts * sum_xx - sum_x * sum_x
    if abs(denom) < 1e-10:
        return 0.5
    
    H = (n_pts * sum_xy - sum_x * sum_y) / denom
    return max(0.0, min(1.0, H))


@njit(cache=True)
def compute_vpin_from_obi(obi: np.ndarray, window: int = 60) -> np.ndarray:
    """
    VPIN proxy using OBI (Order Book Imbalance)
    Since we don't have per-trade volume, use rolling OBI volatility
    High |OBI| = one-sided flow = higher VPIN
    """
    n = len(obi)
    vpin = np.zeros(n)
    
    for i in range(window, n):
        # VPIN proxy = average |OBI| over window
        sum_abs_obi = 0.0
        for j in range(i - window + 1, i + 1):
            sum_abs_obi += abs(obi[j])
        vpin[i] = sum_abs_obi / window
    
    return vpin


@njit(cache=True)
def compute_cvd_from_obi(obi: np.ndarray) -> np.ndarray:
    """CVD proxy from cumulative OBI"""
    n = len(obi)
    cvd = np.zeros(n)
    cumsum = 0.0
    for i in range(n):
        cumsum += obi[i]
        cvd[i] = cumsum
    return cvd


@njit(cache=True)
def classify_moves_recalibrated(
    spot_changes: np.ndarray,
    depth_changes: np.ndarray,
    spread_changes: np.ndarray,
    replenishes: np.ndarray,
    pulls: np.ndarray,
    rv_10: np.ndarray,
    dte: int
) -> np.ndarray:
    """
    RECALIBRATED move cause classification
    
    0 = No significant move
    1 = Trade-driven (volume + stable depth)
    2 = Vacuum-driven (depth drops, low activity)
    3 = Forced hedging (near expiry, high RV)
    4 = Mixed
    """
    n = len(spot_changes)
    causes = np.zeros(n, dtype=np.int8)
    
    # Calculate percentile thresholds from data
    abs_moves = np.abs(spot_changes)
    move_threshold = np.percentile(abs_moves[abs_moves > 0], 70) if np.any(abs_moves > 0) else 1.0
    
    for i in range(30, n):
        # Is there a significant move?
        significant_move = abs(spot_changes[i]) > move_threshold
        
        if not significant_move:
            continue  # No move, stay 0
        
        # Count recent activity
        recent_replenishes = 0
        recent_pulls = 0
        recent_depth_change = 0.0
        
        for j in range(i - 10, i + 1):
            recent_replenishes += int(replenishes[j])
            recent_pulls += int(pulls[j])
            recent_depth_change += depth_changes[j]
        
        # Classification logic
        depth_stable = recent_depth_change > -20  # Depth not collapsed much
        high_activity = recent_replenishes > 3
        depth_collapsed = recent_depth_change < -50
        pulls_dominate = recent_pulls > recent_replenishes
        
        if high_activity and depth_stable:
            causes[i] = 1  # Trade-driven
        elif depth_collapsed or pulls_dominate:
            causes[i] = 2  # Vacuum-driven
        elif dte <= 2 and rv_10[i] > 0.0001:
            causes[i] = 3  # Forced hedging
        elif significant_move:
            causes[i] = 4  # Mixed/unclear
    
    return causes


@njit(cache=True)
def detect_fear_relaxed(
    spot: np.ndarray,
    rv_10: np.ndarray,
    rv_30: np.ndarray,
    rv_120: np.ndarray,
    obi: np.ndarray,
    pulls: np.ndarray,
    replenishes: np.ndarray
) -> tuple:
    """
    RELAXED Fear Edge Detection
    
    Fear Spike (relaxed):
    - RV_10 > 1.5 × RV_30 (was 2.0 × RV_120)
    - OBI < -0.20 (was -0.35)
    - OR making new 60s lows with pulls > replenishes
    
    Fear Exhaustion:
    - RV_10 < RV_30 (contracting)
    - No new low for 30s (was 60s)
    - Replenishes > 2 × Pulls (was 3x)
    """
    n = len(spot)
    fear_spike = np.zeros(n, dtype=np.int8)
    fear_exhaustion = np.zeros(n, dtype=np.int8)
    
    for i in range(60, n):
        # Check for new low in last 30s / 60s
        is_new_low_30 = True
        is_new_low_60 = True
        min_30 = spot[i]
        min_60 = spot[i]
        
        for j in range(max(0, i - 30), i):
            if spot[j] < spot[i]:
                is_new_low_30 = False
            if spot[j] < min_30:
                min_30 = spot[j]
        
        for j in range(max(0, i - 60), i):
            if spot[j] < spot[i]:
                is_new_low_60 = False
            if spot[j] < min_60:
                min_60 = spot[j]
        
        # RV conditions (RELAXED)
        rv_spike = rv_30[i] > 0 and rv_10[i] > 1.5 * rv_30[i]
        rv_contract = rv_30[i] > 0 and rv_10[i] < rv_30[i]
        
        # OBI condition (RELAXED)
        obi_fear = obi[i] < -0.20
        
        # Recent pulls/replenishes
        recent_pulls = 0
        recent_replenishes = 0
        for j in range(max(0, i - 30), i + 1):
            recent_pulls += int(pulls[j])
            recent_replenishes += int(replenishes[j])
        
        # Fear Spike: RV spike + negative OBI, OR new lows with pulls
        if rv_spike and obi_fear:
            fear_spike[i] = 1
        elif is_new_low_60 and recent_pulls > recent_replenishes and obi[i] < -0.15:
            fear_spike[i] = 1
        
        # Fear Exhaustion: RV contracting + no new low + replenishes dominating
        no_new_low = spot[i] > min_30
        if rv_contract and no_new_low and recent_replenishes > 2 * recent_pulls:
            fear_exhaustion[i] = 1
    
    return fear_spike, fear_exhaustion


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def analyze_day_v2(date_str: str) -> dict:
    """Complete analysis with FIXED calibration"""
    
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
        'lr_buyers_pct': None,
        
        # GEX
        'gex_total': None,
        'gex_sign': None,
        
        # VRP
        'atm_iv': None,
        'rv_annualized': None,
        'vrp': None,
        'vrp_signal': None,
        
        # Bursts & Liquidity
        'total_bursts': None,
        'total_pulls': None,
        'total_replenishes': None,
        
        # Hurst
        'hurst': None,
        'hurst_regime': None,
        
        # VPIN (proxy from OBI)
        'vpin_mean': None,
        'vpin_max': None,
        'vpin_p95': None,
        
        # CVD
        'cvd_final': None,
        'cvd_direction': None,
        
        # Move causes (RECALIBRATED)
        'cause_trade_pct': None,
        'cause_vacuum_pct': None,
        'cause_forced_pct': None,
        'cause_mixed_pct': None,
        
        # Fear Edge (RELAXED)
        'fear_spike_sec': None,
        'fear_spike_pct': None,
        'fear_exhaustion_sec': None,
        'fear_exhaustion_pct': None,
        
        # Vol regime
        'vol_compression_pct': None,
        'vol_expansion_pct': None,
        
        # Playbook
        'sell_premium_allowed_pct': None,
        'no_trade_pct': None,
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
        
        # Get arrays
        spots = truths_df['spot'].to_numpy()
        rv_10 = truths_df['rv_10'].to_numpy()
        rv_30 = truths_df['rv_30'].to_numpy()
        rv_120 = truths_df['rv_120'].to_numpy()
        obi = truths_df['obi'].to_numpy()
        pulls = truths_df['pull_event'].to_numpy().astype(np.float64)
        replenishes = truths_df['replenish_event'].to_numpy().astype(np.float64)
        ce_spread = truths_df['ce_spread'].to_numpy()
        ce_bid_depth = truths_df['ce_bid_depth'].to_numpy()
        n = len(spots)
        
        # ===== HURST =====
        result['hurst'] = round(compute_hurst(spots), 3)
        if result['hurst'] < 0.45:
            result['hurst_regime'] = 'MEAN_REVERT'
        elif result['hurst'] > 0.55:
            result['hurst_regime'] = 'TRENDING'
        else:
            result['hurst_regime'] = 'RANDOM_WALK'
        
        # ===== VPIN (proxy from OBI) =====
        vpin = compute_vpin_from_obi(obi, 60)
        valid_vpin = vpin[vpin > 0]
        if len(valid_vpin) > 0:
            result['vpin_mean'] = round(float(np.mean(valid_vpin)), 4)
            result['vpin_max'] = round(float(np.max(valid_vpin)), 4)
            result['vpin_p95'] = round(float(np.percentile(valid_vpin, 95)), 4)
        
        # ===== CVD (from OBI) =====
        cvd = compute_cvd_from_obi(obi)
        result['cvd_final'] = round(float(cvd[-1]), 2)
        result['cvd_direction'] = 'BUY' if cvd[-1] > 0 else 'SELL'
        
        # ===== LEE-READY =====
        atm_df = raw_df.filter(pl.col('strike') == result['atm_strike'])
        if len(atm_df) > 100:
            prices = atm_df['price'].to_numpy().astype(np.float64)
            mids = atm_df['mid_price'].to_numpy().astype(np.float64)
            valid = ~np.isnan(mids) & ~np.isnan(prices) & (prices > 0)
            prices = prices[valid]
            mids = mids[valid]
            
            if len(prices) > 0:
                buyers = np.sum(prices > mids)
                sellers = np.sum(prices < mids)
                total = buyers + sellers
                result['lr_buyers'] = int(buyers)
                result['lr_sellers'] = int(sellers)
                result['lr_buyers_pct'] = round(buyers / total * 100, 2) if total > 0 else None
        
        # ===== MOVE CAUSES (RECALIBRATED) =====
        spot_changes = np.diff(spots, prepend=spots[0])
        depth_changes = np.diff(ce_bid_depth, prepend=ce_bid_depth[0])
        spread_changes = np.diff(ce_spread, prepend=ce_spread[0])
        
        causes = classify_moves_recalibrated(
            spot_changes, depth_changes, spread_changes,
            replenishes, pulls, rv_10, result['dte']
        )
        
        result['cause_trade_pct'] = round(np.sum(causes == 1) / n * 100, 2)
        result['cause_vacuum_pct'] = round(np.sum(causes == 2) / n * 100, 2)
        result['cause_forced_pct'] = round(np.sum(causes == 3) / n * 100, 2)
        result['cause_mixed_pct'] = round(np.sum(causes == 4) / n * 100, 2)
        
        # ===== FEAR EDGE (RELAXED) =====
        fear_spike, fear_exhaust = detect_fear_relaxed(
            spots, rv_10, rv_30, rv_120, obi, pulls, replenishes
        )
        
        result['fear_spike_sec'] = int(np.sum(fear_spike))
        result['fear_spike_pct'] = round(np.sum(fear_spike) / n * 100, 2)
        result['fear_exhaustion_sec'] = int(np.sum(fear_exhaust))
        result['fear_exhaustion_pct'] = round(np.sum(fear_exhaust) / n * 100, 2)
        
        # ===== VOL REGIME =====
        valid_rv = rv_120 > 0
        if np.sum(valid_rv) > 0:
            compression = (rv_10 < rv_30) & (rv_30 < rv_120) & valid_rv
            expansion = (rv_10 > rv_30) & (rv_30 > rv_120) & valid_rv
            result['vol_compression_pct'] = round(np.sum(compression) / np.sum(valid_rv) * 100, 2)
            result['vol_expansion_pct'] = round(np.sum(expansion) / np.sum(valid_rv) * 100, 2)
        
        # ===== PLAYBOOK =====
        sell_allowed = truths_df.filter(
            (pl.col('market_state') == 1) | (pl.col('market_state') == 7)
        )
        no_trade = truths_df.filter(
            (pl.col('market_state') == 3) |
            (pl.col('market_state') == 6) |
            (pl.col('market_state') == 8)
        )
        result['sell_premium_allowed_pct'] = round(len(sell_allowed) / n * 100, 2)
        result['no_trade_pct'] = round(len(no_trade) / n * 100, 2)
        
        # ===== VRP =====
        if result['dte'] > 0:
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
                    def calc_iv(price, spot, strike, dte, is_call, r=0.05):
                        if price <= 0 or spot <= 0 or dte <= 0:
                            return np.nan
                        T = max(dte / 365.0, 0.001)
                        sigma = 0.3
                        for _ in range(50):
                            try:
                                d1 = (np.log(spot/strike) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
                                d2 = d1 - sigma * np.sqrt(T)
                                if is_call:
                                    p = spot * norm.cdf(d1) - strike * np.exp(-r*T) * norm.cdf(d2)
                                else:
                                    p = strike * np.exp(-r*T) * norm.cdf(-d2) - spot * norm.cdf(-d1)
                                vega = spot * np.sqrt(T) * norm.pdf(d1)
                                if vega < 0.0001:
                                    break
                                sigma += (price - p) / vega
                                sigma = max(0.01, min(5.0, sigma))
                                if abs(price - p) < 0.01:
                                    break
                            except:
                                break
                        return sigma if 0.01 < sigma < 5 else np.nan
                    
                    ce_iv = calc_iv(ce_mid, result['spot_median'], result['atm_strike'], result['dte'], True)
                    pe_iv = calc_iv(pe_mid, result['spot_median'], result['atm_strike'], result['dte'], False)
                    
                    if not np.isnan(ce_iv) and not np.isnan(pe_iv):
                        atm_iv = (ce_iv + pe_iv) / 2
                        result['atm_iv'] = round(atm_iv * 100, 2)
                        
                        rv_vals = rv_10[rv_10 > 0]
                        if len(rv_vals) > 0:
                            rv_annual = np.mean(rv_vals) * np.sqrt(252 * 6.25 * 3600)
                            result['rv_annualized'] = round(rv_annual * 100, 2)
                            result['vrp'] = round((atm_iv - rv_annual) * 100, 2)
                            result['vrp_signal'] = 'SELL_VOL' if result['vrp'] > 0 else 'BUY_VOL'
        
        # ===== GEX (simplified) =====
        if result['dte'] > 0:
            strike_data = (
                raw_df.group_by(['strike', 'opt_type'])
                .agg([pl.col('oi').last().alias('oi')])
                .filter(pl.col('oi') > 0)
            )
            
            total_gex = 0.0
            for row in strike_data.iter_rows(named=True):
                oi = row['oi']
                strike = row['strike']
                is_call = row['opt_type'] == 'CE'
                
                T = max(result['dte'] / 365.0, 0.001)
                moneyness = abs(result['spot_median'] - strike) / result['spot_median']
                
                gamma_approx = 0.5 / (result['spot_median'] * 0.2 * np.sqrt(T)) if moneyness < 0.05 else 0.1 / (result['spot_median'] * 0.2 * np.sqrt(T))
                
                gex = oi * gamma_approx * 15 * result['spot_median']**2 / 1e9
                if is_call:
                    gex = -gex
                total_gex += gex
            
            result['gex_total'] = round(total_gex, 2)
            result['gex_sign'] = 'POSITIVE' if total_gex > 0 else 'NEGATIVE'
        
        result['status'] = 'success'
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        traceback.print_exc()
    
    return result


def main():
    print("=" * 70)
    print("COMPLETE MARKET TRUTH ANALYSIS v2 - FIXED CALIBRATION")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    dates = sorted([d.name for d in DATA_PATH.iterdir() 
                   if d.is_dir() and d.name.startswith('20')])
    
    print(f"Processing {len(dates)} dates...")
    print()
    
    all_results = []
    
    for i, date_str in enumerate(dates):
        print(f"[{i+1}/{len(dates)}] {date_str}...", end=" ", flush=True)
        
        result = analyze_day_v2(date_str)
        all_results.append(result)
        
        if result['status'] == 'success':
            print(f"Trade={result['cause_trade_pct']}%, Vacuum={result['cause_vacuum_pct']}%, FearSpike={result['fear_spike_pct']}%")
        else:
            print(f"FAILED: {result['status']}")
    
    # Save
    json_path = OUTPUT_PATH / "complete_market_truths_v2.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    csv_path = OUTPUT_PATH / "complete_market_truths_v2.csv"
    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
    
    print()
    print(f"Saved: {csv_path}")
    
    # Summary
    print()
    print("=" * 70)
    print("SUMMARY - CALIBRATION CHECK")
    print("=" * 70)
    
    ok = [r for r in all_results if r['status'] == 'success']
    print(f"Success: {len(ok)} / {len(all_results)}")
    
    if ok:
        # Move causes
        trades = [r['cause_trade_pct'] for r in ok if r['cause_trade_pct'] is not None]
        vacuums = [r['cause_vacuum_pct'] for r in ok if r['cause_vacuum_pct'] is not None]
        forced = [r['cause_forced_pct'] for r in ok if r['cause_forced_pct'] is not None]
        mixed = [r['cause_mixed_pct'] for r in ok if r['cause_mixed_pct'] is not None]
        
        print(f"\nMove Causes (target: Trade 10-30%, Vacuum 5-15%):")
        print(f"  Trade-driven: avg {np.mean(trades):.2f}% [min={min(trades):.1f}, max={max(trades):.1f}]")
        print(f"  Vacuum-driven: avg {np.mean(vacuums):.2f}% [min={min(vacuums):.1f}, max={max(vacuums):.1f}]")
        print(f"  Forced: avg {np.mean(forced):.2f}%")
        print(f"  Mixed: avg {np.mean(mixed):.2f}%")
        
        # Fear Edge
        spikes = [r['fear_spike_pct'] for r in ok if r['fear_spike_pct'] is not None]
        exhausts = [r['fear_exhaustion_pct'] for r in ok if r['fear_exhaustion_pct'] is not None]
        
        print(f"\nFear Edge (target: Spike 1-5%, Exhaustion 10-20%):")
        print(f"  Fear Spike: avg {np.mean(spikes):.2f}% [min={min(spikes):.1f}, max={max(spikes):.1f}]")
        print(f"  Fear Exhaustion: avg {np.mean(exhausts):.2f}% [min={min(exhausts):.1f}, max={max(exhausts):.1f}]")
        
        # VPIN
        vpins = [r['vpin_mean'] for r in ok if r['vpin_mean'] is not None]
        print(f"\nVPIN (proxy from OBI):")
        print(f"  Mean: {np.mean(vpins):.4f} [min={min(vpins):.4f}, max={max(vpins):.4f}]")
    
    print()
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
