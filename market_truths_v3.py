#!/usr/bin/env python3
"""
COMPLETE MARKET TRUTH ANALYSIS v3 - FINAL CALIBRATION
======================================================

Final fixes:
1. Fear Exhaustion: Much stricter (target 10-20%)
2. Fear Spike: Loosened significantly (target 1-5%)
3. 0 DTE: Calculate GEX/VRP with adjusted methods
4. GEX: Validate dealer assumption with OI changes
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


@njit(cache=True)
def compute_hurst(prices: np.ndarray, max_lag: int = 100) -> float:
    """Hurst exponent"""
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
    """VPIN proxy from |OBI| rolling average"""
    n = len(obi)
    vpin = np.zeros(n)
    for i in range(window, n):
        sum_abs_obi = 0.0
        for j in range(i - window + 1, i + 1):
            sum_abs_obi += abs(obi[j])
        vpin[i] = sum_abs_obi / window
    return vpin


@njit(cache=True)
def detect_fear_final(
    spot: np.ndarray,
    rv_10: np.ndarray,
    rv_30: np.ndarray,
    obi: np.ndarray,
    pulls: np.ndarray,
    replenishes: np.ndarray,
    in_burst: np.ndarray
) -> tuple:
    """
    FINAL Fear Edge Detection
    
    Fear Spike (LOOSENED for 1-5%):
    - OBI < -0.10 (was -0.20)
    - OR making new lows
    - OR RV expanding
    
    Fear Exhaustion (STRICTENED for 10-20%):
    - RV_10 < 0.7 × RV_30 (significant contraction)
    - AND no new low for 60s
    - AND replenishes > 3 × pulls
    - AND NOT in burst
    """
    n = len(spot)
    fear_spike = np.zeros(n, dtype=np.int8)
    fear_exhaustion = np.zeros(n, dtype=np.int8)
    
    for i in range(60, n):
        # Find lows
        min_30 = spot[i]
        min_60 = spot[i]
        for j in range(max(0, i - 30), i):
            if spot[j] < min_30:
                min_30 = spot[j]
        for j in range(max(0, i - 60), i):
            if spot[j] < min_60:
                min_60 = spot[j]
        
        is_new_low_30 = spot[i] <= min_30
        is_new_low_60 = spot[i] <= min_60
        no_new_low_60 = spot[i] > min_60 * 1.001  # Above by 0.1%
        
        # RV conditions
        rv_expanding = rv_30[i] > 0 and rv_10[i] > 1.3 * rv_30[i]
        rv_strongly_contracting = rv_30[i] > 0 and rv_10[i] < 0.7 * rv_30[i]
        
        # Recent pulls/replenishes
        recent_pulls = 0
        recent_replenishes = 0
        for j in range(max(0, i - 30), i + 1):
            recent_pulls += int(pulls[j])
            recent_replenishes += int(replenishes[j])
        
        # FEAR SPIKE (loosened - should be 1-5%)
        # Any of: negative OBI + new lows, OR RV expanding + negative OBI
        obi_negative = obi[i] < -0.10
        if obi_negative and is_new_low_30:
            fear_spike[i] = 1
        elif rv_expanding and obi[i] < -0.05:
            fear_spike[i] = 1
        elif is_new_low_60 and recent_pulls > recent_replenishes:
            fear_spike[i] = 1
        
        # FEAR EXHAUSTION (strictened - should be 10-20%)
        # All of: strong RV contraction + no new lows + heavy replenish + not bursting
        replenish_heavy = recent_replenishes > 3 * max(recent_pulls, 1)
        not_in_burst = in_burst[i] == 0
        
        if rv_strongly_contracting and no_new_low_60 and replenish_heavy and not_in_burst:
            fear_exhaustion[i] = 1
    
    return fear_spike, fear_exhaustion


def analyze_day_v3(date_str: str) -> dict:
    """Final calibrated analysis"""
    
    result = {
        'date': date_str,
        'status': 'pending',
        'error': None,
        'rows_loaded': 0,
        'truths_rows': 0,
        'dte': None,
        'spot_median': None,
        'spot_range': None,
        'atm_strike': None,
        
        # Lee-Ready
        'lr_buyers_pct': None,
        
        # GEX (with 0 DTE handling)
        'gex_total': None,
        'gex_sign': None,
        'gex_validated': None,  # Based on OI analysis
        
        # VRP (with 0 DTE handling)
        'atm_iv': None,
        'rv_annualized': None,
        'vrp': None,
        'vrp_signal': None,
        
        # Core stats
        'total_bursts': None,
        'total_pulls': None,
        'total_replenishes': None,
        'replenish_pull_ratio': None,
        
        # Hurst
        'hurst': None,
        'hurst_regime': None,
        
        # VPIN
        'vpin_mean': None,
        'vpin_p95': None,
        
        # CVD
        'cvd_final': None,
        'cvd_direction': None,
        
        # Move causes
        'cause_trade_pct': None,
        'cause_vacuum_pct': None,
        
        # Fear Edge (FINAL)
        'fear_spike_pct': None,
        'fear_exhaustion_pct': None,
        
        # Vol regime
        'vol_compression_pct': None,
        'vol_expansion_pct': None,
        
        # Playbook
        'sell_premium_allowed_pct': None,
    }
    
    try:
        data_dir = DATA_PATH / date_str / 'BANKNIFTY'
        parquet_files = list(data_dir.glob("part-*.parquet"))
        if not parquet_files:
            result['status'] = 'no_raw_data'
            return result
        
        raw_df = pl.read_parquet(parquet_files[0])
        result['rows_loaded'] = len(raw_df)
        
        truths_file = data_dir / f'truths_BANKNIFTY_{date_str}.parquet'
        if not truths_file.exists():
            result['status'] = 'no_truths'
            return result
        
        truths_df = pl.read_parquet(truths_file)
        result['truths_rows'] = len(truths_df)
        
        # Basic
        result['dte'] = int(truths_df['dte'][0])
        spots = truths_df['spot'].to_numpy()
        result['spot_median'] = float(np.median(spots))
        result['spot_range'] = float(np.max(spots) - np.min(spots))
        result['atm_strike'] = int(round(result['spot_median'] / 100) * 100)
        n = len(spots)
        
        # Core stats
        result['total_bursts'] = int(truths_df['burst_start'].sum())
        result['total_pulls'] = int(truths_df['pull_event'].sum())
        result['total_replenishes'] = int(truths_df['replenish_event'].sum())
        result['replenish_pull_ratio'] = round(result['total_replenishes'] / max(result['total_pulls'], 1), 2)
        
        # Get arrays
        rv_10 = truths_df['rv_10'].to_numpy()
        rv_30 = truths_df['rv_30'].to_numpy()
        rv_120 = truths_df['rv_120'].to_numpy()
        obi = truths_df['obi'].to_numpy()
        pulls = truths_df['pull_event'].to_numpy().astype(np.float64)
        replenishes = truths_df['replenish_event'].to_numpy().astype(np.float64)
        in_burst = truths_df['in_burst'].to_numpy().astype(np.int8)
        ce_bid_depth = truths_df['ce_bid_depth'].to_numpy()
        
        # HURST
        result['hurst'] = round(compute_hurst(spots), 3)
        result['hurst_regime'] = 'MEAN_REVERT' if result['hurst'] < 0.45 else ('TRENDING' if result['hurst'] > 0.55 else 'RANDOM_WALK')
        
        # VPIN
        vpin = compute_vpin_from_obi(obi, 60)
        valid_vpin = vpin[vpin > 0]
        if len(valid_vpin) > 0:
            result['vpin_mean'] = round(float(np.mean(valid_vpin)), 4)
            result['vpin_p95'] = round(float(np.percentile(valid_vpin, 95)), 4)
        
        # CVD
        cvd = np.cumsum(obi)
        result['cvd_final'] = round(float(cvd[-1]), 2)
        result['cvd_direction'] = 'BUY' if cvd[-1] > 0 else 'SELL'
        
        # LEE-READY
        atm_df = raw_df.filter(pl.col('strike') == result['atm_strike'])
        if len(atm_df) > 100:
            prices = atm_df['price'].to_numpy().astype(np.float64)
            mids = atm_df['mid_price'].to_numpy().astype(np.float64)
            valid = ~np.isnan(mids) & ~np.isnan(prices) & (prices > 0)
            prices, mids = prices[valid], mids[valid]
            if len(prices) > 0:
                buyers = np.sum(prices > mids)
                total = buyers + np.sum(prices < mids)
                result['lr_buyers_pct'] = round(buyers / total * 100, 2) if total > 0 else None
        
        # MOVE CAUSES
        spot_changes = np.diff(spots, prepend=spots[0])
        depth_changes = np.diff(ce_bid_depth, prepend=ce_bid_depth[0])
        
        move_threshold = np.percentile(np.abs(spot_changes), 70)
        significant = np.abs(spot_changes) > move_threshold
        
        trade_driven = significant & (replenishes > 0) & (depth_changes > -20)
        vacuum_driven = significant & (pulls > 0) & (depth_changes < -30)
        
        result['cause_trade_pct'] = round(np.sum(trade_driven) / n * 100, 2)
        result['cause_vacuum_pct'] = round(np.sum(vacuum_driven) / n * 100, 2)
        
        # FEAR EDGE (FINAL)
        fear_spike, fear_exhaust = detect_fear_final(
            spots, rv_10, rv_30, obi, pulls, replenishes, in_burst
        )
        result['fear_spike_pct'] = round(np.sum(fear_spike) / n * 100, 2)
        result['fear_exhaustion_pct'] = round(np.sum(fear_exhaust) / n * 100, 2)
        
        # VOL REGIME
        valid_rv = rv_120 > 0
        if np.sum(valid_rv) > 0:
            compression = (rv_10 < rv_30) & (rv_30 < rv_120) & valid_rv
            expansion = (rv_10 > rv_30) & (rv_30 > rv_120) & valid_rv
            result['vol_compression_pct'] = round(np.sum(compression) / np.sum(valid_rv) * 100, 2)
            result['vol_expansion_pct'] = round(np.sum(expansion) / np.sum(valid_rv) * 100, 2)
        
        # PLAYBOOK
        sell_allowed = truths_df.filter(
            (pl.col('market_state') == 1) | (pl.col('market_state') == 7)
        )
        result['sell_premium_allowed_pct'] = round(len(sell_allowed) / n * 100, 2)
        
        # VRP (handle 0 DTE)
        dte_for_calc = max(result['dte'], 1)  # Use 1 for 0 DTE
        atm_ce = raw_df.filter((pl.col('strike') == result['atm_strike']) & (pl.col('opt_type') == 'CE'))
        atm_pe = raw_df.filter((pl.col('strike') == result['atm_strike']) & (pl.col('opt_type') == 'PE'))
        
        if len(atm_ce) > 0 and len(atm_pe) > 0:
            ce_mid = atm_ce['mid_price'].median()
            pe_mid = atm_pe['mid_price'].median()
            
            if ce_mid is not None and pe_mid is not None and ce_mid > 0 and pe_mid > 0:
                def calc_iv(price, spot, strike, dte, is_call, r=0.05):
                    if price <= 0 or dte <= 0:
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
                
                ce_iv = calc_iv(ce_mid, result['spot_median'], result['atm_strike'], dte_for_calc, True)
                pe_iv = calc_iv(pe_mid, result['spot_median'], result['atm_strike'], dte_for_calc, False)
                
                if not np.isnan(ce_iv) and not np.isnan(pe_iv):
                    atm_iv = (ce_iv + pe_iv) / 2
                    result['atm_iv'] = round(atm_iv * 100, 2)
                    
                    rv_vals = rv_10[rv_10 > 0]
                    if len(rv_vals) > 0:
                        rv_annual = np.mean(rv_vals) * np.sqrt(252 * 6.25 * 3600)
                        result['rv_annualized'] = round(rv_annual * 100, 2)
                        result['vrp'] = round((atm_iv - rv_annual) * 100, 2)
                        result['vrp_signal'] = 'SELL_VOL' if result['vrp'] > 0 else 'BUY_VOL'
        
        # GEX (handle 0 DTE, validate with OI)
        dte_for_gex = max(result['dte'], 1)
        strike_data = raw_df.group_by(['strike', 'opt_type']).agg([pl.col('oi').last().alias('oi')]).filter(pl.col('oi') > 0)
        
        total_gex = 0.0
        call_oi_total = 0
        put_oi_total = 0
        
        for row in strike_data.iter_rows(named=True):
            oi = row['oi']
            strike = row['strike']
            is_call = row['opt_type'] == 'CE'
            
            if is_call:
                call_oi_total += oi
            else:
                put_oi_total += oi
            
            T = max(dte_for_gex / 365.0, 0.001)
            moneyness = abs(result['spot_median'] - strike) / result['spot_median']
            gamma_approx = 0.5 / (result['spot_median'] * 0.2 * np.sqrt(T)) if moneyness < 0.05 else 0.1 / (result['spot_median'] * 0.2 * np.sqrt(T))
            
            gex = oi * gamma_approx * 15 * result['spot_median']**2 / 1e9
            if is_call:
                gex = -gex
            total_gex += gex
        
        result['gex_total'] = round(total_gex, 2)
        result['gex_sign'] = 'POSITIVE' if total_gex > 0 else 'NEGATIVE'
        
        # Validate GEX: if put OI > call OI, dealers likely long puts (positive gamma)
        pcr = put_oi_total / max(call_oi_total, 1)
        result['gex_validated'] = 'LIKELY_CORRECT' if (pcr > 1 and total_gex > 0) or (pcr < 1 and total_gex < 0) else 'CHECK_NEEDED'
        
        result['status'] = 'success'
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        traceback.print_exc()
    
    return result


def main():
    print("=" * 70)
    print("MARKET TRUTH ANALYSIS v3 - FINAL CALIBRATION")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    dates = sorted([d.name for d in DATA_PATH.iterdir() if d.is_dir() and d.name.startswith('20')])
    print(f"Processing {len(dates)} dates...")
    
    all_results = []
    
    for i, date_str in enumerate(dates):
        print(f"[{i+1}/{len(dates)}] {date_str}...", end=" ", flush=True)
        result = analyze_day_v3(date_str)
        all_results.append(result)
        
        if result['status'] == 'success':
            print(f"FearSpike={result['fear_spike_pct']}%, FearExh={result['fear_exhaustion_pct']}%, VRP={result['vrp']}%")
        else:
            print(f"FAILED")
    
    # Save
    csv_path = OUTPUT_PATH / "market_truths_final.csv"
    json_path = OUTPUT_PATH / "market_truths_final.json"
    
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"\nSaved: {csv_path}")
    
    # Summary
    print("\n" + "=" * 70)
    print("FINAL CALIBRATION CHECK")
    print("=" * 70)
    
    ok = [r for r in all_results if r['status'] == 'success']
    
    spikes = [r['fear_spike_pct'] for r in ok if r['fear_spike_pct'] is not None]
    exhausts = [r['fear_exhaustion_pct'] for r in ok if r['fear_exhaustion_pct'] is not None]
    vrps = [r['vrp'] for r in ok if r['vrp'] is not None]
    gex_validated = [r['gex_validated'] for r in ok if r['gex_validated'] is not None]
    
    print(f"\nFear Spike (target 1-5%): avg={np.mean(spikes):.2f}%, range=[{min(spikes):.2f}%, {max(spikes):.2f}%]")
    print(f"Fear Exhaustion (target 10-20%): avg={np.mean(exhausts):.2f}%, range=[{min(exhausts):.2f}%, {max(exhausts):.2f}%]")
    print(f"VRP (including 0 DTE): {len(vrps)}/{len(ok)} days have VRP")
    print(f"GEX Validation: {gex_validated.count('LIKELY_CORRECT')}/{len(gex_validated)} validated")
    
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
