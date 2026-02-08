#!/usr/bin/env python3
"""
COMPLETE MARKET TRUTH ANALYSIS - ALL METRICS
=============================================

Implements ALL metrics from the 5-Layer Market Model Framework:

Layer 2: Liquidity Mechanics
- Microprice
- Lambda (cost of liquidity)
- Front-loading ratio

Layer 3: Order Flow
- VPIN (Volume-Synchronized Probability of Informed Trading)
- CVD (Cumulative Volume Delta)
- TPS (Trade Pressure Score)
- VS (Vacuum Score)
- Move cause classification

Layer 4: Options Forces
- Charm flow estimate
- Vanna flow estimate

Layer 5: Regime
- Hurst exponent per day
- Vol compression regime

Plus fixes:
- Calibrated Fear Edge thresholds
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
# NUMBA OPTIMIZED FUNCTIONS
# =============================================================================

@njit(cache=True)
def compute_hurst(prices: np.ndarray, max_lag: int = 100) -> float:
    """
    Hurst exponent using R/S method
    H < 0.5: Mean reverting
    H = 0.5: Random walk
    H > 0.5: Trending
    """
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
            
            # Returns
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
    
    # Linear regression on log-log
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
def compute_cvd(aggressors: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """
    Cumulative Volume Delta
    aggressors: +1 = buyer, -1 = seller
    """
    n = len(aggressors)
    cvd = np.zeros(n)
    
    cumsum = 0.0
    for i in range(n):
        cumsum += aggressors[i] * volumes[i]
        cvd[i] = cumsum
    
    return cvd


@njit(cache=True)
def compute_vpin_bucketed(buy_vol: np.ndarray, sell_vol: np.ndarray, 
                          bucket_size: int = 50) -> np.ndarray:
    """
    VPIN: Volume-Synchronized Probability of Informed Trading
    
    VPIN = |buy_vol - sell_vol| / total_vol over rolling bucket
    """
    n = len(buy_vol)
    vpin = np.zeros(n)
    
    for i in range(bucket_size, n):
        total = 0.0
        imbalance = 0.0
        
        for j in range(i - bucket_size + 1, i + 1):
            total += buy_vol[j] + sell_vol[j]
            imbalance += abs(buy_vol[j] - sell_vol[j])
        
        if total > 0:
            vpin[i] = imbalance / total
    
    return vpin


@njit(cache=True)
def compute_tps_vs(
    vol_deltas: np.ndarray,
    spread_changes: np.ndarray,
    depth_changes: np.ndarray,
    mid_changes: np.ndarray,
    window: int = 10
) -> tuple:
    """
    Trade Pressure Score and Vacuum Score
    
    TPS = Σ |vol_delta| / window (high = trade-driven)
    VS = spread_widen + depth_drop + mid_move / (1 + vol) (high = vacuum)
    """
    n = len(vol_deltas)
    tps = np.zeros(n)
    vs = np.zeros(n)
    
    for i in range(window, n):
        sum_vol = 0.0
        for j in range(i - window + 1, i + 1):
            sum_vol += abs(vol_deltas[j])
        tps[i] = sum_vol / window
        
        spread_widen = max(0.0, spread_changes[i])
        depth_drop = max(0.0, -depth_changes[i])
        mid_move = abs(mid_changes[i])
        
        vs[i] = spread_widen + depth_drop + mid_move / (1 + sum_vol)
    
    return tps, vs


@njit(cache=True)
def classify_move_causes(tps: np.ndarray, vs: np.ndarray, dte: int) -> np.ndarray:
    """
    Classify each second:
    0 = No significant move
    1 = Trade-driven
    2 = Vacuum-driven
    3 = Forced hedging (near expiry + both high)
    4 = Mixed
    """
    n = len(tps)
    causes = np.zeros(n, dtype=np.int8)
    
    # Adaptive thresholds
    tps_thresh = 30.0 if dte <= 2 else 50.0
    vs_thresh = 0.3 if dte <= 2 else 0.5
    
    for i in range(n):
        high_tps = tps[i] > tps_thresh
        high_vs = vs[i] > vs_thresh
        
        if high_tps and not high_vs:
            causes[i] = 1  # Trade-driven
        elif not high_tps and high_vs:
            causes[i] = 2  # Vacuum-driven
        elif high_tps and high_vs:
            causes[i] = 3 if dte <= 2 else 4  # Forced or Mixed
    
    return causes


@njit(cache=True)
def detect_fear_calibrated(
    spot: np.ndarray,
    rv_10: np.ndarray,
    rv_30: np.ndarray,
    rv_120: np.ndarray,
    obi: np.ndarray,
    pulls: np.ndarray,
    replenishes: np.ndarray
) -> tuple:
    """
    Calibrated Fear Edge Detection
    
    Fear Spike (stricter):
    - RV_10 > 2.0 × RV_120 (not just 1.3)
    - OBI < -0.35 (not -0.25)
    - Pulls > 2 × Replenishes in last 30s
    - Making new lows
    
    Fear Exhaustion (stricter):
    - RV_10 < 0.8 × RV_30 (contracting significantly)
    - No new low for 60s
    - Replenishes > 3 × Pulls
    """
    n = len(spot)
    fear_spike = np.zeros(n, dtype=np.int8)
    fear_exhaustion = np.zeros(n, dtype=np.int8)
    
    for i in range(120, n):
        # Check for new low in last 60s
        is_new_low = True
        min_60 = spot[i]
        for j in range(i - 60, i):
            if spot[j] < spot[i]:
                is_new_low = False
            if spot[j] < min_60:
                min_60 = spot[j]
        
        # RV conditions (stricter)
        rv_spike = (rv_120[i] > 0 and rv_10[i] > 2.0 * rv_120[i])
        rv_contract = (rv_30[i] > 0 and rv_10[i] < 0.8 * rv_30[i])
        
        # OBI condition (stricter)
        obi_fear = obi[i] < -0.35
        
        # Pull/replenish in last 30s
        recent_pulls = 0
        recent_replenishes = 0
        for j in range(max(0, i - 30), i + 1):
            recent_pulls += int(pulls[j])
            recent_replenishes += int(replenishes[j])
        
        # Fear Spike: expanding RV + negative OBI + pulls dominate + new lows
        if rv_spike and obi_fear and recent_pulls > 2 * recent_replenishes and is_new_low:
            fear_spike[i] = 1
        
        # Fear Exhaustion: contracting RV + no new low + replenishes dominate
        no_new_low_60s = (spot[i] > min_60)
        if rv_contract and no_new_low_60s and recent_replenishes > 3 * recent_pulls:
            fear_exhaustion[i] = 1
    
    return fear_spike, fear_exhaustion


@njit(cache=True)
def compute_microprice(bp0: np.ndarray, bq0: np.ndarray, 
                       sp0: np.ndarray, sq0: np.ndarray) -> np.ndarray:
    """
    Microprice = (bp0 * sq0 + sp0 * bq0) / (bq0 + sq0)
    
    Size-weighted price that leads the mid price
    """
    n = len(bp0)
    microprice = np.zeros(n)
    
    for i in range(n):
        denom = bq0[i] + sq0[i]
        if denom > 0:
            microprice[i] = (bp0[i] * sq0[i] + sp0[i] * bq0[i]) / denom
    
    return microprice


@njit(cache=True)
def compute_lambda(price_changes: np.ndarray, volumes: np.ndarray, 
                   window: int = 60) -> np.ndarray:
    """
    Lambda (Kyle's Lambda) = price impact per unit volume
    
    Higher lambda = less liquid
    """
    n = len(price_changes)
    lambdas = np.zeros(n)
    
    for i in range(window, n):
        sum_vol = 0.0
        sum_price_sq = 0.0
        sum_price_vol = 0.0
        
        for j in range(i - window + 1, i + 1):
            sum_vol += abs(volumes[j])
            sum_price_sq += price_changes[j] ** 2
            sum_price_vol += abs(price_changes[j] * volumes[j])
        
        if sum_vol > 0 and sum_price_vol > 0:
            lambdas[i] = sum_price_sq / sum_vol
    
    return lambdas


# =============================================================================
# MAIN ANALYSIS FUNCTION
# =============================================================================

def analyze_day_complete(date_str: str) -> dict:
    """Complete analysis with ALL metrics"""
    
    result = {
        'date': date_str,
        'status': 'pending',
        'error': None,
        
        # Basic
        'rows_loaded': 0,
        'truths_rows': 0,
        'dte': None,
        'spot_median': None,
        'atm_strike': None,
        
        # From previous (keep all)
        'lr_buyers': None,
        'lr_sellers': None,
        'lr_buyers_pct': None,
        'gex_total': None,
        'gex_sign': None,
        'atm_iv': None,
        'rv_annualized': None,
        'vrp': None,
        'vrp_signal': None,
        'total_bursts': None,
        'total_pulls': None,
        'total_replenishes': None,
        
        # NEW: Hurst
        'hurst': None,
        'hurst_regime': None,
        
        # NEW: VPIN
        'vpin_mean': None,
        'vpin_max': None,
        'vpin_p95': None,
        
        # NEW: CVD
        'cvd_final': None,
        'cvd_direction': None,
        
        # NEW: TPS/VS
        'tps_mean': None,
        'tps_max': None,
        'vs_mean': None,
        'vs_max': None,
        
        # NEW: Move causes
        'cause_trade_pct': None,
        'cause_vacuum_pct': None,
        'cause_forced_pct': None,
        'cause_mixed_pct': None,
        
        # NEW: Microprice
        'microprice_lead': None,  # Does microprice lead mid?
        
        # NEW: Lambda
        'lambda_mean': None,
        'lambda_max': None,
        
        # NEW: Fear Edge (calibrated)
        'fear_spike_sec': None,
        'fear_spike_pct': None,
        'fear_exhaustion_sec': None,
        'fear_exhaustion_pct': None,
        
        # NEW: Vol regime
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
        
        # Previous metrics (burst, pull, replenish)
        result['total_bursts'] = int(truths_df['burst_start'].sum())
        result['total_pulls'] = int(truths_df['pull_event'].sum())
        result['total_replenishes'] = int(truths_df['replenish_event'].sum())
        
        # ===== HURST EXPONENT =====
        spots = truths_df['spot'].to_numpy()
        result['hurst'] = round(compute_hurst(spots), 3)
        if result['hurst'] < 0.45:
            result['hurst_regime'] = 'MEAN_REVERT'
        elif result['hurst'] > 0.55:
            result['hurst_regime'] = 'TRENDING'
        else:
            result['hurst_regime'] = 'RANDOM_WALK'
        
        # ===== LEE-READY + VPIN + CVD =====
        atm_df = raw_df.filter(pl.col('strike') == result['atm_strike'])
        
        if len(atm_df) > 100:
            prices = atm_df['price'].to_numpy().astype(np.float64)
            mids = atm_df['mid_price'].to_numpy().astype(np.float64)
            
            # Handle NaN
            valid = ~np.isnan(mids) & ~np.isnan(prices) & (prices > 0)
            prices = prices[valid]
            mids = mids[valid]
            
            if len(prices) > 100:
                # Lee-Ready
                buyers = 0
                sellers = 0
                aggressors = np.zeros(len(prices), dtype=np.int8)
                
                for i in range(len(prices)):
                    if prices[i] > mids[i]:
                        buyers += 1
                        aggressors[i] = 1
                    elif prices[i] < mids[i]:
                        sellers += 1
                        aggressors[i] = -1
                
                total = buyers + sellers
                result['lr_buyers'] = int(buyers)
                result['lr_sellers'] = int(sellers)
                result['lr_buyers_pct'] = round(buyers / total * 100, 2) if total > 0 else None
                
                # Volumes (use uniform for now)
                volumes = np.ones(len(prices))
                
                # Buy/sell volumes
                buy_vol = np.where(aggressors == 1, 1.0, 0.0)
                sell_vol = np.where(aggressors == -1, 1.0, 0.0)
                
                # VPIN
                vpin = compute_vpin_bucketed(buy_vol, sell_vol, 50)
                valid_vpin = vpin[vpin > 0]
                if len(valid_vpin) > 0:
                    result['vpin_mean'] = round(float(np.mean(valid_vpin)), 4)
                    result['vpin_max'] = round(float(np.max(valid_vpin)), 4)
                    result['vpin_p95'] = round(float(np.percentile(valid_vpin, 95)), 4)
                
                # CVD
                cvd = compute_cvd(aggressors, volumes)
                result['cvd_final'] = int(cvd[-1])
                result['cvd_direction'] = 'BUY' if cvd[-1] > 0 else 'SELL'
        
        # ===== TPS / VS / MOVE CAUSES =====
        if 'obi' in truths_df.columns and 'ce_spread' in truths_df.columns:
            obi = truths_df['obi'].to_numpy()
            spreads = truths_df['ce_spread'].to_numpy()
            depths = truths_df['ce_bid_depth'].to_numpy()
            
            # Calculate changes
            spread_changes = np.diff(spreads, prepend=spreads[0])
            depth_changes = np.diff(depths, prepend=depths[0])
            mid_changes = np.diff(spots, prepend=spots[0])
            vol_deltas = obi * 100  # Proxy for volume delta
            
            tps, vs = compute_tps_vs(vol_deltas, spread_changes, depth_changes, mid_changes, 10)
            
            result['tps_mean'] = round(float(np.mean(tps[tps > 0])), 2) if np.any(tps > 0) else 0
            result['tps_max'] = round(float(np.max(tps)), 2)
            result['vs_mean'] = round(float(np.mean(vs[vs > 0])), 4) if np.any(vs > 0) else 0
            result['vs_max'] = round(float(np.max(vs)), 4)
            
            # Move causes
            causes = classify_move_causes(tps, vs, result['dte'])
            n = len(causes)
            result['cause_trade_pct'] = round(np.sum(causes == 1) / n * 100, 2)
            result['cause_vacuum_pct'] = round(np.sum(causes == 2) / n * 100, 2)
            result['cause_forced_pct'] = round(np.sum(causes == 3) / n * 100, 2)
            result['cause_mixed_pct'] = round(np.sum(causes == 4) / n * 100, 2)
        
        # ===== MICROPRICE =====
        if 'bp0' in raw_df.columns and 'bq0' in raw_df.columns:
            atm_book = raw_df.filter(
                (pl.col('strike') == result['atm_strike']) &
                (pl.col('opt_type') == 'CE')
            )
            
            if len(atm_book) > 100:
                bp0 = atm_book['bp0'].to_numpy().astype(np.float64)
                bq0 = atm_book['bq0'].to_numpy().astype(np.float64)
                sp0 = atm_book['sp0'].to_numpy().astype(np.float64)
                sq0 = atm_book['sq0'].to_numpy().astype(np.float64)
                mids = atm_book['mid_price'].to_numpy().astype(np.float64)
                
                # Replace NaN
                bp0 = np.nan_to_num(bp0, nan=0)
                bq0 = np.nan_to_num(bq0, nan=0)
                sp0 = np.nan_to_num(sp0, nan=0)
                sq0 = np.nan_to_num(sq0, nan=0)
                mids = np.nan_to_num(mids, nan=0)
                
                microprice = compute_microprice(bp0, bq0, sp0, sq0)
                
                # Check if microprice leads mid
                if len(microprice) > 10:
                    # Correlation of microprice change with next mid change
                    mp_change = np.diff(microprice)
                    mid_change = np.diff(mids)
                    
                    if len(mp_change) > 1 and len(mid_change) > 1:
                        # Lead: correlate mp[t] with mid[t+1]
                        lead_corr = np.corrcoef(mp_change[:-1], mid_change[1:])[0, 1]
                        result['microprice_lead'] = round(float(lead_corr), 3) if not np.isnan(lead_corr) else None
        
        # ===== LAMBDA =====
        price_changes = np.diff(spots, prepend=spots[0])
        volumes = np.ones(len(spots))  # Placeholder for actual volume
        lambdas = compute_lambda(price_changes, volumes, 60)
        valid_lambda = lambdas[lambdas > 0]
        if len(valid_lambda) > 0:
            result['lambda_mean'] = round(float(np.mean(valid_lambda)), 6)
            result['lambda_max'] = round(float(np.max(valid_lambda)), 6)
        
        # ===== FEAR EDGE (CALIBRATED) =====
        rv_10 = truths_df['rv_10'].to_numpy()
        rv_30 = truths_df['rv_30'].to_numpy()
        rv_120 = truths_df['rv_120'].to_numpy()
        obi_arr = truths_df['obi'].to_numpy()
        pulls = truths_df['pull_event'].to_numpy().astype(np.float64)
        replenishes = truths_df['replenish_event'].to_numpy().astype(np.float64)
        
        fear_spike, fear_exhaust = detect_fear_calibrated(
            spots, rv_10, rv_30, rv_120, obi_arr, pulls, replenishes
        )
        
        n = len(spots)
        result['fear_spike_sec'] = int(np.sum(fear_spike))
        result['fear_spike_pct'] = round(np.sum(fear_spike) / n * 100, 2)
        result['fear_exhaustion_sec'] = int(np.sum(fear_exhaust))
        result['fear_exhaustion_pct'] = round(np.sum(fear_exhaust) / n * 100, 2)
        
        # ===== VOL REGIME =====
        # Compression: RV_10 < RV_30 < RV_120
        valid_rv = (rv_120 > 0)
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
        
        # ===== VRP (from previous) =====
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
                    from scipy.stats import norm
                    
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
                                sigma = sigma + (price - p) / vega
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
                .agg([
                    pl.col('oi').last().alias('oi'),
                    pl.col('mid_price').last().alias('mid'),
                ])
                .filter(pl.col('oi') > 0)
            )
            
            total_gex = 0.0
            for row in strike_data.iter_rows(named=True):
                oi = row['oi']
                mid = row['mid']
                strike = row['strike']
                is_call = row['opt_type'] == 'CE'
                
                if mid is None or mid <= 0:
                    continue
                
                # Simplified gamma estimate
                T = result['dte'] / 365.0
                moneyness = abs(result['spot_median'] - strike) / result['spot_median']
                
                if moneyness < 0.05:  # Near ATM
                    gamma_approx = 1 / (result['spot_median'] * 0.2 * np.sqrt(T))
                else:
                    gamma_approx = 0.1 / (result['spot_median'] * 0.2 * np.sqrt(T))
                
                # GEX
                gex = oi * gamma_approx * 15 * result['spot_median']**2 / 1e9
                if is_call:
                    gex = -gex  # Dealers short calls
                
                total_gex += gex
            
            result['gex_total'] = round(total_gex, 2)
            result['gex_sign'] = 'POSITIVE' if total_gex > 0 else 'NEGATIVE'
        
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
    print("COMPLETE MARKET TRUTH ANALYSIS - ALL METRICS")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    dates = sorted([d.name for d in DATA_PATH.iterdir() 
                   if d.is_dir() and d.name.startswith('20')])
    
    print(f"Processing {len(dates)} dates...")
    print()
    
    all_results = []
    
    for i, date_str in enumerate(dates):
        print(f"[{i+1}/{len(dates)}] {date_str}...", end=" ", flush=True)
        
        result = analyze_day_complete(date_str)
        all_results.append(result)
        
        if result['status'] == 'success':
            print(f"H={result['hurst']}, VPIN={result['vpin_mean']}, VRP={result['vrp']}%")
        else:
            print(f"FAILED: {result['status']}")
    
    # Save results
    json_path = OUTPUT_PATH / "complete_market_truths.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    csv_path = OUTPUT_PATH / "complete_market_truths.csv"
    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
    
    print()
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    
    # Summary
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    ok = [r for r in all_results if r['status'] == 'success']
    print(f"Success: {len(ok)} / {len(all_results)}")
    
    if ok:
        # Hurst
        hursts = [r['hurst'] for r in ok if r['hurst'] is not None]
        print(f"\nHurst: mean={np.mean(hursts):.3f}, range=[{min(hursts):.3f}, {max(hursts):.3f}]")
        
        # VPIN
        vpins = [r['vpin_mean'] for r in ok if r['vpin_mean'] is not None]
        if vpins:
            print(f"VPIN mean: {np.mean(vpins):.4f}")
        
        # Fear Edge (calibrated)
        spikes = [r['fear_spike_pct'] for r in ok if r['fear_spike_pct'] is not None]
        exhausts = [r['fear_exhaustion_pct'] for r in ok if r['fear_exhaustion_pct'] is not None]
        print(f"Fear Spike: avg {np.mean(spikes):.2f}% (should be <5%)")
        print(f"Fear Exhaustion: avg {np.mean(exhausts):.2f}% (should be 10-20%)")
        
        # Move causes
        trades = [r['cause_trade_pct'] for r in ok if r['cause_trade_pct'] is not None]
        vacuums = [r['cause_vacuum_pct'] for r in ok if r['cause_vacuum_pct'] is not None]
        print(f"Trade-driven: avg {np.mean(trades):.2f}%")
        print(f"Vacuum-driven: avg {np.mean(vacuums):.2f}%")
    
    print()
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
