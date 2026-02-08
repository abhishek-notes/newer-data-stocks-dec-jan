#!/usr/bin/env python3
"""
Statistics Generator
====================

Generates truth tables and market statistics from processed data.
"""

from pathlib import Path
from datetime import datetime
import polars as pl
import numpy as np
import json
from collections import defaultdict
from dataclasses import dataclass, field
from numpy.lib.stride_tricks import sliding_window_view


def _parse_underlying_and_date(stem: str, prefix: str):
    """
    Parse filenames like:
      - f"{prefix}_{UNDERLYING}_{YYYY-MM-DD}.parquet"
      - legacy: f"{prefix}_{YYYY-MM-DD}.parquet"
    """
    parts = stem.split("_")
    if len(parts) >= 3:
        return parts[1], parts[2]
    if len(parts) == 2:
        return None, parts[1]
    return None, None


def _filter_bursts_by_dte_bucket(bursts_df: pl.DataFrame, bucket: int) -> pl.DataFrame:
    """
    Bucket mapping (consistent with the preprocessor's burst-param buckets):
      - 0: dte <= 0
      - 2: 1 <= dte <= 2
      - 4: 3 <= dte <= 4
      - 6: dte >= 5   (labeled "6+")
    """
    if bucket == 0:
        return bursts_df.filter(pl.col("dte_at_start") <= 0)
    if bucket == 2:
        return bursts_df.filter((pl.col("dte_at_start") >= 1) & (pl.col("dte_at_start") <= 2))
    if bucket == 4:
        return bursts_df.filter((pl.col("dte_at_start") >= 3) & (pl.col("dte_at_start") <= 4))
    if bucket == 6:
        return bursts_df.filter(pl.col("dte_at_start") >= 5)
    raise ValueError(f"Unsupported DTE bucket: {bucket}")


def _safe_float(x) -> float:
    try:
        if x is None:
            return 0.0
        if isinstance(x, float) and np.isnan(x):
            return 0.0
        return float(x)
    except Exception:
        return 0.0


def _quantile_or_default(series: pl.Series, q: float, default: float = 0.0) -> float:
    try:
        if series.len() == 0:
            return default
        v = series.quantile(q)
        return _safe_float(v)
    except Exception:
        return default


def _dte_bucket(dte_days: np.ndarray) -> np.ndarray:
    """
    Map raw dte_days into the framework's buckets: 0, 2, 4, 6 (meaning 6+).
    """
    out = np.full(len(dte_days), 6, dtype=np.int16)
    out[dte_days <= 0] = 0
    out[(dte_days >= 1) & (dte_days <= 2)] = 2
    out[(dte_days >= 3) & (dte_days <= 4)] = 4
    return out


def _time_of_day_code(timestamps: np.ndarray) -> np.ndarray:
    """
    0=morning (<11), 1=midday (<14), 2=afternoon (>=14).
    """
    hours = timestamps.astype("datetime64[h]").astype(np.int64) % 24
    out = np.full(len(hours), 2, dtype=np.int8)
    out[hours < 14] = 1
    out[hours < 11] = 0
    return out


@dataclass
class _Reservoir:
    """
    Bounded-size reservoir for approximate quantiles without unbounded memory growth.
    """

    max_size: int
    seed: int
    values: list[np.ndarray] = field(default_factory=list)
    n_seen: int = 0

    def add(self, arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        arr = np.asarray(arr, dtype=np.float32)
        self.n_seen += int(arr.size)
        self.values.append(arr)

        total = sum(int(v.size) for v in self.values)
        if total <= self.max_size:
            return

        rng = np.random.default_rng(self.seed)
        merged = np.concatenate(self.values) if len(self.values) > 1 else self.values[0]
        if merged.size > self.max_size:
            idx = rng.choice(merged.size, size=self.max_size, replace=False)
            merged = merged[idx]
        self.values = [merged]

    def as_array(self) -> np.ndarray:
        if not self.values:
            return np.array([], dtype=np.float32)
        return np.concatenate(self.values) if len(self.values) > 1 else self.values[0]


def _quantiles_np(arr: np.ndarray, qs: list[float]) -> dict[str, float]:
    if arr.size == 0:
        return {str(q): 0.0 for q in qs}
    out = {}
    for q in qs:
        out[str(q)] = _safe_float(float(np.quantile(arr.astype(np.float64), q)))
    return out


def _forward_window_range(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    """
    Forward (inclusive) range over the next `horizon_s` seconds.

    Returns length (n - horizon_s) array aligned to t=0..n-horizon_s-1.
    """
    window = int(horizon_s) + 1
    if window <= 1 or arr.size < window:
        return np.array([], dtype=np.float32)
    w = sliding_window_view(arr.astype(np.float64), window_shape=window)
    return (w.max(axis=1) - w.min(axis=1)).astype(np.float32)


def _forward_window_max_increase(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    """
    Forward max increase (adverse selection proxy for a seller):
      max(arr[t..t+h]) - arr[t]
    """
    window = int(horizon_s) + 1
    if window <= 1 or arr.size < window:
        return np.array([], dtype=np.float32)
    w = sliding_window_view(arr.astype(np.float64), window_shape=window)
    return (w.max(axis=1) - w[:, 0]).astype(np.float32)


def compute_forward_move_truths(
    features_dir: Path,
    *,
    horizons_s: list[int] | None = None,
    reservoir_size: int = 250_000,
) -> dict:
    """
    Compute “what happens next” distributions for spot and ATM straddle, with a focus on:
    - micro-range / volatility-compression contexts (used by the strategy thread)
    - adverse selection proxy for short premium (max straddle expansion post-entry)

    This is Phase-1 truth-finding: no strategy PnL, just conditional tape behavior.
    """
    horizons_s = horizons_s or [10, 30, 60, 120]
    qs = [0.5, 0.9, 0.95, 0.99]

    # We build accel thresholds (p30) per underlying first (cheap 1-pass scan).
    accel_vals: dict[str, _Reservoir] = {
        "BANKNIFTY": _Reservoir(max_size=reservoir_size, seed=101),
        "NIFTY": _Reservoir(max_size=reservoir_size, seed=102),
    }
    for f in sorted(features_dir.glob("features_*.parquet")):
        try:
            underlying, _day = _parse_underlying_and_date(f.stem, "features")
            if underlying not in accel_vals:
                continue
            cols = ["accel_10s"]
            df = pl.read_parquet(f, columns=[c for c in cols if c in pl.read_parquet_schema(f)])
            if "accel_10s" not in df.columns:
                continue
            accel_vals[underlying].add(df["accel_10s"].cast(pl.Float64).to_numpy())
        except Exception:
            continue

    accel_p30: dict[str, float] = {}
    for underlying, res in accel_vals.items():
        arr = res.as_array()
        accel_p30[underlying] = _safe_float(float(np.quantile(arr.astype(np.float64), 0.30))) if arr.size else 0.0

    # Now compute forward stats, conditioned on simple nested filter stacks.
    # Filter stacks:
    #   F0: all seconds (not in_burst, not fear)
    #   F1: compression (RV_10 < RV_30 < RV_120)
    #   F2: F1 + OBI balanced (max(|CE OBI|, |PE OBI|) <= 0.2)
    #   F3: F2 + accel low (<= p30 for underlying)
    filter_labels = ["F0_all", "F1_compression", "F2_compression_obi", "F3_compression_obi_low_accel"]

    store: dict = {}

    def ensure_slot(underlying: str, bucket: int, label: str, metric: str, horizon: int) -> _Reservoir:
        store.setdefault(underlying, {}).setdefault(str(bucket), {}).setdefault(label, {}).setdefault(metric, {})
        key = str(horizon)
        if key not in store[underlying][str(bucket)][label][metric]:
            seed = abs(hash((underlying, bucket, label, metric, horizon))) % (2**31 - 1)
            store[underlying][str(bucket)][label][metric][key] = _Reservoir(
                max_size=reservoir_size,
                seed=seed,
            )
        return store[underlying][str(bucket)][label][metric][key]

    for f in sorted(features_dir.glob("features_*.parquet")):
        try:
            underlying, _day = _parse_underlying_and_date(f.stem, "features")
            if underlying not in ("BANKNIFTY", "NIFTY"):
                continue
            schema = pl.read_parquet_schema(f)
            need = [
                "timestamp",
                "spot_price",
                "dte_days",
                "rv_10s",
                "rv_30s",
                "rv_120s",
                "accel_10s",
                "ce_obi_5",
                "pe_obi_5",
                "ce_spread",
                "pe_spread",
                "ce_mid",
                "pe_mid",
                "in_burst",
                "fear_active",
            ]
            cols = [c for c in need if c in schema]
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue

            # Required basics
            spot = df["spot_price"].cast(pl.Float64).to_numpy()
            dte = df["dte_days"].cast(pl.Int32).to_numpy()
            dte_b = _dte_bucket(dte)

            in_burst = df["in_burst"].cast(pl.Int8).to_numpy() if "in_burst" in df.columns else np.zeros(len(df), dtype=np.int8)
            fear_active = df["fear_active"].cast(pl.Int8).to_numpy() if "fear_active" in df.columns else np.zeros(len(df), dtype=np.int8)
            base_ok = (in_burst == 0) & (fear_active == 0)

            rv_10 = df["rv_10s"].cast(pl.Float64).to_numpy() if "rv_10s" in df.columns else np.zeros(len(df))
            rv_30 = df["rv_30s"].cast(pl.Float64).to_numpy() if "rv_30s" in df.columns else np.zeros(len(df))
            rv_120 = df["rv_120s"].cast(pl.Float64).to_numpy() if "rv_120s" in df.columns else np.zeros(len(df))
            compression = (rv_10 > 0) & (rv_30 > 0) & (rv_120 > 0) & (rv_10 < rv_30) & (rv_30 < rv_120)

            accel = df["accel_10s"].cast(pl.Float64).to_numpy() if "accel_10s" in df.columns else np.zeros(len(df))
            accel_low = accel <= float(accel_p30.get(underlying, 0.0))

            ce_obi = df["ce_obi_5"].cast(pl.Float64).to_numpy() if "ce_obi_5" in df.columns else np.zeros(len(df))
            pe_obi = df["pe_obi_5"].cast(pl.Float64).to_numpy() if "pe_obi_5" in df.columns else np.zeros(len(df))
            obi_bal = np.maximum(np.abs(ce_obi), np.abs(pe_obi)) <= 0.2

            ce_mid = df["ce_mid"].cast(pl.Float64).to_numpy() if "ce_mid" in df.columns else np.zeros(len(df))
            pe_mid = df["pe_mid"].cast(pl.Float64).to_numpy() if "pe_mid" in df.columns else np.zeros(len(df))
            straddle = ce_mid + pe_mid

            # Spread exists for optional debugging/conditioning later; not a hard filter here.
            _ = df["ce_spread"] if "ce_spread" in df.columns else None
            _ = df["pe_spread"] if "pe_spread" in df.columns else None

            masks = [
                base_ok,
                base_ok & compression,
                base_ok & compression & obi_bal,
                base_ok & compression & obi_bal & accel_low,
            ]

            for horizon in horizons_s:
                spot_rng = _forward_window_range(spot, horizon_s=horizon)
                straddle_adv = _forward_window_max_increase(straddle, horizon_s=horizon)
                if spot_rng.size == 0 or straddle_adv.size == 0:
                    continue

                # Align masks to the forward-window output length.
                mlen = spot_rng.size
                dte_b_cut = dte_b[:mlen]
                for label, m in zip(filter_labels, masks):
                    m_cut = m[:mlen]
                    if not np.any(m_cut):
                        continue
                    for bucket in (0, 2, 4, 6):
                        sel = m_cut & (dte_b_cut == bucket)
                        if not np.any(sel):
                            continue
                        ensure_slot(underlying, bucket, label, "spot_forward_range_points", horizon).add(spot_rng[sel])
                        ensure_slot(underlying, bucket, label, "straddle_forward_max_increase", horizon).add(straddle_adv[sel])
        except Exception:
            continue

    # Build output quantiles
    out = {
        "accel_thresholds": {"p30": accel_p30},
        "horizons_s": horizons_s,
        "filters": filter_labels,
        "by_underlying": {},
    }

    for underlying, by_bucket in store.items():
        out["by_underlying"][underlying] = {}
        for bucket, by_filter in by_bucket.items():
            out["by_underlying"][underlying][bucket] = {}
            for label, by_metric in by_filter.items():
                out["by_underlying"][underlying][bucket][label] = {}

                # Convenience: counts per horizon (based on spot_forward_range_points “seen_n”).
                counts_by_horizon: dict[str, int] = {}
                spot_metric = by_metric.get("spot_forward_range_points", {})
                for horizon, res in spot_metric.items():
                    counts_by_horizon[str(horizon)] = int(res.n_seen)
                out["by_underlying"][underlying][bucket][label]["count_seconds_by_horizon"] = counts_by_horizon

                for metric, by_horizon in by_metric.items():
                    out["by_underlying"][underlying][bucket][label][metric] = {}
                    for horizon, res in by_horizon.items():
                        arr = res.as_array()
                        out["by_underlying"][underlying][bucket][label][metric][horizon] = {
                            "sampled_n": int(arr.size),
                            "seen_n": int(res.n_seen),
                            "quantiles": _quantiles_np(arr, qs),
                            "mean": _safe_float(float(arr.mean())) if arr.size else 0.0,
                        }

    return out


def compute_burst_follow_through_statistics(
    bursts_dir: Path,
    features_dir: Path,
    *,
    post_windows_s: list[int] | None = None,
) -> dict:
    """
    For each burst, quantify continuation vs reversal risk after burst end.

    Useful for the “false expansion fade” idea: you want bursts that *don’t* continue.
    """
    post_windows_s = post_windows_s or [30, 60, 120]

    out: dict = {}

    for burst_file in sorted(bursts_dir.glob("bursts_*.parquet")):
        underlying, day = _parse_underlying_and_date(burst_file.stem, "bursts")
        if not underlying or not day:
            continue
        features_file = features_dir / f"features_{underlying}_{day}.parquet"
        if not features_file.exists():
            continue

        try:
            bursts = pl.read_parquet(burst_file)
        except Exception:
            continue
        if bursts.is_empty():
            continue

        try:
            feats = pl.read_parquet(features_file, columns=["timestamp", "spot_price"])
        except Exception:
            continue
        if feats.is_empty():
            continue

        spot = feats["spot_price"].cast(pl.Float64).to_numpy()
        # Use Python datetimes as keys because Polars iter_rows returns datetime.datetime,
        # while to_numpy yields numpy.datetime64 (which won't compare equal in dict lookups).
        ts_py = feats["timestamp"].to_list()
        ts_to_idx = {t: i for i, t in enumerate(ts_py)}

        for row in bursts.iter_rows(named=True):
            end_time = row.get("end_time")
            start_time = row.get("start_time")
            direction = int(row.get("direction", 0))
            dte = int(row.get("dte_at_start", 0))
            bucket = int(_dte_bucket(np.array([dte], dtype=np.int32))[0])
            if end_time not in ts_to_idx:
                continue

            end_idx = ts_to_idx[end_time]
            start_idx = ts_to_idx.get(start_time, end_idx)
            start_idx = min(start_idx, end_idx)

            end_price = float(spot[end_idx])
            size_points = float(row.get("size_points", 0.0))

            # Dynamic buffer: small fraction of burst size (min 2 pts, max 10 pts).
            buf = float(np.clip(0.20 * size_points, 2.0, 10.0))

            key_u = out.setdefault(underlying, {}).setdefault(str(bucket), {})
            key_u.setdefault("total_bursts", 0)
            key_u["total_bursts"] += 1

            for w in post_windows_s:
                post_end = min(end_idx + w, len(spot) - 1)
                if post_end <= end_idx:
                    continue
                window = spot[end_idx : post_end + 1]
                max_after = float(np.max(window))
                min_after = float(np.min(window))

                # Continuation: makes a new extreme beyond end_price in direction.
                if direction >= 0:
                    cont = 1 if max_after >= end_price + buf else 0
                    rev = 1 if min_after <= end_price - buf else 0
                else:
                    cont = 1 if min_after <= end_price - buf else 0
                    rev = 1 if max_after >= end_price + buf else 0

                slot = key_u.setdefault(str(w), {"continuation": 0, "reversal": 0, "both": 0})
                slot["continuation"] += cont
                slot["reversal"] += rev
                slot["both"] += 1 if (cont == 1 and rev == 1) else 0

        # end per-burst row loop

    # Normalize to fractions
    for underlying, by_bucket in out.items():
        for bucket, stats in by_bucket.items():
            total = int(stats.get("total_bursts", 0))
            if total <= 0:
                continue
            for w in post_windows_s:
                key = str(w)
                if key not in stats:
                    continue
                c = int(stats[key]["continuation"])
                r = int(stats[key]["reversal"])
                b = int(stats[key]["both"])
                stats[key]["continuation_frac"] = c / total
                stats[key]["reversal_frac"] = r / total
                stats[key]["both_frac"] = b / total

    return {"post_windows_s": post_windows_s, "by_underlying": out}


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """
    Rolling mean with a fixed window. Output is length n with NaN for the first window-1 entries.
    """
    if window <= 0:
        raise ValueError("window must be > 0")
    x = x.astype(np.float64, copy=False)
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    cs = np.cumsum(x)
    out[window - 1 :] = (cs[window - 1 :] - np.concatenate(([0.0], cs[: n - window]))) / window
    return out


def compute_obi_persistence_statistics(
    features_dir: Path,
    *,
    window_s: int = 30,
    reservoir_size: int = 250_000,
) -> dict:
    """
    Summarize OBI persistence (snapshot vs rolling) and sign-flip rates.

    This supports the thread's “OBI snapshot is not enough; persistence matters” point.
    """
    qs = [0.5, 0.9, 0.95, 0.99]
    out: dict = {"window_s": int(window_s), "by_underlying": {}}

    def add_quantiles(
        u: str,
        key: str,
        arr: np.ndarray,
        *,
        seed: int,
    ) -> None:
        slot = out["by_underlying"].setdefault(u, {}).setdefault(key, {})
        res = slot.get("_res")
        if res is None:
            res = _Reservoir(max_size=reservoir_size, seed=seed)
            slot["_res"] = res
        res.add(arr)

    for f in sorted(features_dir.glob("features_*.parquet")):
        underlying, _day = _parse_underlying_and_date(f.stem, "features")
        if underlying not in ("BANKNIFTY", "NIFTY"):
            continue
        try:
            schema = pl.read_parquet_schema(f)
            cols = [c for c in ["ce_obi_5", "pe_obi_5", "regime_code"] if c in schema]
            if "ce_obi_5" not in cols or "pe_obi_5" not in cols:
                continue
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue

            ce = df["ce_obi_5"].cast(pl.Float64).to_numpy()
            pe = df["pe_obi_5"].cast(pl.Float64).to_numpy()
            obi = 0.5 * (ce + pe)
            abs_obi = np.abs(obi)

            add_quantiles(underlying, "abs_obi", abs_obi, seed=201)

            abs_mean = _rolling_mean(abs_obi, window=window_s)
            add_quantiles(underlying, f"abs_obi_mean_{window_s}s", abs_mean[np.isfinite(abs_mean)], seed=202)

            # Sign flip rate over the window (treat zeros as “no info”).
            sign = np.sign(obi)
            flips = np.zeros_like(sign, dtype=np.int8)
            flips[1:] = ((sign[1:] * sign[:-1]) < 0).astype(np.int8)
            flip_rate = _rolling_mean(flips.astype(np.float64), window=window_s)
            add_quantiles(underlying, f"obi_sign_flip_rate_{window_s}s", flip_rate[np.isfinite(flip_rate)], seed=203)

            if "regime_code" in df.columns:
                reg = df["regime_code"].cast(pl.Int8).to_numpy()
                for code in [0, 1, 2, 3, 4]:
                    mask = reg == code
                    if not np.any(mask):
                        continue
                    add_quantiles(underlying, f"abs_obi_by_regime_{code}", abs_obi[mask], seed=210 + int(code))
        except Exception:
            continue

    # Finalize quantiles
    for underlying, stats in out["by_underlying"].items():
        for key, payload in list(stats.items()):
            res = payload.pop("_res", None)
            if res is None:
                continue
            arr = res.as_array()
            payload["sampled_n"] = int(arr.size)
            payload["seen_n"] = int(res.n_seen)
            payload["mean"] = _safe_float(float(arr.mean())) if arr.size else 0.0
            payload["quantiles"] = _quantiles_np(arr, qs)

    return out


def compute_vacuum_seconds_statistics(
    features_dir: Path,
    *,
    p_drop: float = 0.35,
    vol_small: int = 5,
) -> dict:
    """
    Identify “vacuum-like” seconds directly from the per-second features:
      - depth collapses sharply
      - spread widens
      - little/no volume delta (no trades consuming the book)

    This is not a perfect cancels-based vacuum detector, but it captures the
    key signature available in 1-second snapshots.
    """
    out: dict = {
        "params": {"p_drop": float(p_drop), "vol_small": int(vol_small)},
        "by_underlying": {},
    }

    def _update_frac(slot: dict, key: str, num: int, den: int) -> None:
        slot.setdefault(key, {"num": 0, "den": 0})
        slot[key]["num"] += int(num)
        slot[key]["den"] += int(den)

    for f in sorted(features_dir.glob("features_*.parquet")):
        underlying, _day = _parse_underlying_and_date(f.stem, "features")
        if underlying not in ("BANKNIFTY", "NIFTY"):
            continue
        try:
            schema = pl.read_parquet_schema(f)
            need = [
                "ce_bid_depth_5",
                "ce_ask_depth_5",
                "pe_bid_depth_5",
                "pe_ask_depth_5",
                "ce_spread",
                "pe_spread",
                "ce_vol_delta",
                "pe_vol_delta",
                "regime_code",
                "dte_days",
            ]
            cols = [c for c in need if c in schema]
            if not {"ce_bid_depth_5", "ce_ask_depth_5", "pe_bid_depth_5", "pe_ask_depth_5", "ce_spread", "pe_spread"}.issubset(
                set(cols)
            ):
                continue
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue

            ce_bd = df["ce_bid_depth_5"].cast(pl.Float64).to_numpy()
            ce_ad = df["ce_ask_depth_5"].cast(pl.Float64).to_numpy()
            pe_bd = df["pe_bid_depth_5"].cast(pl.Float64).to_numpy()
            pe_ad = df["pe_ask_depth_5"].cast(pl.Float64).to_numpy()
            depth = ce_bd + ce_ad + pe_bd + pe_ad

            ce_sp = df["ce_spread"].cast(pl.Float64).to_numpy()
            pe_sp = df["pe_spread"].cast(pl.Float64).to_numpy()
            spread = ce_sp + pe_sp

            # Volume delta proxy (options)
            if "ce_vol_delta" in df.columns and "pe_vol_delta" in df.columns:
                vol = df["ce_vol_delta"].cast(pl.Int64).to_numpy() + df["pe_vol_delta"].cast(pl.Int64).to_numpy()
            else:
                vol = np.zeros(len(df), dtype=np.int64)

            # Vacuum-like second: depth drops fast, spread widens, and low volume delta.
            depth_prev = np.roll(depth, 1)
            spread_prev = np.roll(spread, 1)
            depth_prev[0] = depth[0]
            spread_prev[0] = spread[0]
            depth_chg = (depth - depth_prev) / (depth_prev + 1e-10)
            spread_widen = spread > spread_prev
            low_vol = vol <= int(vol_small)
            vacuum = (depth_chg <= -float(p_drop)) & spread_widen & low_vol

            slot = out["by_underlying"].setdefault(underlying, {})

            den = int(len(vacuum))
            num = int(np.sum(vacuum))
            _update_frac(slot, "vacuum_seconds", num=num, den=den)

            if "regime_code" in df.columns:
                reg = df["regime_code"].cast(pl.Int8).to_numpy()
                for code in [0, 1, 2, 3, 4]:
                    mask = reg == code
                    if not np.any(mask):
                        continue
                    _update_frac(
                        slot,
                        f"vacuum_seconds_by_regime_{code}",
                        num=int(np.sum(vacuum[mask])),
                        den=int(np.sum(mask)),
                    )

            if "dte_days" in df.columns:
                dte = df["dte_days"].cast(pl.Int32).to_numpy()
                b = _dte_bucket(dte)
                for bucket in [0, 2, 4, 6]:
                    mask = b == bucket
                    if not np.any(mask):
                        continue
                    _update_frac(
                        slot,
                        f"vacuum_seconds_by_dte_{bucket}",
                        num=int(np.sum(vacuum[mask])),
                        den=int(np.sum(mask)),
                    )
        except Exception:
            continue

    # Convert to fractions
    for underlying, slot in out["by_underlying"].items():
        for k, v in slot.items():
            den = int(v.get("den", 0))
            num = int(v.get("num", 0))
            v["frac"] = (num / den) if den else 0.0

    return out


def compute_straddle_richness_statistics(
    features_dir: Path,
    *,
    expiry_close_hhmm: tuple[int, int] = (15, 30),
    reservoir_size: int = 250_000,
) -> dict:
    """
    Approximate “IV richness” style truths from available data (no BS inversion):

    - `atm_iv_proxy`: derived from ATM straddle and time-to-expiry using an ATM approximation
    - `straddle_vs_rv120_ratio`: straddle / (spot * rv_120 * sqrt(time_to_expiry_seconds))

    These help answer: when is premium “rich” vs near-future realized volatility?
    """
    qs = [0.5, 0.9, 0.95, 0.99]
    out: dict = {
        "expiry_close_hhmm": {"hour": expiry_close_hhmm[0], "minute": expiry_close_hhmm[1]},
        "by_underlying": {},
    }

    def add_res(u: str, bucket: int, key: str, arr: np.ndarray, seed: int) -> None:
        slot = out["by_underlying"].setdefault(u, {}).setdefault(str(bucket), {}).setdefault(key, {})
        res = slot.get("_res")
        if res is None:
            res = _Reservoir(max_size=reservoir_size, seed=seed)
            slot["_res"] = res
        res.add(arr)

    close_offset_s = int(expiry_close_hhmm[0] * 3600 + expiry_close_hhmm[1] * 60)
    sec_per_year = 365.0 * 24.0 * 3600.0

    for f in sorted(features_dir.glob("features_*.parquet")):
        underlying, _day = _parse_underlying_and_date(f.stem, "features")
        if underlying not in ("BANKNIFTY", "NIFTY"):
            continue
        try:
            schema = pl.read_parquet_schema(f)
            need = ["timestamp", "spot_price", "dte_days", "ce_mid", "pe_mid", "rv_120s"]
            cols = [c for c in need if c in schema]
            if not set(need).issubset(set(cols)):
                continue
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue

            ts = df["timestamp"].to_numpy().astype("datetime64[s]")
            spot = df["spot_price"].cast(pl.Float64).to_numpy()
            dte = df["dte_days"].cast(pl.Int32).to_numpy()
            rv_120 = df["rv_120s"].cast(pl.Float64).to_numpy()
            straddle = df["ce_mid"].cast(pl.Float64).to_numpy() + df["pe_mid"].cast(pl.Float64).to_numpy()

            dte_b = _dte_bucket(dte)

            # Compute time to expiry (seconds) from timestamp and dte_days.
            day = ts.astype("datetime64[D]")
            expiry_day = day + dte.astype("timedelta64[D]")
            expiry_dt = expiry_day.astype("datetime64[s]") + np.timedelta64(close_offset_s, "s")
            tte_s = (expiry_dt - ts).astype("timedelta64[s]").astype(np.int64)
            tte_s = np.maximum(tte_s, 60)  # floor at 60s to avoid blow-ups

            T = tte_s.astype(np.float64) / sec_per_year

            # ATM straddle approximation: straddle ≈ S * σ * sqrt(2T/pi)  ->  σ ≈ (straddle/S) * sqrt(pi/(2T))
            eps = 1e-12
            atm_iv_proxy = (straddle / (spot + eps)) * np.sqrt(np.pi / (2.0 * T))

            # Ratio vs RV_120 extrapolated to expiry horizon (points)
            rv_points_per_s = spot * rv_120
            rv_to_expiry = rv_points_per_s * np.sqrt(tte_s.astype(np.float64))
            ratio = straddle / (rv_to_expiry + eps)

            for bucket in [0, 2, 4, 6]:
                mask = dte_b == bucket
                if not np.any(mask):
                    continue
                add_res(underlying, bucket, "atm_iv_proxy", atm_iv_proxy[mask], seed=301 + bucket)
                add_res(underlying, bucket, "straddle_vs_rv120_ratio", ratio[mask], seed=401 + bucket)
        except Exception:
            continue

    for underlying, by_bucket in out["by_underlying"].items():
        for bucket, stats in by_bucket.items():
            for key, payload in list(stats.items()):
                res = payload.pop("_res", None)
                if res is None:
                    continue
                arr = res.as_array()
                payload["sampled_n"] = int(arr.size)
                payload["seen_n"] = int(res.n_seen)
                payload["mean"] = _safe_float(float(arr.mean())) if arr.size else 0.0
                payload["quantiles"] = _quantiles_np(arr, qs)

    return out


def compute_regime_duration_statistics(
    regimes_dir: Path,
    *,
    reservoir_size: int = 250_000,
) -> dict:
    """
    Segment-duration statistics for regimes (how long chop/flicker/burst/fear episodes last).
    """
    qs = [0.5, 0.9, 0.95, 0.99]
    out: dict = {"by_underlying": {}}

    def add(u: str, code: int, durations_s: np.ndarray, seed: int) -> None:
        slot = out["by_underlying"].setdefault(u, {}).setdefault(str(code), {})
        res = slot.get("_res")
        if res is None:
            res = _Reservoir(max_size=reservoir_size, seed=seed)
            slot["_res"] = res
        res.add(durations_s)

    for f in sorted(regimes_dir.glob("regimes_*.parquet")):
        underlying, _day = _parse_underlying_and_date(f.stem, "regimes")
        if underlying not in ("BANKNIFTY", "NIFTY"):
            continue
        try:
            df = pl.read_parquet(f, columns=["regime_code"])
            if df.is_empty():
                continue
            rc = df["regime_code"].cast(pl.Int8).to_numpy()
            if rc.size == 0:
                continue

            # Run-length encoding
            start = 0
            cur = int(rc[0])
            for i in range(1, rc.size + 1):
                if i == rc.size or int(rc[i]) != cur:
                    dur = i - start
                    add(underlying, cur, np.array([dur], dtype=np.float32), seed=500 + cur)
                    if i < rc.size:
                        start = i
                        cur = int(rc[i])
        except Exception:
            continue

    for underlying, by_code in out["by_underlying"].items():
        for code, payload in by_code.items():
            res = payload.pop("_res", None)
            if res is None:
                continue
            arr = res.as_array()
            payload["sampled_n"] = int(arr.size)
            payload["seen_n"] = int(res.n_seen)
            payload["mean_s"] = _safe_float(float(arr.mean())) if arr.size else 0.0
            payload["quantiles_s"] = _quantiles_np(arr, qs)

    return out


def compute_liquidity_conditioned_statistics(
    features_dir: Path,
    *,
    reservoir_size: int = 250_000,
) -> dict:
    """
    Liquidity stats conditioned on regime (pull/replenish rates + spread totals).
    """
    qs = [0.5, 0.9, 0.95, 0.99]
    out: dict = {"by_underlying": {}}

    def add(u: str, key: str, arr: np.ndarray, seed: int) -> None:
        slot = out["by_underlying"].setdefault(u, {}).setdefault(key, {})
        res = slot.get("_res")
        if res is None:
            res = _Reservoir(max_size=reservoir_size, seed=seed)
            slot["_res"] = res
        res.add(arr)

    for f in sorted(features_dir.glob("features_*.parquet")):
        underlying, _day = _parse_underlying_and_date(f.stem, "features")
        if underlying not in ("BANKNIFTY", "NIFTY"):
            continue
        try:
            schema = pl.read_parquet_schema(f)
            need = [
                "regime_code",
                "ce_pull_rate_30s",
                "ce_replenish_rate_30s",
                "pe_pull_rate_30s",
                "pe_replenish_rate_30s",
                "ce_spread",
                "pe_spread",
            ]
            cols = [c for c in need if c in schema]
            if "regime_code" not in cols:
                continue
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue

            reg = df["regime_code"].cast(pl.Int8).to_numpy()
            ce_pull = df["ce_pull_rate_30s"].cast(pl.Float64).to_numpy() if "ce_pull_rate_30s" in df.columns else None
            ce_repl = df["ce_replenish_rate_30s"].cast(pl.Float64).to_numpy() if "ce_replenish_rate_30s" in df.columns else None
            pe_pull = df["pe_pull_rate_30s"].cast(pl.Float64).to_numpy() if "pe_pull_rate_30s" in df.columns else None
            pe_repl = df["pe_replenish_rate_30s"].cast(pl.Float64).to_numpy() if "pe_replenish_rate_30s" in df.columns else None
            spread = (
                (df["ce_spread"].cast(pl.Float64) + df["pe_spread"].cast(pl.Float64)).to_numpy()
                if ("ce_spread" in df.columns and "pe_spread" in df.columns)
                else None
            )

            for code in [0, 1, 2, 3, 4]:
                mask = reg == code
                if not np.any(mask):
                    continue
                if ce_pull is not None:
                    add(underlying, f"ce_pull_rate_by_regime_{code}", ce_pull[mask], seed=600 + code)
                if ce_repl is not None:
                    add(underlying, f"ce_replenish_rate_by_regime_{code}", ce_repl[mask], seed=610 + code)
                if pe_pull is not None:
                    add(underlying, f"pe_pull_rate_by_regime_{code}", pe_pull[mask], seed=620 + code)
                if pe_repl is not None:
                    add(underlying, f"pe_replenish_rate_by_regime_{code}", pe_repl[mask], seed=630 + code)
                if spread is not None:
                    add(underlying, f"spread_total_by_regime_{code}", spread[mask], seed=640 + code)
        except Exception:
            continue

    for underlying, stats in out["by_underlying"].items():
        for key, payload in list(stats.items()):
            res = payload.pop("_res", None)
            if res is None:
                continue
            arr = res.as_array()
            payload["sampled_n"] = int(arr.size)
            payload["seen_n"] = int(res.n_seen)
            payload["mean"] = _safe_float(float(arr.mean())) if arr.size else 0.0
            payload["quantiles"] = _quantiles_np(arr, qs)

    return out


def compute_fear_edge_statistics(
    bursts_dir: Path,
    features_dir: Path,
    *,
    horizons_s: list[int] | None = None,
    reservoir_size: int = 250_000,
) -> dict:
    """
    Event-conditioned truths for the “fear edge” idea:
    after a fear-tagged burst ends, how does the ATM straddle behave?
    """
    horizons_s = horizons_s or [30, 60, 120]
    qs = [0.5, 0.9, 0.95, 0.99]

    # Build simple per-underlying thresholds from the full burst sample so the fear filter
    # adapts to the market and doesn't require hard-coded constants.
    thresholds: dict[str, dict[str, float]] = {}
    try:
        all_bursts: list[pl.DataFrame] = []
        for f in sorted(bursts_dir.glob("bursts_*.parquet")):
            underlying, _day = _parse_underlying_and_date(f.stem, "bursts")
            if underlying not in ("BANKNIFTY", "NIFTY"):
                continue
            schema = pl.read_parquet_schema(f)
            cols = [c for c in ["underlying", "direction", "pe_rel_delta", "vacuum_score", "spread_increase_pct", "depth_drop_pct"] if c in schema]
            if not cols:
                continue
            df = pl.read_parquet(f, columns=cols)
            if df.is_empty():
                continue
            if "underlying" not in df.columns and underlying:
                df = df.with_columns(pl.lit(underlying).alias("underlying"))
            all_bursts.append(df)
        if all_bursts:
            b = pl.concat(all_bursts)
            for u in b["underlying"].unique().to_list() if "underlying" in b.columns else []:
                udf = b.filter(pl.col("underlying") == u)
                if udf.is_empty():
                    continue
                pe_rel = udf["pe_rel_delta"].abs().cast(pl.Float64) if "pe_rel_delta" in udf.columns else pl.Series([], dtype=pl.Float64)
                vs = udf["vacuum_score"].cast(pl.Float64) if "vacuum_score" in udf.columns else pl.Series([], dtype=pl.Float64)
                sp = udf["spread_increase_pct"].cast(pl.Float64) if "spread_increase_pct" in udf.columns else pl.Series([], dtype=pl.Float64)
                dd = udf["depth_drop_pct"].cast(pl.Float64) if "depth_drop_pct" in udf.columns else pl.Series([], dtype=pl.Float64)
                thresholds[u] = {
                    "pe_rel_p70": _quantile_or_default(pe_rel, 0.70),
                    "vacuum_p70": _quantile_or_default(vs, 0.70),
                    "spread_inc_p70": _quantile_or_default(sp, 0.70),
                    "depth_drop_p70": _quantile_or_default(dd, 0.70),
                }
    except Exception:
        thresholds = {}

    out: dict = {"horizons_s": horizons_s, "thresholds": thresholds, "by_underlying": {}}

    def add(u: str, bucket: int, key: str, arr: np.ndarray, seed: int) -> None:
        slot = out["by_underlying"].setdefault(u, {}).setdefault(str(bucket), {}).setdefault(key, {})
        res = slot.get("_res")
        if res is None:
            res = _Reservoir(max_size=reservoir_size, seed=seed)
            slot["_res"] = res
        res.add(arr)

    for burst_file in sorted(bursts_dir.glob("bursts_*.parquet")):
        underlying, day = _parse_underlying_and_date(burst_file.stem, "bursts")
        if underlying not in ("BANKNIFTY", "NIFTY") or not day:
            continue
        features_file = features_dir / f"features_{underlying}_{day}.parquet"
        if not features_file.exists():
            continue

        try:
            bursts = pl.read_parquet(burst_file)
        except Exception:
            continue
        if bursts.is_empty():
            continue

        # Prefer explicit fear_event if present and non-zero; otherwise fall back to adaptive heuristics.
        if "fear_event" in bursts.columns and int(bursts["fear_event"].sum()) > 0:
            bursts = bursts.filter(pl.col("fear_event") == 1)
        else:
            th = thresholds.get(underlying, {})
            pe_rel_hi = float(th.get("pe_rel_p70", 1.0))
            vac_hi = float(th.get("vacuum_p70", 0.0))
            sp_hi = float(th.get("spread_inc_p70", 0.0))
            dd_hi = float(th.get("depth_drop_p70", 0.0))

            needed = {"direction", "pe_rel_delta", "vacuum_score", "spread_increase_pct", "depth_drop_pct"}
            if needed.issubset(set(bursts.columns)):
                bursts = bursts.filter(
                    (pl.col("direction") == -1)
                    & (pl.col("pe_rel_delta").abs() >= pe_rel_hi)
                    & (pl.col("vacuum_score") >= vac_hi)
                    & ((pl.col("spread_increase_pct") >= sp_hi) | (pl.col("depth_drop_pct") >= dd_hi))
                )

        if bursts.is_empty():
            continue

        try:
            feats = pl.read_parquet(features_file, columns=["timestamp", "ce_mid", "pe_mid", "dte_days"])
        except Exception:
            continue
        if feats.is_empty():
            continue

        ts_py = feats["timestamp"].to_list()
        ts_to_idx = {t: i for i, t in enumerate(ts_py)}
        straddle = feats["ce_mid"].cast(pl.Float64).to_numpy() + feats["pe_mid"].cast(pl.Float64).to_numpy()
        dte = feats["dte_days"].cast(pl.Int32).to_numpy()

        for row in bursts.iter_rows(named=True):
            end_time = row.get("end_time")
            end_idx = ts_to_idx.get(end_time)
            if end_idx is None:
                continue
            bucket = int(_dte_bucket(np.array([int(row.get("dte_at_start", 0))], dtype=np.int32))[0])
            base = float(straddle[end_idx])
            for h in horizons_s:
                post_end = min(end_idx + int(h), straddle.size - 1)
                if post_end <= end_idx:
                    continue
                window = straddle[end_idx : post_end + 1]
                # For a seller: “decay” is negative change; store change and max adverse expansion.
                change = float(straddle[post_end] - base)
                max_adv = float(np.max(window) - base)
                add(underlying, bucket, f"straddle_change_{h}s", np.array([change], dtype=np.float32), seed=700 + h + bucket)
                add(underlying, bucket, f"straddle_max_adverse_{h}s", np.array([max_adv], dtype=np.float32), seed=800 + h + bucket)

    # Finalize
    for underlying, by_bucket in out["by_underlying"].items():
        for bucket, stats in by_bucket.items():
            for key, payload in list(stats.items()):
                res = payload.pop("_res", None)
                if res is None:
                    continue
                arr = res.as_array()
                payload["sampled_n"] = int(arr.size)
                payload["seen_n"] = int(res.n_seen)
                payload["mean"] = _safe_float(float(arr.mean())) if arr.size else 0.0
                payload["quantiles"] = _quantiles_np(arr, qs)

    return out


def compute_burst_response_by_size(
    bursts_df: pl.DataFrame,
) -> dict:
    """
    Convexity proxy: how option relDelta behaves for small vs large bursts.

    We split bursts into size buckets using per-underlying size percentiles.
    """
    if bursts_df is None or bursts_df.is_empty():
        return {}
    if "underlying" not in bursts_df.columns or "size_points" not in bursts_df.columns:
        return {}
    out: dict = {}

    for underlying in bursts_df["underlying"].unique().to_list():
        udf = bursts_df.filter(pl.col("underlying") == underlying)
        if udf.is_empty():
            continue
        sizes = udf["size_points"].cast(pl.Float64)
        p50 = _quantile_or_default(sizes, 0.50)
        p90 = _quantile_or_default(sizes, 0.90)

        def summarize(df: pl.DataFrame) -> dict:
            if df.is_empty():
                return {}
            return {
                "n": int(df.height),
                "avg_size": _safe_float(df["size_points"].mean()),
                "avg_ce_rel_delta": _safe_float(df["ce_rel_delta"].mean()) if "ce_rel_delta" in df.columns else 0.0,
                "avg_pe_rel_delta": _safe_float(df["pe_rel_delta"].mean()) if "pe_rel_delta" in df.columns else 0.0,
            }

        small = udf.filter(pl.col("size_points") <= p50)
        medium = udf.filter((pl.col("size_points") > p50) & (pl.col("size_points") <= p90))
        large = udf.filter(pl.col("size_points") > p90)

        out[underlying] = {
            "size_percentiles": {"p50": p50, "p90": p90},
            "small": summarize(small),
            "medium": summarize(medium),
            "large": summarize(large),
        }

    return out


def render_truth_report(truth_tables: dict, out_path: Path) -> None:
    """
    Produce a human-readable markdown summary next to truth_tables.json.
    """
    lines: list[str] = []
    meta = truth_tables.get("metadata", {})
    lines.append("# Market Truth Report\n")
    lines.append(f"Generated at: `{meta.get('generated_at', '')}`\n")

    lines.append("## Coverage\n")
    lines.append(f"- Feature files: `{meta.get('feature_files', 0)}`")
    lines.append(f"- Burst files: `{meta.get('burst_files', 0)}`")
    lines.append(f"- Regime files: `{meta.get('regime_files', 0)}`")
    lines.append(f"- Days by underlying: `{meta.get('days_by_underlying', {})}`")
    lines.append(f"- Total burst events: `{meta.get('total_burst_events', 0)}`\n")

    # Burst stats
    lines.append("## Burst Tails (by DTE bucket)\n")
    burst_stats = truth_tables.get("burst_statistics", {})
    for underlying, stats_by_bucket in burst_stats.items() if isinstance(burst_stats, dict) else []:
        lines.append(f"### {underlying}\n")
        for bucket in [0, 2, 4, 6]:
            s = stats_by_bucket.get(bucket) or stats_by_bucket.get(str(bucket))
            if not s:
                continue
            lines.append(
                f"- DTE {bucket}: bursts={s.get('total_bursts')}, avg_size={float(s.get('avg_burst_size', 0.0)):.2f}, "
                f"p90={float(s.get('p90_burst_size', 0.0)):.2f}, p95={float(s.get('p95_burst_size', 0.0)):.2f}, "
                f"avg_dur={float(s.get('avg_duration', 0.0)):.2f}s"
            )
        lines.append("")

    # Vacuum vs trade summary
    lines.append("## Trade vs Vacuum (burst-level)\n")
    vvt = truth_tables.get("vacuum_vs_trade", {})
    for underlying, payload in vvt.items() if isinstance(vvt, dict) else []:
        overall = payload.get("overall", {})
        lines.append(
            f"- {underlying}: trade={overall.get('trade_driven', 0)}, vacuum={overall.get('vacuum_driven', 0)}, "
            f"mixed={overall.get('mixed', 0)}, total={overall.get('total', 0)}"
        )
    lines.append("")

    # Forward move truths (strategy filter diagnostics)
    fm = truth_tables.get("forward_moves", {})
    lines.append("## Forward Move Truths (spot range + straddle adverse move)\n")
    lines.append("Filters: `F0_all`, `F1_compression`, `F2_compression_obi`, `F3_compression_obi_low_accel`.\n")
    horizons = [str(h) for h in fm.get("horizons_s", [])]
    by_u = fm.get("by_underlying", {})
    for underlying, by_bucket in by_u.items() if isinstance(by_u, dict) else []:
        lines.append(f"### {underlying}\n")
        for bucket in ["0", "2", "4", "6"]:
            b = by_bucket.get(bucket, {})
            if not b:
                continue
            lines.append(f"#### DTE {bucket}\n")
            for filt in ["F0_all", "F1_compression", "F2_compression_obi", "F3_compression_obi_low_accel"]:
                row = b.get(filt)
                if not row:
                    continue
                nsec = (
                    row.get("count_seconds_by_horizon", {})
                    .get("60", 0)
                )
                spot_p95_60 = (
                    row.get("spot_forward_range_points", {})
                    .get("60", {})
                    .get("quantiles", {})
                    .get("0.95", 0.0)
                )
                str_p95_60 = (
                    row.get("straddle_forward_max_increase", {})
                    .get("60", {})
                    .get("quantiles", {})
                    .get("0.95", 0.0)
                )
                lines.append(f"- {filt}: seconds={nsec}, p95_spot_range_60s={spot_p95_60:.2f}, p95_straddle_adverse_60s={str_p95_60:.2f}")
            lines.append("")

    # Burst follow-through
    bft = truth_tables.get("burst_follow_through", {})
    lines.append("## Post-burst Continuation vs Reversal\n")
    lines.append("Continuation/reversal uses a dynamic buffer ~20% of burst size (clipped to 2..10 pts).\n")
    bft_u = bft.get("by_underlying", {})
    for underlying, by_bucket in bft_u.items() if isinstance(bft_u, dict) else []:
        lines.append(f"### {underlying}\n")
        for bucket in ["0", "2", "4", "6"]:
            s = by_bucket.get(bucket)
            if not s:
                continue
            total = s.get("total_bursts", 0)
            w60 = s.get("60", {})
            lines.append(
                f"- DTE {bucket}: bursts={total}, cont_60s={w60.get('continuation_frac', 0.0):.3f}, "
                f"rev_60s={w60.get('reversal_frac', 0.0):.3f}"
            )
        lines.append("")

    # Vacuum seconds
    vac = truth_tables.get("vacuum_seconds", {})
    lines.append("## Vacuum Seconds (book-collapse signature)\n")
    vac_u = vac.get("by_underlying", {})
    for underlying, stats in vac_u.items() if isinstance(vac_u, dict) else []:
        overall = stats.get("vacuum_seconds", {})
        lines.append(
            f"- {underlying}: frac={float(overall.get('frac', 0.0)):.6f} (num={overall.get('num', 0)}, den={overall.get('den', 0)})"
        )
    lines.append("")

    # OBI persistence
    obi = truth_tables.get("obi_persistence", {})
    window_s = int(obi.get("window_s", 30))
    mean_key = f"abs_obi_mean_{window_s}s"
    flip_key = f"obi_sign_flip_rate_{window_s}s"
    lines.append(f"## OBI Persistence (window={window_s}s)\n")
    obi_u = obi.get("by_underlying", {})
    for underlying, stats in obi_u.items() if isinstance(obi_u, dict) else []:
        mean_q = stats.get(mean_key, {}).get("quantiles", {})
        flip_q = stats.get(flip_key, {}).get("quantiles", {})
        lines.append(
            f"- {underlying}: abs_obi_mean_p90={float(mean_q.get('0.9', 0.0)):.3f}, "
            f"flip_rate_p90={float(flip_q.get('0.9', 0.0)):.3f}"
        )
    lines.append("")

    # Regime durations
    rd = truth_tables.get("regime_durations", {})
    lines.append("## Regime Durations (segment lengths)\n")
    rd_u = rd.get("by_underlying", {})
    for underlying, by_code in rd_u.items() if isinstance(rd_u, dict) else []:
        # 0=normal,1=chop,2=flicker,3=burst,4=fear
        chop = by_code.get("1", {}).get("quantiles_s", {}).get("0.95", 0.0)
        flicker = by_code.get("2", {}).get("quantiles_s", {}).get("0.95", 0.0)
        fear = by_code.get("4", {}).get("quantiles_s", {}).get("0.95", 0.0)
        lines.append(
            f"- {underlying}: p95_chop={float(chop):.0f}s, p95_flicker={float(flicker):.0f}s, p95_fear={float(fear):.0f}s"
        )
    lines.append("")

    # Fear edge: post-burst straddle change
    fe = truth_tables.get("fear_edge", {})
    lines.append("## Fear Edge (post fear-event burst)\n")
    fe_u = fe.get("by_underlying", {})
    for underlying, by_bucket in fe_u.items() if isinstance(fe_u, dict) else []:
        lines.append(f"### {underlying}\n")
        for bucket in ["0", "2", "4", "6"]:
            s = by_bucket.get(bucket, {})
            c60 = s.get("straddle_change_60s", {})
            mean = float(c60.get("mean", 0.0))
            n = int(c60.get("seen_n", 0))
            lines.append(f"- DTE {bucket}: n={n}, mean_straddle_change_60s={mean:.3f} (negative=decay)")
        lines.append("")

    # Burst response convexity proxy
    br = truth_tables.get("burst_response_by_size", {})
    if isinstance(br, dict) and br:
        lines.append("## Burst Response vs Size (convexity proxy)\n")
        for underlying, s in br.items():
            small = s.get("small", {})
            large = s.get("large", {})
            lines.append(
                f"- {underlying}: ce_rel_delta small={float(small.get('avg_ce_rel_delta', 0.0)):.3f} "
                f"large={float(large.get('avg_ce_rel_delta', 0.0)):.3f} | "
                f"pe_rel_delta small={float(small.get('avg_pe_rel_delta', 0.0)):.3f} "
                f"large={float(large.get('avg_pe_rel_delta', 0.0)):.3f}"
            )
        lines.append("")

    # Straddle richness proxy
    sr = truth_tables.get("straddle_richness", {})
    lines.append("## Straddle Richness (proxy)\n")
    sr_u = sr.get("by_underlying", {})
    for underlying, by_bucket in sr_u.items() if isinstance(sr_u, dict) else []:
        lines.append(f"### {underlying}\n")
        for bucket in ["0", "2", "4", "6"]:
            s = by_bucket.get(bucket, {})
            ratio_q = s.get("straddle_vs_rv120_ratio", {}).get("quantiles", {})
            lines.append(f"- DTE {bucket}: ratio_p50={float(ratio_q.get('0.5', 0.0)):.3f}, ratio_p90={float(ratio_q.get('0.9', 0.0)):.3f}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def load_all_bursts(bursts_dir: Path):
    """Load all burst events from all days"""
    all_bursts = []
    
    for burst_file in sorted(bursts_dir.glob("bursts_*.parquet")):
        try:
            underlying, day = _parse_underlying_and_date(burst_file.stem, "bursts")
            df = pl.read_parquet(burst_file)
            if underlying and "underlying" not in df.columns:
                df = df.with_columns(pl.lit(underlying).alias("underlying"))
            if day and "date" not in df.columns:
                df = df.with_columns(pl.lit(day).alias("date"))
            all_bursts.append(df)
        except:
            continue
    
    if all_bursts:
        return pl.concat(all_bursts)
    return None


def compute_burst_statistics(bursts_df: pl.DataFrame, dte_buckets=[0, 2, 4, 6]):
    """
    Compute comprehensive burst statistics by DTE
    
    Returns dict with statistics for each DTE bucket
    """
    stats = {}
    
    for dte in dte_buckets:
        dte_bursts = _filter_bursts_by_dte_bucket(bursts_df, dte)
        
        if len(dte_bursts) == 0:
            continue
        
        total = len(dte_bursts)

        ce_std = dte_bursts["ce_rel_delta"].std()
        pe_std = dte_bursts["pe_rel_delta"].std()
        if ce_std is None or np.isnan(ce_std):
            ce_std = 0.0
        if pe_std is None or np.isnan(pe_std):
            pe_std = 0.0
        
        stats[dte] = {
            'total_bursts': total,
            
            # Size statistics
            'avg_burst_size': float(dte_bursts['size_points'].mean()),
            'median_burst_size': float(dte_bursts['size_points'].median()),
            'p90_burst_size': float(dte_bursts['size_points'].quantile(0.9)),
            'p95_burst_size': float(dte_bursts['size_points'].quantile(0.95)),
            'max_burst_size': float(dte_bursts['size_points'].max()),
            
            # Duration statistics
            'avg_duration': float(dte_bursts['duration_seconds'].mean()),
            'median_duration': float(dte_bursts['duration_seconds'].median()),
            'p90_duration': float(dte_bursts['duration_seconds'].quantile(0.9)),
            
            # Option response (CE)
            'avg_ce_rel_delta': float(dte_bursts['ce_rel_delta'].mean()),
            'median_ce_rel_delta': float(dte_bursts['ce_rel_delta'].median()),
            'ce_rel_delta_std': float(ce_std),
            
            # Option response (PE)
            'avg_pe_rel_delta': float(dte_bursts['pe_rel_delta'].mean()),
            'median_pe_rel_delta': float(dte_bursts['pe_rel_delta'].median()),
            'pe_rel_delta_std': float(pe_std),
            
            # Direction breakdown
            'up_bursts': int((dte_bursts['direction'] == 1).sum()),
            'down_bursts': int((dte_bursts['direction'] == -1).sum()),
            
            # Time of day breakdown
            'morning_bursts': int((dte_bursts['time_of_day'] == 'morning').sum()),
            'midday_bursts': int((dte_bursts['time_of_day'] == 'midday').sum()),
            'afternoon_bursts': int((dte_bursts['time_of_day'] == 'afternoon').sum()),
        }
    
    return stats


def compute_microstructure_statistics(features_dir: Path):
    """
    Compute average microstructure metrics across all days (grouped by underlying when possible).
    """
    per_underlying = defaultdict(list)
    
    for features_file in sorted(features_dir.glob("features_*.parquet")):
        try:
            underlying, _day = _parse_underlying_and_date(features_file.stem, "features")
            df = pl.read_parquet(features_file, columns=[
                'ce_spread', 'pe_spread', 
                'ce_obi_5', 'pe_obi_5',
                'ce_bid_depth_5', 'ce_ask_depth_5',
                'pe_bid_depth_5', 'pe_ask_depth_5'
            ])
            per_underlying[underlying or "UNKNOWN"].append(df)
        except:
            continue
    
    if not per_underlying:
        return {}

    stats_by_underlying = {}
    for underlying, dfs in per_underlying.items():
        combined = pl.concat(dfs)
        stats_by_underlying[underlying] = {
            "ce_spread": {
                "avg": float(combined["ce_spread"].mean()),
                "median": float(combined["ce_spread"].median()),
                "p95": float(combined["ce_spread"].quantile(0.95)),
            },
            "pe_spread": {
                "avg": float(combined["pe_spread"].mean()),
                "median": float(combined["pe_spread"].median()),
                "p95": float(combined["pe_spread"].quantile(0.95)),
            },
            "ce_obi": {
                "avg": float(combined["ce_obi_5"].mean()),
                "median": float(combined["ce_obi_5"].median()),
            },
            "pe_obi": {
                "avg": float(combined["pe_obi_5"].mean()),
                "median": float(combined["pe_obi_5"].median()),
            },
            "ce_avg_bid_depth": float(combined["ce_bid_depth_5"].mean()),
            "ce_avg_ask_depth": float(combined["ce_ask_depth_5"].mean()),
            "pe_avg_bid_depth": float(combined["pe_bid_depth_5"].mean()),
            "pe_avg_ask_depth": float(combined["pe_ask_depth_5"].mean()),
        }

    return stats_by_underlying


def compute_liquidity_statistics(features_dir: Path):
    """
    Aggregate liquidity pull/replenish/flicker metrics across all days (by underlying).
    """
    per_underlying = defaultdict(list)

    cols = [
        "ce_pull_rate_30s",
        "ce_replenish_rate_30s",
        "ce_net_liquidity_30s",
        "ce_flicker_30s",
        "pe_pull_rate_30s",
        "pe_replenish_rate_30s",
        "pe_net_liquidity_30s",
        "pe_flicker_30s",
        "flicker_30s",
        "opt_vol_1s",
        "opt_active_1s",
        "rv_30s",
        "dte_days",
    ]

    for features_file in sorted(features_dir.glob("features_*.parquet")):
        try:
            underlying, _day = _parse_underlying_and_date(features_file.stem, "features")
            df = pl.read_parquet(features_file, columns=[c for c in cols if c in pl.read_parquet_schema(features_file)])
            per_underlying[underlying or "UNKNOWN"].append(df)
        except Exception:
            continue

    if not per_underlying:
        return {}

    out = {}
    for underlying, dfs in per_underlying.items():
        combined = pl.concat(dfs)

        def agg_rate(col: str):
            if col not in combined.columns:
                return {"avg": 0.0, "p95": 0.0}
            s = combined[col]
            return {
                "avg": _safe_float(s.mean()),
                "p95": _quantile_or_default(s, 0.95),
            }

        def agg_frac(col: str):
            if col not in combined.columns:
                return 0.0
            return _safe_float((combined[col].cast(pl.Int64) == 1).mean())

        out[underlying] = {
            "ce_pull_rate_30s": agg_rate("ce_pull_rate_30s"),
            "ce_replenish_rate_30s": agg_rate("ce_replenish_rate_30s"),
            "pe_pull_rate_30s": agg_rate("pe_pull_rate_30s"),
            "pe_replenish_rate_30s": agg_rate("pe_replenish_rate_30s"),
            "flicker_frac": agg_frac("flicker_30s"),
            "ce_flicker_frac": agg_frac("ce_flicker_30s"),
            "pe_flicker_frac": agg_frac("pe_flicker_30s"),
        }

    return out


def compute_regime_statistics(regimes_dir: Path):
    """
    Aggregate regime mix + fear/chop/burst seconds across all days (by underlying).
    """
    per_underlying = defaultdict(list)

    for f in sorted(regimes_dir.glob("regimes_*.parquet")):
        try:
            underlying, _day = _parse_underlying_and_date(f.stem, "regimes")
            df = pl.read_parquet(f, columns=["regime", "regime_code", "fear_active", "in_burst", "flicker_30s", "chop_active"])
            per_underlying[underlying or "UNKNOWN"].append(df)
        except Exception:
            continue

    if not per_underlying:
        return {}

    out = {}
    for underlying, dfs in per_underlying.items():
        combined = pl.concat(dfs)
        total = int(combined.height) if combined.height else 0
        if total == 0:
            out[underlying] = {}
            continue

        # Regime mix
        mix = (
            combined.group_by(["regime", "regime_code"])
            .len()
            .with_columns((pl.col("len") / total).alias("frac"))
            .sort("len", descending=True)
        )

        out[underlying] = {
            "total_seconds": total,
            "regime_mix": [
                {
                    "regime": r["regime"],
                    "regime_code": int(r["regime_code"]),
                    "seconds": int(r["len"]),
                    "frac": _safe_float(r["frac"]),
                }
                for r in mix.iter_rows(named=True)
            ],
            "fear_frac": _safe_float((combined["fear_active"].cast(pl.Int64) == 1).mean()) if "fear_active" in combined.columns else 0.0,
            "burst_frac": _safe_float((combined["in_burst"].cast(pl.Int64) == 1).mean()) if "in_burst" in combined.columns else 0.0,
            "flicker_frac": _safe_float((combined["flicker_30s"].cast(pl.Int64) == 1).mean()) if "flicker_30s" in combined.columns else 0.0,
            "chop_frac": _safe_float((combined["chop_active"].cast(pl.Int64) == 1).mean()) if "chop_active" in combined.columns else 0.0,
        }

    return out


def compute_vacuum_vs_trade_statistics(bursts_df: pl.DataFrame, dte_buckets=[0, 2, 4, 6]):
    """
    Decompose bursts into trade-driven vs vacuum-driven vs mixed using (TPS, vacuum_score).
    Classification thresholds are computed per underlying from global quantiles.
    """
    needed = {"tps", "vacuum_score"}
    if not needed.issubset(set(bursts_df.columns)):
        return {}

    out = {}
    for underlying in bursts_df["underlying"].unique().to_list() if "underlying" in bursts_df.columns else ["ALL"]:
        udf = bursts_df.filter(pl.col("underlying") == underlying) if underlying != "ALL" else bursts_df
        if udf.is_empty():
            continue

        tps = udf["tps"].cast(pl.Float64)
        vs = udf["vacuum_score"].cast(pl.Float64)
        tps_hi = _quantile_or_default(tps, 0.70)
        tps_lo = _quantile_or_default(tps, 0.30)
        vs_hi = _quantile_or_default(vs, 0.70)
        vs_lo = _quantile_or_default(vs, 0.30)

        def classify(df: pl.DataFrame) -> dict:
            if df.is_empty():
                return {"trade_driven": 0, "vacuum_driven": 0, "mixed": 0, "total": 0}
            cond_trade = (pl.col("tps") >= tps_hi) & (pl.col("vacuum_score") <= vs_lo)
            cond_vac = (pl.col("vacuum_score") >= vs_hi) & (pl.col("tps") <= tps_lo)
            total = int(df.height)
            trade_ct = int(df.select(cond_trade.sum()).item())
            vac_ct = int(df.select(cond_vac.sum()).item())
            mixed_ct = total - trade_ct - vac_ct
            return {
                "trade_driven": trade_ct,
                "vacuum_driven": vac_ct,
                "mixed": mixed_ct,
                "total": total,
            }

        overall = classify(udf)

        by_dte = {}
        for bucket in dte_buckets:
            by_dte[str(bucket)] = classify(_filter_bursts_by_dte_bucket(udf, bucket))

        by_tod = {}
        if "time_of_day" in udf.columns:
            for tod in ["morning", "midday", "afternoon"]:
                by_tod[tod] = classify(udf.filter(pl.col("time_of_day") == tod))

        out[underlying] = {
            "thresholds": {
                "tps_hi": tps_hi,
                "tps_lo": tps_lo,
                "vacuum_hi": vs_hi,
                "vacuum_lo": vs_lo,
            },
            "overall": overall,
            "by_dte_bucket": by_dte,
            "by_time_of_day": by_tod,
        }

    return out


def generate_truth_tables(data_dir: Path, output_file: Path):
    """
    Generate complete truth tables for the market
    """
    print("="*80)
    print("GENERATING TRUTH TABLES")
    print("="*80)
    
    truth_tables = {}
    
    # Load burst data
    print("\nLoading burst data...")
    bursts_dir = data_dir / 'bursts'
    bursts_df = load_all_bursts(bursts_dir)
    
    if bursts_df is not None and len(bursts_df) > 0:
        print(f"  Loaded {len(bursts_df):,} burst events")
        
        # Compute burst statistics
        print("\nComputing burst statistics by DTE...")
        if "underlying" in bursts_df.columns:
            burst_stats = {}
            for underlying in bursts_df["underlying"].unique().to_list():
                burst_stats[underlying] = compute_burst_statistics(
                    bursts_df.filter(pl.col("underlying") == underlying)
                )
            truth_tables["burst_statistics"] = burst_stats

            for underlying, u_stats in burst_stats.items():
                for dte, stats in u_stats.items():
                    print(
                        f"  {underlying} DTE {dte}: {stats['total_bursts']} bursts, "
                        f"avg size {stats['avg_burst_size']:.1f} points, "
                        f"avg duration {stats['avg_duration']:.1f}s"
                    )
        else:
            burst_stats = compute_burst_statistics(bursts_df)
            truth_tables["burst_statistics"] = burst_stats

            for dte, stats in burst_stats.items():
                print(
                    f"  DTE {dte}: {stats['total_bursts']} bursts, "
                    f"avg size {stats['avg_burst_size']:.1f} points, "
                    f"avg duration {stats['avg_duration']:.1f}s"
                )
    else:
        print("  ⚠️  No burst data found")
        truth_tables['burst_statistics'] = {}
    
    # Load microstructure data
    print("\nComputing microstructure statistics...")
    features_dir = data_dir / 'features'
    micro_stats = compute_microstructure_statistics(features_dir)
    truth_tables['microstructure'] = micro_stats
    
    if micro_stats:
        # Print one-line summary for each underlying.
        for underlying, stats in micro_stats.items():
            print(f"  {underlying} CE spread avg: ₹{stats['ce_spread']['avg']:.2f}")
            print(f"  {underlying} PE spread avg: ₹{stats['pe_spread']['avg']:.2f}")

    # Liquidity stats (pull/replenish/flicker)
    print("\nComputing liquidity statistics...")
    liquidity_stats = compute_liquidity_statistics(features_dir)
    truth_tables["liquidity"] = liquidity_stats

    # Regime mix stats
    print("\nComputing regime statistics...")
    regimes_dir = data_dir / "regimes"
    regime_stats = compute_regime_statistics(regimes_dir)
    truth_tables["regimes"] = regime_stats

    # Vacuum vs trade decomposition (burst-level)
    if bursts_df is not None and len(bursts_df) > 0:
        print("\nComputing trade-vs-vacuum decomposition...")
        truth_tables["vacuum_vs_trade"] = compute_vacuum_vs_trade_statistics(bursts_df)

    # Forward-move truths (filter-first truth finding)
    print("\nComputing forward-move truth tables (compression / OBI / accel filters)...")
    truth_tables["forward_moves"] = compute_forward_move_truths(features_dir)

    # Burst follow-through / reversal risk
    print("\nComputing burst follow-through statistics...")
    truth_tables["burst_follow_through"] = compute_burst_follow_through_statistics(bursts_dir, features_dir)

    # OBI persistence
    print("\nComputing OBI persistence statistics...")
    truth_tables["obi_persistence"] = compute_obi_persistence_statistics(features_dir)

    # Vacuum-like seconds (book collapses signature)
    print("\nComputing vacuum-seconds statistics...")
    truth_tables["vacuum_seconds"] = compute_vacuum_seconds_statistics(features_dir)

    # Premium richness proxies (no BS inversion)
    print("\nComputing straddle richness statistics...")
    truth_tables["straddle_richness"] = compute_straddle_richness_statistics(features_dir)

    # Regime duration stats
    print("\nComputing regime duration statistics...")
    truth_tables["regime_durations"] = compute_regime_duration_statistics(regimes_dir)

    # Liquidity stats conditioned by regime
    print("\nComputing liquidity-by-regime statistics...")
    truth_tables["liquidity_conditioned"] = compute_liquidity_conditioned_statistics(features_dir)

    # Fear edge stats (post fear-event burst)
    print("\nComputing fear-edge statistics...")
    truth_tables["fear_edge"] = compute_fear_edge_statistics(bursts_dir, features_dir)

    # Burst response convexity proxy
    if bursts_df is not None and len(bursts_df) > 0:
        print("\nComputing burst response by size bucket...")
        truth_tables["burst_response_by_size"] = compute_burst_response_by_size(bursts_df)
    
    # Count available days
    features_files = list(features_dir.glob("features_*.parquet"))
    bursts_files = list(bursts_dir.glob("bursts_*.parquet"))
    features_file_count = len(features_files)
    bursts_file_count = len(bursts_files)
    regimes_file_count = len(list((data_dir / "regimes").glob("regimes_*.parquet")))

    days_by_underlying = defaultdict(set)
    for f in features_files:
        underlying, day = _parse_underlying_and_date(f.stem, "features")
        if day:
            days_by_underlying[underlying or "UNKNOWN"].add(day)

    days_with_bursts_by_underlying = defaultdict(set)
    total_burst_events = 0
    if bursts_df is not None and len(bursts_df) > 0:
        total_burst_events = int(len(bursts_df))
        if "underlying" in bursts_df.columns and "date" in bursts_df.columns:
            for row in (
                bursts_df.select(["underlying", "date"]).unique().iter_rows(named=True)
            ):
                days_with_bursts_by_underlying[row["underlying"]].add(row["date"])
    
    truth_tables['metadata'] = {
        'feature_files': features_file_count,
        'burst_files': bursts_file_count,
        'regime_files': regimes_file_count,
        'days_by_underlying': {k: len(v) for k, v in days_by_underlying.items()},
        'days_with_bursts_by_underlying': {k: len(v) for k, v in days_with_bursts_by_underlying.items()},
        'total_burst_events': total_burst_events,
        'generated_at': datetime.now().isoformat(),
    }
    
    # Save
    print(f"\nSaving truth tables to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(truth_tables, f, indent=2)

    # Also emit a human-readable report beside the JSON.
    report_path = output_file.with_name("truth_report.md")
    render_truth_report(truth_tables, report_path)
    
    print(f"✓ Truth tables saved")
    
    return truth_tables


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "market_truth_data"
    output_file = data_dir / "statistics" / "truth_tables.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    truth_tables = generate_truth_tables(data_dir, output_file)
    
    print(f"\n{'='*80}")
    print(f"COMPLETE")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
