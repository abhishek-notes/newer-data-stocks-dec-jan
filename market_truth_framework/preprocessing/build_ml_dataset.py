#!/usr/bin/env python3
"""
Build a per-second labeled dataset from Market Truth features.

Purpose:
- Train / validate “adverse selection” predictors and regime filters without writing a full strategy.
- Produce forward-looking labels like:
  - next-60s spot range (points)
  - next-60s max ATM straddle expansion (adverse for a seller)
  - next-60s straddle change

Input:
  market_truth_data/features/features_{UNDERLYING}_{YYYY-MM-DD}.parquet

Output (default):
  market_truth_data/ml/labels_{UNDERLYING}_{YYYY-MM-DD}.parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view


def _parse_underlying_and_date(stem: str, prefix: str) -> tuple[str | None, str | None]:
    parts = stem.split("_")
    if len(parts) >= 3:
        return parts[1], parts[2]
    if len(parts) == 2:
        return None, parts[1]
    return None, None


def _dte_bucket(dte_days: np.ndarray) -> np.ndarray:
    out = np.full(len(dte_days), 6, dtype=np.int16)
    out[dte_days <= 0] = 0
    out[(dte_days >= 1) & (dte_days <= 2)] = 2
    out[(dte_days >= 3) & (dte_days <= 4)] = 4
    return out


def _forward_window_range(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    window = int(horizon_s) + 1
    if window <= 1 or arr.size < window:
        return np.array([], dtype=np.float32)
    w = sliding_window_view(arr.astype(np.float64), window_shape=window)
    return (w.max(axis=1) - w.min(axis=1)).astype(np.float32)


def _forward_window_max_increase(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    window = int(horizon_s) + 1
    if window <= 1 or arr.size < window:
        return np.array([], dtype=np.float32)
    w = sliding_window_view(arr.astype(np.float64), window_shape=window)
    return (w.max(axis=1) - w[:, 0]).astype(np.float32)


def _forward_change(arr: np.ndarray, horizon_s: int) -> np.ndarray:
    h = int(horizon_s)
    if h <= 0 or arr.size <= h:
        return np.array([], dtype=np.float32)
    return (arr[h:].astype(np.float64) - arr[:-h].astype(np.float64)).astype(np.float32)


def _compute_straddle_richness(
    *,
    timestamps_s: np.ndarray,
    spot: np.ndarray,
    dte_days: np.ndarray,
    rv_120: np.ndarray,
    straddle: np.ndarray,
    expiry_close_hhmm: tuple[int, int] = (15, 30),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return:
      - atm_iv_proxy (ATM approximation)
      - straddle_vs_rv120_ratio
    """
    close_offset_s = int(expiry_close_hhmm[0] * 3600 + expiry_close_hhmm[1] * 60)
    sec_per_year = 365.0 * 24.0 * 3600.0

    ts = timestamps_s.astype("datetime64[s]")
    day = ts.astype("datetime64[D]")
    expiry_day = day + dte_days.astype("timedelta64[D]")
    expiry_dt = expiry_day.astype("datetime64[s]") + np.timedelta64(close_offset_s, "s")
    tte_s = (expiry_dt - ts).astype("timedelta64[s]").astype(np.int64)
    tte_s = np.maximum(tte_s, 60)

    T = tte_s.astype(np.float64) / sec_per_year
    eps = 1e-12

    atm_iv_proxy = (straddle / (spot + eps)) * np.sqrt(np.pi / (2.0 * T))
    rv_points_per_s = spot * rv_120
    rv_to_expiry = rv_points_per_s * np.sqrt(tte_s.astype(np.float64))
    ratio = straddle / (rv_to_expiry + eps)

    return atm_iv_proxy.astype(np.float32), ratio.astype(np.float32)


@dataclass(frozen=True)
class BuildSpec:
    horizons_s: list[int]
    expiry_close_hhmm: tuple[int, int]


def build_one_file(features_path: Path, out_path: Path, spec: BuildSpec) -> dict[str, int]:
    schema = pl.read_parquet_schema(features_path)
    needed = [
        "timestamp",
        "timestamp_ns",
        "underlying",
        "spot_price",
        "dte_days",
        "rv_120s",
        "accel_10s",
        "rv_10s",
        "rv_30s",
        "ce_obi_5",
        "pe_obi_5",
        "ce_spread",
        "pe_spread",
        "ce_mid",
        "pe_mid",
        "ce_pull_rate_30s",
        "ce_replenish_rate_30s",
        "pe_pull_rate_30s",
        "pe_replenish_rate_30s",
        "flicker_30s",
        "regime_code",
        "regime",
        "in_burst",
        "fear_active",
        "chop_active",
    ]
    cols = [c for c in needed if c in schema]
    df = pl.read_parquet(features_path, columns=cols)
    if df.is_empty():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame().write_parquet(out_path)
        return {"rows_in": 0, "rows_out": 0}

    # Core arrays
    ts = df["timestamp"].to_numpy().astype("datetime64[s]")
    spot = df["spot_price"].cast(pl.Float64).to_numpy()
    dte = df["dte_days"].cast(pl.Int32).to_numpy()
    rv_120 = df["rv_120s"].cast(pl.Float64).to_numpy() if "rv_120s" in df.columns else np.zeros(len(df))
    straddle = (
        (df["ce_mid"].cast(pl.Float64) + df["pe_mid"].cast(pl.Float64)).to_numpy()
        if ("ce_mid" in df.columns and "pe_mid" in df.columns)
        else np.zeros(len(df))
    )

    max_h = max(spec.horizons_s) if spec.horizons_s else 0
    if len(df) <= max_h:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame().write_parquet(out_path)
        return {"rows_in": int(len(df)), "rows_out": 0}

    # Truncate to rows where ALL forward labels exist.
    base_len = int(len(df) - max_h)
    df_cut = df.head(base_len)

    spot_cut = spot[:base_len]
    straddle_cut = straddle[:base_len]
    dte_cut = dte[:base_len]
    rv_120_cut = rv_120[:base_len]
    ts_cut = ts[:base_len]

    # Derived features
    obi_bal = None
    if "ce_obi_5" in df_cut.columns and "pe_obi_5" in df_cut.columns:
        ce = df_cut["ce_obi_5"].cast(pl.Float64).to_numpy()
        pe = df_cut["pe_obi_5"].cast(pl.Float64).to_numpy()
        obi_bal = np.maximum(np.abs(ce), np.abs(pe)).astype(np.float32)

    spread_total = None
    if "ce_spread" in df_cut.columns and "pe_spread" in df_cut.columns:
        spread_total = (df_cut["ce_spread"].cast(pl.Float64) + df_cut["pe_spread"].cast(pl.Float64)).to_numpy().astype(
            np.float32
        )

    atm_iv_proxy, straddle_vs_rv = _compute_straddle_richness(
        timestamps_s=ts_cut,
        spot=spot_cut,
        dte_days=dte_cut,
        rv_120=rv_120_cut,
        straddle=straddle_cut,
        expiry_close_hhmm=spec.expiry_close_hhmm,
    )

    # Labels
    label_cols: dict[str, np.ndarray] = {}
    for h in spec.horizons_s:
        label_cols[f"y_spot_range_{h}s"] = _forward_window_range(spot, h)[:base_len]
        label_cols[f"y_straddle_max_increase_{h}s"] = _forward_window_max_increase(straddle, h)[:base_len]
        label_cols[f"y_spot_change_{h}s"] = _forward_change(spot, h)[:base_len]
        label_cols[f"y_straddle_change_{h}s"] = _forward_change(straddle, h)[:base_len]

    # Output dataset
    out_df = df_cut.with_columns(
        [
            pl.Series("straddle_mid", straddle_cut.astype(np.float32)),
            pl.Series("dte_bucket", _dte_bucket(dte_cut).astype(np.int16)),
            pl.Series("obi_balance", obi_bal) if obi_bal is not None else pl.lit(None).alias("obi_balance"),
            pl.Series("spread_total", spread_total) if spread_total is not None else pl.lit(None).alias("spread_total"),
            pl.Series("atm_iv_proxy", atm_iv_proxy),
            pl.Series("straddle_vs_rv120_ratio", straddle_vs_rv),
            *[pl.Series(k, v.astype(np.float32)) for k, v in label_cols.items()],
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(out_path, compression="zstd", statistics=True)
    return {"rows_in": int(len(df)), "rows_out": int(out_df.height)}


def main() -> int:
    base_dir = Path(__file__).resolve().parent.parent
    default_features_dir = base_dir / "market_truth_data" / "features"
    default_out_dir = base_dir / "market_truth_data" / "ml"

    p = argparse.ArgumentParser(description="Build per-second ML dataset (forward labels) from features files.")
    p.add_argument("--features-dir", type=Path, default=default_features_dir)
    p.add_argument("--out-dir", type=Path, default=default_out_dir)
    p.add_argument("--underlyings", type=str, default="BANKNIFTY,NIFTY")
    p.add_argument("--horizons", type=str, default="10,30,60,120", help="Comma-separated horizons in seconds")
    p.add_argument("--expiry-close", type=str, default="15:30", help="Expiry close time HH:MM for time-to-expiry proxies")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    underlyings = [u.strip().upper() for u in args.underlyings.split(",") if u.strip()]
    horizons_s = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    hh, mm = args.expiry_close.split(":")
    expiry_close = (int(hh), int(mm))

    spec = BuildSpec(horizons_s=horizons_s, expiry_close_hhmm=expiry_close)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows_in = 0
    rows_out = 0
    files = sorted(args.features_dir.glob("features_*.parquet"))
    for f in files:
        underlying, day = _parse_underlying_and_date(f.stem, "features")
        if underlying not in underlyings or not day:
            continue
        out_path = args.out_dir / f"labels_{underlying}_{day}.parquet"
        if out_path.exists() and not args.overwrite:
            continue
        stats = build_one_file(f, out_path, spec)
        rows_in += stats["rows_in"]
        rows_out += stats["rows_out"]

    print(f"✓ Wrote ML labels to {args.out_dir} (rows_in={rows_in:,}, rows_out={rows_out:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

