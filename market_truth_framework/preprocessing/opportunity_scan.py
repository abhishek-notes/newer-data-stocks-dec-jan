#!/usr/bin/env python3
"""
Opportunity scan for strategy-style entry filters.

Goal:
- Convert per-second labels into "entry opportunities" by collapsing contiguous
  filter-true seconds into segments and taking the segment-start as the entry.
- Report frequency + tail risk (spot range + straddle max adverse) by:
  underlying, DTE bucket, filter stack, horizon.

Inputs:
  market_truth_data/ml/labels_{UNDERLYING}_{YYYY-MM-DD}.parquet
  market_truth_data/features/features_{UNDERLYING}_{YYYY-MM-DD}.parquet

Outputs (default):
  market_truth_data/statistics/opportunity_scan_aggregate.csv
  market_truth_data/statistics/opportunity_scan_by_day.csv
  market_truth_data/statistics/opportunity_summary.md
"""

from __future__ import annotations

import argparse
import glob
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view


def _parse_underlying_and_date(stem: str) -> tuple[str | None, str | None]:
    # labels_{UNDERLYING}_{YYYY-MM-DD}
    parts = stem.split("_")
    if len(parts) >= 3:
        return parts[1], parts[2]
    return None, None


def _parse_threshold_map(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid threshold mapping '{part}' (expected KEY=VALUE)")
        key, val = part.split("=", 1)
        out[key.strip().upper()] = float(val.strip())
    return out


def _seconds_since_midnight(ts_s: np.ndarray) -> np.ndarray:
    ts_s = ts_s.astype("datetime64[s]")
    day = ts_s.astype("datetime64[D]")
    return (ts_s - day).astype("timedelta64[s]").astype(np.int32)


def _trailing_range(arr: np.ndarray, window_s: int) -> np.ndarray:
    w = int(window_s)
    if w <= 1:
        return np.zeros(arr.size, dtype=np.float32)
    if arr.size < w:
        return np.full(arr.size, np.nan, dtype=np.float32)
    v = sliding_window_view(arr.astype(np.float64), window_shape=w)
    r = (v.max(axis=1) - v.min(axis=1)).astype(np.float32)
    out = np.full(arr.size, np.nan, dtype=np.float32)
    out[w - 1 :] = r
    return out


def _rolling_mean(arr: np.ndarray, window_s: int) -> np.ndarray:
    w = int(window_s)
    x = arr.astype(np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    if w <= 1:
        return x.astype(np.float32)
    if x.size < w:
        return np.full(x.size, np.nan, dtype=np.float32)
    v = sliding_window_view(x, window_shape=w)
    rm = np.nanmean(v, axis=1).astype(np.float32)
    out = np.full(x.size, np.nan, dtype=np.float32)
    out[w - 1 :] = rm
    return out


def _run_starts(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (start_indices, run_lengths) for contiguous True segments in mask.
    """
    if mask.size == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    m = mask.astype(np.int8)
    diff = np.diff(m, prepend=0, append=0)
    starts = np.where(diff == 1)[0].astype(np.int32)
    ends = (np.where(diff == -1)[0] - 1).astype(np.int32)
    lens = (ends - starts + 1).astype(np.int32)
    return starts, lens


def _apply_min_gap(starts: np.ndarray, lens: np.ndarray, gap_s: int) -> tuple[np.ndarray, np.ndarray]:
    g = int(gap_s)
    if g <= 0 or starts.size == 0:
        return starts, lens
    keep_idx: list[int] = []
    last = -10**9
    for i, s in enumerate(starts.tolist()):
        if s - last >= g:
            keep_idx.append(i)
            last = s
    if not keep_idx:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    ki = np.array(keep_idx, dtype=np.int32)
    return starts[ki], lens[ki]


def _entries_from_segments(
    *,
    seg_mask: np.ndarray,
    entry_ok: np.ndarray,
    observed: np.ndarray,
    min_segment_len_s: int,
    entry_search_s: int,
    min_entry_gap_s: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build entry indices from a segment mask.

    - Segments are contiguous True runs of seg_mask.
    - A segment is eligible if its run length >= min_segment_len_s.
    - Entry is the first second within the first `entry_search_s` seconds of
      the segment where (observed & entry_ok) is True.
    - Enforce a minimum spacing between resulting entries (min_entry_gap_s).
    """
    starts, lens = _run_starts(seg_mask)
    if starts.size == 0:
        return starts, lens

    if min_segment_len_s > 1:
        keep = lens >= int(min_segment_len_s)
        starts = starts[keep]
        lens = lens[keep]
        if starts.size == 0:
            return starts, lens

    search = max(1, int(entry_search_s)) if entry_search_s is not None else 1
    picked: list[int] = []
    picked_lens: list[int] = []
    for s, l in zip(starts.tolist(), lens.tolist()):
        max_idx = s + min(l, search)
        idxs = np.arange(s, max_idx, dtype=np.int32)
        ok = observed[idxs] & entry_ok[idxs]
        if not ok.any():
            continue
        first = int(idxs[int(np.flatnonzero(ok)[0])])
        picked.append(first)
        picked_lens.append(int(l))

    if not picked:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    ent = np.array(picked, dtype=np.int32)
    ent_lens = np.array(picked_lens, dtype=np.int32)
    # Entries are already in chronological order; apply spacing.
    ent, ent_lens = _apply_min_gap(ent, ent_lens, int(min_entry_gap_s))
    return ent, ent_lens


@dataclass(frozen=True)
class Thresholds:
    accel_p: float
    range60_p: float
    spread_total_p: float
    richness_p: float


def _compute_thresholds(
    *,
    label_files: list[Path],
    features_dir: Path,
    min_seconds: int,
    start_s: int,
    end_s: int,
    range_window_s: int,
    quantile: float,
    richness_quantile: float,
    richness_window_s: int,
    obi_max: float,
) -> dict[str, Thresholds]:
    """
    Compute per-underlying quantile thresholds on a base mask:
      - time-of-day window
      - in_burst == 0
      - ce_observed & pe_observed (avoid stale forward-fills)
    """
    vals: dict[str, dict[str, list[np.ndarray]]] = {}
    for lf in label_files:
        underlying, day = _parse_underlying_and_date(lf.stem)
        if not underlying or not day:
            continue

        feat_path = features_dir / f"features_{underlying}_{day}.parquet"
        if not feat_path.exists():
            continue

        lab = pl.read_parquet(lf, columns=["timestamp", "spot_price", "in_burst", "accel_10s", "spread_total", "straddle_vs_rv120_ratio", "obi_balance"])
        if lab.height < min_seconds:
            continue
        feat = pl.read_parquet(feat_path, columns=["timestamp", "ce_observed", "pe_observed"])
        # Align to label length (labels are truncated by max horizon)
        feat = feat.head(lab.height)
        df = lab.join(feat, on="timestamp", how="left")

        ts = df["timestamp"].to_numpy().astype("datetime64[s]")
        tod = _seconds_since_midnight(ts)
        mask = (tod >= start_s) & (tod <= end_s)
        mask &= df["in_burst"].to_numpy().astype(np.int8) == 0
        mask &= (df["ce_observed"].to_numpy().astype(np.int8) == 1) & (df["pe_observed"].to_numpy().astype(np.int8) == 1)
        # Keep OBI reasonably bounded even for threshold computation.
        if "obi_balance" in df.columns and df["obi_balance"].null_count() == 0:
            mask &= df["obi_balance"].to_numpy().astype(np.float32) <= float(max(obi_max, 0.35))

        if mask.sum() < min_seconds:
            continue

        spot = df["spot_price"].to_numpy().astype(np.float64)
        tr = _trailing_range(spot, range_window_s).astype(np.float32)

        accel = df["accel_10s"].to_numpy().astype(np.float32)
        spread_total = df["spread_total"].to_numpy().astype(np.float32)
        rich = df["straddle_vs_rv120_ratio"].to_numpy().astype(np.float32)
        rich_rm = _rolling_mean(rich, richness_window_s)

        vals.setdefault(underlying, {})
        vals[underlying].setdefault("accel", []).append(accel[mask & np.isfinite(accel)])
        vals[underlying].setdefault("range60", []).append(tr[mask & np.isfinite(tr)])
        vals[underlying].setdefault("spread_total", []).append(spread_total[mask & np.isfinite(spread_total)])
        vals[underlying].setdefault("richness", []).append(rich_rm[mask & np.isfinite(rich_rm)])

    out: dict[str, Thresholds] = {}
    for underlying, buckets in vals.items():
        def _q(key: str, q: float) -> float:
            arrs = buckets.get(key, [])
            if not arrs:
                return float("nan")
            flat = np.concatenate(arrs)
            if flat.size == 0:
                return float("nan")
            return float(np.quantile(flat, q))

        out[underlying] = Thresholds(
            accel_p=_q("accel", quantile),
            range60_p=_q("range60", quantile),
            spread_total_p=_q("spread_total", quantile),
            richness_p=_q("richness", richness_quantile),
        )
    return out


def main() -> int:
    base_dir = Path(__file__).resolve().parent.parent
    default_labels_dir = base_dir / "market_truth_data" / "ml"
    default_features_dir = base_dir / "market_truth_data" / "features"
    default_out_dir = base_dir / "market_truth_data" / "statistics"

    p = argparse.ArgumentParser(description="Opportunity scan (segment-start entries) from labels + features.")
    p.add_argument("--labels-dir", type=Path, default=default_labels_dir)
    p.add_argument("--features-dir", type=Path, default=default_features_dir)
    p.add_argument("--out-dir", type=Path, default=default_out_dir)
    p.add_argument("--underlyings", type=str, default="BANKNIFTY,NIFTY")
    p.add_argument("--horizons", type=str, default="10,30,60,120")
    p.add_argument("--obi-max", type=float, default=0.20)
    p.add_argument("--obi-window", type=int, default=30, help="Rolling window (seconds) for OBI balance filter")
    p.add_argument("--range-window", type=int, default=60)
    p.add_argument(
        "--range-thresholds",
        type=str,
        default="",
        help="Optional per-underlying trailing-range thresholds in points, e.g. 'NIFTY=10,BANKNIFTY=25'.",
    )
    p.add_argument("--quantile", type=float, default=0.30, help="Quantile for accel/range/spread thresholds")
    p.add_argument("--richness-quantile", type=float, default=0.70, help="Quantile for straddle richness threshold")
    p.add_argument("--richness-window", type=int, default=30, help="Rolling window (seconds) for straddle richness filter")
    p.add_argument("--min-seconds", type=int, default=300, help="Skip files with too few usable seconds")
    p.add_argument(
        "--min-segment-len",
        type=int,
        default=10,
        help="Only count segments that stay true for at least this many seconds (reduces flicker-driven overcount).",
    )
    p.add_argument(
        "--min-entry-gap",
        type=int,
        default=60,
        help="Minimum seconds between entries (avoids re-entering every tiny pocket).",
    )
    p.add_argument(
        "--entry-search",
        type=int,
        default=10,
        help="Search the first N seconds of a segment for an eligible entry (entry-time filters like accel/spread can be noisy).",
    )
    p.add_argument("--tag", type=str, default="", help="Suffix tag for output filenames (lets you run multiple configs).")
    p.add_argument("--start-time", type=str, default="09:25")
    p.add_argument("--end-time", type=str, default="15:15")
    args = p.parse_args()

    underlyings = {u.strip().upper() for u in args.underlyings.split(",") if u.strip()}
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
    horizons = sorted({h for h in horizons if h > 0})
    if not horizons:
        raise SystemExit("No valid horizons provided")

    start_h, start_m = (int(x) for x in args.start_time.split(":"))
    end_h, end_m = (int(x) for x in args.end_time.split(":"))
    start_s = start_h * 3600 + start_m * 60
    end_s = end_h * 3600 + end_m * 60

    label_files = [Path(p) for p in sorted(glob.glob(str(args.labels_dir / "labels_*.parquet")))]
    label_files = [p for p in label_files if (_parse_underlying_and_date(p.stem)[0] or "").upper() in underlyings]
    if not label_files:
        raise SystemExit(f"No label files found in {args.labels_dir}")

    range_thr_override = _parse_threshold_map(args.range_thresholds)

    # Pass 1: thresholds
    thresholds = _compute_thresholds(
        label_files=label_files,
        features_dir=args.features_dir,
        min_seconds=args.min_seconds,
        start_s=start_s,
        end_s=end_s,
        range_window_s=args.range_window,
        quantile=args.quantile,
        richness_quantile=args.richness_quantile,
        richness_window_s=args.richness_window,
        obi_max=float(args.obi_max),
    )
    if not thresholds:
        raise SystemExit("Could not compute thresholds (no usable files).")

    # Pass 2: entry scan
    rows: list[pl.DataFrame] = []
    for lf in label_files:
        underlying, day = _parse_underlying_and_date(lf.stem)
        if not underlying or not day or underlying.upper() not in underlyings:
            continue

        feat_path = args.features_dir / f"features_{underlying}_{day}.parquet"
        if not feat_path.exists():
            continue

        need_labels = [
            "timestamp",
            "spot_price",
            "dte_days",
            "dte_bucket",
            "rv_10s",
            "rv_30s",
            "rv_120s",
            "accel_10s",
            "obi_balance",
            "spread_total",
            "straddle_vs_rv120_ratio",
            "flicker_30s",
            "in_burst",
            "straddle_mid",
            *[f"y_spot_range_{h}s" for h in horizons],
            *[f"y_straddle_max_increase_{h}s" for h in horizons],
            *[f"y_straddle_change_{h}s" for h in horizons],
            *[f"y_spot_change_{h}s" for h in horizons],
        ]
        lab = pl.read_parquet(lf, columns=[c for c in need_labels if c in pl.read_parquet_schema(lf)])
        if lab.height < args.min_seconds:
            continue

        feat = pl.read_parquet(
            feat_path,
            columns=[
                "timestamp",
                "ce_observed",
                "pe_observed",
                "ce_bid_depth_5",
                "ce_ask_depth_5",
                "pe_bid_depth_5",
                "pe_ask_depth_5",
            ],
        ).head(lab.height)
        df = lab.join(feat, on="timestamp", how="left")

        # Arrays
        ts = df["timestamp"].to_numpy().astype("datetime64[s]")
        tod = _seconds_since_midnight(ts)
        time_ok = (tod >= start_s) & (tod <= end_s)
        not_burst = df["in_burst"].to_numpy().astype(np.int8) == 0
        observed = (df["ce_observed"].to_numpy().astype(np.int8) == 1) & (
            df["pe_observed"].to_numpy().astype(np.int8) == 1
        )
        # Important: do NOT include `observed` in the segment mask, otherwise
        # missing ticks will artificially split a single “quiet pocket” into
        # hundreds of 1–2s segments. We apply `observed` only at entry time.
        base = time_ok & not_burst

        # Strategy-style filters
        rv10 = df["rv_10s"].to_numpy().astype(np.float64)
        rv30 = df["rv_30s"].to_numpy().astype(np.float64)
        rv120 = df["rv_120s"].to_numpy().astype(np.float64)
        compression = (rv120 > 0) & (rv10 < rv30) & (rv30 < rv120)

        obi_bal = df["obi_balance"].to_numpy().astype(np.float64) if "obi_balance" in df.columns else np.full(df.height, np.nan)
        obi_rm = _rolling_mean(obi_bal.astype(np.float32), int(args.obi_window)).astype(np.float64)
        obi_ok = np.isfinite(obi_rm) & (obi_rm <= float(args.obi_max))

        accel = df["accel_10s"].to_numpy().astype(np.float64)
        accel_thr = thresholds[underlying].accel_p
        accel_ok = np.isfinite(accel) & (accel <= accel_thr)

        spot = df["spot_price"].to_numpy().astype(np.float64)
        tr60 = _trailing_range(spot, int(args.range_window)).astype(np.float64)
        range_thr = float(range_thr_override.get(underlying, thresholds[underlying].range60_p))
        range_ok = np.isfinite(tr60) & (tr60 <= range_thr)

        spread_total = df["spread_total"].to_numpy().astype(np.float64) if "spread_total" in df.columns else np.full(df.height, np.nan)
        spread_thr = thresholds[underlying].spread_total_p
        spread_ok = np.isfinite(spread_total) & (spread_total <= spread_thr)

        flicker = df["flicker_30s"].to_numpy().astype(np.int8) if "flicker_30s" in df.columns else np.zeros(df.height, dtype=np.int8)
        no_flicker = flicker == 0

        rich = df["straddle_vs_rv120_ratio"].to_numpy().astype(np.float64)
        rich_rm = _rolling_mean(rich.astype(np.float32), int(args.richness_window)).astype(np.float64)
        rich_thr = thresholds[underlying].richness_p
        rich_ok = np.isfinite(rich_rm) & (rich_rm >= rich_thr)

        # Depth floor (min across 4 sums) - used only in reporting, not as a hard filter (yet).
        depth = None
        if all(c in df.columns for c in ("ce_bid_depth_5", "ce_ask_depth_5", "pe_bid_depth_5", "pe_ask_depth_5")):
            depth = (
                df["ce_bid_depth_5"].to_numpy().astype(np.float64)
                + df["ce_ask_depth_5"].to_numpy().astype(np.float64)
                + df["pe_bid_depth_5"].to_numpy().astype(np.float64)
                + df["pe_ask_depth_5"].to_numpy().astype(np.float64)
            )

        seg_f0 = base
        seg_f1 = base & compression
        seg_f2 = base & compression & obi_ok

        # Segment definition uses slower signals; fast/noisy conditions are applied at entry-time.
        configs: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("F0_all", seg_f0, np.ones(df.height, dtype=bool)),
            ("F1_compression", seg_f1, np.ones(df.height, dtype=bool)),
            ("F2_compression_obi", seg_f2, np.ones(df.height, dtype=bool)),
            ("F3_compression_obi_low_accel", seg_f2, accel_ok),
            ("F4_plus_micro_range", seg_f2, accel_ok & range_ok),
            ("F5_plus_spread_tight", seg_f2, accel_ok & range_ok & spread_ok),
            ("F6_plus_no_flicker", seg_f2, accel_ok & range_ok & spread_ok & no_flicker),
            ("F7_plus_richness", seg_f2, accel_ok & range_ok & spread_ok & no_flicker & rich_ok),
        ]

        dte_bucket = int(df["dte_bucket"][0]) if "dte_bucket" in df.columns else 6
        dte_days = int(df["dte_days"][0]) if "dte_days" in df.columns else -999

        for filt_name, seg_mask, entry_ok in configs:
            ent, ent_lens = _entries_from_segments(
                seg_mask=seg_mask,
                entry_ok=entry_ok,
                observed=observed,
                min_segment_len_s=int(args.min_segment_len),
                entry_search_s=int(args.entry_search),
                min_entry_gap_s=int(args.min_entry_gap),
            )
            if ent.size == 0:
                continue

            straddle_mid = (
                df["straddle_mid"].to_numpy().astype(np.float32) if "straddle_mid" in df.columns else np.zeros(df.height, dtype=np.float32)
            )
            for h in horizons:
                rows.append(
                    pl.DataFrame(
                        {
                            "date": np.full(ent.size, day),
                            "underlying": np.full(ent.size, underlying),
                            "dte_days": np.full(ent.size, dte_days, dtype=np.int16),
                            "dte_bucket": np.full(ent.size, dte_bucket, dtype=np.int16),
                            "filter": np.full(ent.size, filt_name),
                            "horizon_s": np.full(ent.size, h, dtype=np.int16),
                            "segment_len_s": ent_lens,
                            "spot_price": spot[ent].astype(np.float32),
                            "straddle_mid": straddle_mid[ent],
                            "y_spot_range": df[f"y_spot_range_{h}s"].to_numpy().astype(np.float32)[ent],
                            "y_spot_change": df[f"y_spot_change_{h}s"].to_numpy().astype(np.float32)[ent],
                            "y_straddle_change": df[f"y_straddle_change_{h}s"].to_numpy().astype(np.float32)[ent],
                            "y_straddle_max_increase": df[f"y_straddle_max_increase_{h}s"].to_numpy().astype(np.float32)[ent],
                            "depth_total_5": depth[ent].astype(np.float32) if depth is not None else np.full(ent.size, np.nan, dtype=np.float32),
                        }
                    )
                )

    if not rows:
        raise SystemExit("No opportunities found (filters too strict or data missing).")

    entries = pl.concat(rows, how="vertical_relaxed")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag.strip()}" if args.tag.strip() else ""

    # Aggregate
    agg = (
        entries.group_by(["underlying", "dte_bucket", "filter", "horizon_s"])
        .agg(
            [
                pl.len().alias("n_entries"),
                pl.col("date").n_unique().alias("n_days"),
                (pl.len() / pl.col("date").n_unique()).alias("entries_per_day"),
                pl.col("segment_len_s").median().alias("seg_len_p50_s"),
                pl.col("segment_len_s").quantile(0.9).alias("seg_len_p90_s"),
                pl.col("y_straddle_change").mean().alias("mean_straddle_change"),
                pl.col("y_straddle_change").median().alias("p50_straddle_change"),
                pl.col("y_straddle_change").quantile(0.9).alias("p90_straddle_change"),
                pl.col("y_straddle_change").quantile(0.95).alias("p95_straddle_change"),
                (pl.col("y_straddle_change") < 0).mean().alias("win_rate_straddle_decay"),
                pl.col("y_straddle_max_increase").quantile(0.95).alias("p95_straddle_max_increase"),
                pl.col("y_spot_range").quantile(0.95).alias("p95_spot_range"),
                pl.col("depth_total_5").quantile(0.1).alias("p10_depth_total_5"),
            ]
        )
        .sort(["underlying", "dte_bucket", "filter", "horizon_s"])
    )
    agg_path = args.out_dir / f"opportunity_scan_aggregate{tag}.csv"
    agg.write_csv(agg_path)

    # By-day (use horizon=60s for decision usefulness; keep multiple filters)
    by_day = (
        entries.filter(pl.col("horizon_s") == 60)
        .group_by(["date", "underlying", "dte_bucket", "filter"])
        .agg(
            [
                pl.len().alias("n_entries"),
                pl.col("segment_len_s").median().alias("seg_len_p50_s"),
                pl.col("y_straddle_change").mean().alias("mean_straddle_change_60s"),
                pl.col("y_straddle_max_increase").quantile(0.95).alias("p95_straddle_max_increase_60s"),
                pl.col("y_spot_range").quantile(0.95).alias("p95_spot_range_60s"),
            ]
        )
        .sort(["underlying", "date", "filter"])
    )
    by_day_path = args.out_dir / f"opportunity_scan_by_day{tag}.csv"
    by_day.write_csv(by_day_path)

    # Markdown summary
    lines: list[str] = []
    lines.append("# Opportunity Scan Summary\n")
    lines.append(f"Generated at: `{datetime.now().isoformat()}`\n")
    lines.append("## Config\n")
    lines.append(f"- Labels: `{args.labels_dir}`\n")
    lines.append(f"- Features: `{args.features_dir}`\n")
    lines.append(f"- Time window: `{args.start_time}`..`{args.end_time}`\n")
    lines.append(f"- OBI max: `{args.obi_max}`\n")
    lines.append(f"- OBI window: `{args.obi_window}s`\n")
    lines.append(f"- Trailing range window: `{args.range_window}s`\n")
    if range_thr_override:
        lines.append(f"- Range thresholds override: `{range_thr_override}`\n")
    lines.append(f"- Min segment len: `{args.min_segment_len}s`\n")
    lines.append(f"- Min entry gap: `{args.min_entry_gap}s`\n")
    lines.append(f"- Entry search: `{args.entry_search}s`\n")
    lines.append(f"- Quantiles: accel/range/spread=`p{int(args.quantile*100)}` | richness=`p{int(args.richness_quantile*100)}`\n")
    lines.append("\n## Derived thresholds (per underlying)\n")
    for under in sorted(thresholds):
        th = thresholds[under]
        lines.append(
            f"- {under}: accel_p={th.accel_p:.3f} | range60_p={th.range60_p:.2f} | spread_total_p={th.spread_total_p:.2f} | richness_p={th.richness_p:.3f}\n"
        )

    lines.append("\n## Quick take (horizon=60s)\n")
    top = (
        agg.filter(pl.col("horizon_s") == 60)
        .with_columns(
            [
                (-pl.col("mean_straddle_change")).alias("mean_short_pnl"),
            ]
        )
        .select(
            [
                "underlying",
                "dte_bucket",
                "filter",
                "n_entries",
                "entries_per_day",
                "mean_short_pnl",
                "p95_straddle_max_increase",
                "p95_spot_range",
            ]
        )
        .sort(["underlying", "dte_bucket", "filter"])
    )
    # Render a small markdown table (no extra deps).
    preview = top.head(80)
    cols = preview.columns
    rows_dicts = preview.to_dicts()
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for r in rows_dicts:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines.append("")

    out_md = args.out_dir / f"opportunity_summary{tag}.md"
    out_md.write_text("\n".join(lines))

    print(f"✓ Wrote {agg_path}")
    print(f"✓ Wrote {by_day_path}")
    print(f"✓ Wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
