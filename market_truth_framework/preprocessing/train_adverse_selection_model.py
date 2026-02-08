#!/usr/bin/env python3
"""
Train an "adverse selection" predictor from Market Truth labels.

Target (default):
  y = 1 if next-60s max straddle expansion >= q (e.g. 95th percentile)

Training is *time-split by day* (no random shuffling) to avoid leakage.

Inputs:
  market_truth_data/ml/labels_{UNDERLYING}_{YYYY-MM-DD}.parquet
  market_truth_data/features/features_{UNDERLYING}_{YYYY-MM-DD}.parquet (for observed + depth)

Outputs (default):
  market_truth_data/statistics/adverse_selection_model_report_{UNDERLYING}.md
  market_truth_data/statistics/adverse_selection_model_metrics_{UNDERLYING}.json
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


def _parse_underlying_and_date(stem: str) -> tuple[str | None, str | None]:
    # labels_{UNDERLYING}_{YYYY-MM-DD}
    parts = stem.split("_")
    if len(parts) >= 3:
        return parts[1], parts[2]
    return None, None


def _seconds_since_midnight(ts_s: np.ndarray) -> np.ndarray:
    ts_s = ts_s.astype("datetime64[s]")
    day = ts_s.astype("datetime64[D]")
    return (ts_s - day).astype("timedelta64[s]").astype(np.int32)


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


@dataclass(frozen=True)
class Split:
    train_days: list[str]
    test_days: list[str]


def _time_split(days_sorted: list[str], test_fraction: float) -> Split:
    if not days_sorted:
        return Split(train_days=[], test_days=[])
    tf = float(test_fraction)
    tf = min(max(tf, 0.05), 0.80)
    cut = int(round(len(days_sorted) * (1.0 - tf)))
    cut = max(1, min(cut, len(days_sorted) - 1))
    return Split(train_days=days_sorted[:cut], test_days=days_sorted[cut:])


def main() -> int:
    base_dir = Path(__file__).resolve().parent.parent
    default_labels_dir = base_dir / "market_truth_data" / "ml"
    default_features_dir = base_dir / "market_truth_data" / "features"
    default_out_dir = base_dir / "market_truth_data" / "statistics"

    p = argparse.ArgumentParser(description="Train adverse-selection model from Market Truth labels.")
    p.add_argument("--underlying", type=str, default="NIFTY")
    p.add_argument("--labels-dir", type=Path, default=default_labels_dir)
    p.add_argument("--features-dir", type=Path, default=default_features_dir)
    p.add_argument("--out-dir", type=Path, default=default_out_dir)
    p.add_argument("--horizon", type=int, default=60, help="Horizon in seconds for labels (must exist in labels files)")
    p.add_argument("--event-quantile", type=float, default=0.95, help="Quantile on train set to define adverse event threshold")
    p.add_argument("--test-fraction", type=float, default=0.30)
    p.add_argument("--start-time", type=str, default="09:25")
    p.add_argument("--end-time", type=str, default="15:15")
    p.add_argument("--obi-max", type=float, default=0.20)
    p.add_argument("--obi-window", type=int, default=30)
    p.add_argument("--range-window", type=int, default=60)
    p.add_argument("--use-flicker-filter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--random-state", type=int, default=7)
    p.add_argument("--max-train-rows", type=int, default=250_000, help="Downsample train rows (0 = no cap)")
    p.add_argument("--max-test-rows", type=int, default=250_000, help="Downsample test rows (0 = no cap)")
    args = p.parse_args()

    underlying = args.underlying.strip().upper()
    h = int(args.horizon)

    start_h, start_m = (int(x) for x in args.start_time.split(":"))
    end_h, end_m = (int(x) for x in args.end_time.split(":"))
    start_s = start_h * 3600 + start_m * 60
    end_s = end_h * 3600 + end_m * 60

    label_paths = sorted(glob.glob(str(args.labels_dir / f"labels_{underlying}_*.parquet")))
    if not label_paths:
        raise SystemExit(f"No label files found for {underlying} in {args.labels_dir}")

    days = []
    for pth in label_paths:
        under, day = _parse_underlying_and_date(Path(pth).stem)
        if under and day:
            days.append(day)
    days = sorted(set(days))
    split = _time_split(days, args.test_fraction)
    if not split.train_days or not split.test_days:
        raise SystemExit("Not enough days for a train/test split.")

    need_label_cols = [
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
        "straddle_mid",
        "straddle_vs_rv120_ratio",
        "flicker_30s",
        "ce_pull_rate_30s",
        "ce_replenish_rate_30s",
        "pe_pull_rate_30s",
        "pe_replenish_rate_30s",
        "in_burst",
        f"y_straddle_max_increase_{h}s",
        f"y_straddle_change_{h}s",
        f"y_spot_range_{h}s",
    ]

    all_rows: list[pl.DataFrame] = []
    for lp in label_paths:
        stem = Path(lp).stem
        under, day = _parse_underlying_and_date(stem)
        if under != underlying or not day:
            continue
        feat_path = args.features_dir / f"features_{underlying}_{day}.parquet"
        if not feat_path.exists():
            continue

        schema = pl.read_parquet_schema(lp)
        cols = [c for c in need_label_cols if c in schema]
        if f"y_straddle_max_increase_{h}s" not in cols:
            continue

        lab = pl.read_parquet(lp, columns=cols)
        if lab.is_empty():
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
        df = lab.join(feat, on="timestamp", how="left").with_columns(pl.lit(day).alias("day"))

        # Day-local derived signals (do NOT compute across concatenated days).
        ts = df["timestamp"].to_numpy().astype("datetime64[s]")
        tod_s = _seconds_since_midnight(ts).astype(np.float32)
        spot = df["spot_price"].to_numpy().astype(np.float32)
        obi = df["obi_balance"].to_numpy().astype(np.float32) if "obi_balance" in df.columns else np.full(df.height, np.nan, dtype=np.float32)
        rich = (
            df["straddle_vs_rv120_ratio"].to_numpy().astype(np.float32)
            if "straddle_vs_rv120_ratio" in df.columns
            else np.full(df.height, np.nan, dtype=np.float32)
        )
        df = df.with_columns(
            [
                pl.Series("tod_s", tod_s),
                pl.Series("obi_rm", _rolling_mean(obi, int(args.obi_window))),
                pl.Series("range60", _trailing_range(spot, int(args.range_window))),
                pl.Series("rich_rm", _rolling_mean(rich, int(args.obi_window))),
            ]
        )
        all_rows.append(df)

    if not all_rows:
        raise SystemExit("No usable label/features pairs found.")

    df_all = pl.concat(all_rows, how="vertical_relaxed")

    # Numpy features
    tod_s = df_all["tod_s"].to_numpy().astype(np.float32)
    spot = df_all["spot_price"].to_numpy().astype(np.float32)
    rv10 = df_all["rv_10s"].to_numpy().astype(np.float32)
    rv30 = df_all["rv_30s"].to_numpy().astype(np.float32)
    rv120 = df_all["rv_120s"].to_numpy().astype(np.float32)
    accel = df_all["accel_10s"].to_numpy().astype(np.float32)
    spread_total = df_all["spread_total"].to_numpy().astype(np.float32)
    obi_rm = df_all["obi_rm"].to_numpy().astype(np.float32)
    range60 = df_all["range60"].to_numpy().astype(np.float32)
    rich_rm = df_all["rich_rm"].to_numpy().astype(np.float32)
    flicker = df_all["flicker_30s"].to_numpy().astype(np.int8) if "flicker_30s" in df_all.columns else np.zeros(df_all.height, dtype=np.int8)

    depth_total_5 = (
        df_all["ce_bid_depth_5"].to_numpy().astype(np.float32)
        + df_all["ce_ask_depth_5"].to_numpy().astype(np.float32)
        + df_all["pe_bid_depth_5"].to_numpy().astype(np.float32)
        + df_all["pe_ask_depth_5"].to_numpy().astype(np.float32)
    )

    observed = (df_all["ce_observed"].to_numpy().astype(np.int8) == 1) & (df_all["pe_observed"].to_numpy().astype(np.int8) == 1)
    in_burst = df_all["in_burst"].to_numpy().astype(np.int8) == 1

    compression = (rv120 > 0) & (rv10 < rv30) & (rv30 < rv120)
    time_ok = (tod_s >= start_s) & (tod_s <= end_s)

    candidate = time_ok & (~in_burst) & observed & compression & np.isfinite(obi_rm) & (obi_rm <= float(args.obi_max))
    if args.use_flicker_filter and "flicker_30s" in df_all.columns:
        candidate &= flicker == 0

    # Target numeric label
    y_raw = df_all[f"y_straddle_max_increase_{h}s"].to_numpy().astype(np.float32)
    straddle_change = df_all[f"y_straddle_change_{h}s"].to_numpy().astype(np.float32)
    spot_range = df_all[f"y_spot_range_{h}s"].to_numpy().astype(np.float32)

    day_col = df_all["day"].to_list()
    is_train = np.array([d in set(split.train_days) for d in day_col], dtype=bool)
    is_test = np.array([d in set(split.test_days) for d in day_col], dtype=bool)

    # Compute event threshold on train candidates only.
    y_train_vals = y_raw[candidate & is_train & np.isfinite(y_raw)]
    if y_train_vals.size < 5_000:
        raise SystemExit(f"Too few candidate train rows ({y_train_vals.size}). Try relaxing filters.")
    q = float(args.event_quantile)
    q = min(max(q, 0.50), 0.999)
    event_thr = float(np.quantile(y_train_vals, q))

    # Build final train/test masks
    train_mask = candidate & is_train & np.isfinite(y_raw)
    test_mask = candidate & is_test & np.isfinite(y_raw)

    def _downsample(mask: np.ndarray, cap: int, seed: int) -> np.ndarray:
        if cap <= 0:
            return mask
        idx = np.flatnonzero(mask)
        if idx.size <= cap:
            return mask
        rng = np.random.default_rng(seed)
        keep = rng.choice(idx, size=cap, replace=False)
        out = np.zeros_like(mask, dtype=bool)
        out[keep] = True
        return out

    train_mask = _downsample(train_mask, int(args.max_train_rows), int(args.random_state) + 1)
    test_mask = _downsample(test_mask, int(args.max_test_rows), int(args.random_state) + 2)

    # Feature matrix
    feature_names = [
        "tod_s",
        "dte_days",
        "spot_price",
        "straddle_mid",
        "rv_10s",
        "rv_30s",
        "rv_120s",
        "accel_10s",
        "obi_rm",
        "range60",
        "spread_total",
        "rich_rm",
        "depth_total_5",
        "ce_pull_rate_30s",
        "ce_replenish_rate_30s",
        "pe_pull_rate_30s",
        "pe_replenish_rate_30s",
    ]

    def _col(name: str) -> np.ndarray:
        if name == "tod_s":
            return tod_s
        if name == "dte_days":
            return df_all["dte_days"].to_numpy().astype(np.float32) if "dte_days" in df_all.columns else np.full(df_all.height, np.nan, dtype=np.float32)
        if name == "spot_price":
            return spot
        if name == "straddle_mid":
            return df_all["straddle_mid"].to_numpy().astype(np.float32) if "straddle_mid" in df_all.columns else np.full(df_all.height, np.nan, dtype=np.float32)
        if name == "rv_10s":
            return rv10
        if name == "rv_30s":
            return rv30
        if name == "rv_120s":
            return rv120
        if name == "accel_10s":
            return accel
        if name == "obi_rm":
            return obi_rm
        if name == "range60":
            return range60
        if name == "spread_total":
            return spread_total
        if name == "rich_rm":
            return rich_rm
        if name == "depth_total_5":
            return depth_total_5
        if name in df_all.columns:
            return df_all[name].to_numpy().astype(np.float32)
        return np.full(df_all.height, np.nan, dtype=np.float32)

    X = np.column_stack([_col(n) for n in feature_names]).astype(np.float32)
    y = (y_raw >= event_thr).astype(np.int8)

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    y_raw_test = y_raw[test_mask]
    straddle_change_test = straddle_change[test_mask]
    spot_range_test = spot_range[test_mask]

    model = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=3,
                    max_leaf_nodes=31,
                    learning_rate=0.06,
                    max_iter=250,
                    random_state=int(args.random_state),
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, p_test))
    ap = float(average_precision_score(y_test, p_test))
    brier = float(brier_score_loss(y_test, p_test))

    # Risk-reduction curves on test set.
    base_p95 = float(np.quantile(y_raw_test, 0.95))
    base_mean = float(np.mean(y_raw_test))
    base_event_rate = float(np.mean(y_test))
    base_decay_mean = float(np.mean(-straddle_change_test))  # positive = decay for seller

    curves = []
    for keep_frac in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]:
        thr = float(np.quantile(p_test, keep_frac))
        keep = p_test <= thr
        if keep.sum() < 200:
            continue
        curves.append(
            {
                "keep_frac": keep_frac,
                "p_cut": thr,
                "kept": int(keep.sum()),
                "event_rate": float(np.mean(y_test[keep])),
                "p95_max_increase": float(np.quantile(y_raw_test[keep], 0.95)),
                "mean_max_increase": float(np.mean(y_raw_test[keep])),
                "mean_short_pnl": float(np.mean(-straddle_change_test[keep])),
                "p95_spot_range": float(np.quantile(spot_range_test[keep], 0.95)),
            }
        )

    # Permutation importance (small sample for speed)
    imp = {}
    try:
        cap = min(50_000, X_test.shape[0])
        rng = np.random.default_rng(int(args.random_state))
        idx = rng.choice(np.arange(X_test.shape[0]), size=cap, replace=False) if X_test.shape[0] > cap else np.arange(X_test.shape[0])
        pi = permutation_importance(model, X_test[idx], y_test[idx], n_repeats=5, random_state=int(args.random_state), scoring="average_precision")
        order = np.argsort(-pi.importances_mean)
        imp = {
            "scoring": "average_precision",
            "top": [
                {"feature": feature_names[i], "importance_mean": float(pi.importances_mean[i]), "importance_std": float(pi.importances_std[i])}
                for i in order[:15]
            ],
        }
    except Exception as e:
        imp = {"error": str(e)}

    metrics = {
        "generated_at": datetime.now().isoformat(),
        "underlying": underlying,
        "horizon_s": h,
        "train_days": split.train_days,
        "test_days": split.test_days,
        "candidate_rows_train": int(train_mask.sum()),
        "candidate_rows_test": int(test_mask.sum()),
        "event_quantile": q,
        "event_threshold": event_thr,
        "base_event_rate": base_event_rate,
        "roc_auc": auc,
        "avg_precision": ap,
        "brier": brier,
        "baseline": {
            "p95_max_increase": base_p95,
            "mean_max_increase": base_mean,
            "mean_short_pnl": base_decay_mean,
        },
        "risk_curves": curves,
        "permutation_importance": imp,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / f"adverse_selection_model_metrics_{underlying}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))

    # Markdown report
    lines = []
    lines.append(f"# Adverse Selection Model Report — {underlying}\n")
    lines.append(f"Generated at: `{metrics['generated_at']}`\n")
    lines.append("## Setup\n")
    lines.append(f"- Horizon: `{h}s`\n")
    lines.append(f"- Train days: `{len(split.train_days)}` ({split.train_days[0]}..{split.train_days[-1]})\n")
    lines.append(f"- Test days: `{len(split.test_days)}` ({split.test_days[0]}..{split.test_days[-1]})\n")
    lines.append(f"- Candidate filter: time {args.start_time}..{args.end_time}, not-burst, observed, compression, OBI_rm<= {args.obi_max}" + (", no-flicker" if args.use_flicker_filter else "") + "\n")
    lines.append(f"- Train candidates: `{metrics['candidate_rows_train']:,}` | Test candidates: `{metrics['candidate_rows_test']:,}`\n")
    lines.append(f"- Adverse event threshold (train q{int(q*100)}): `y_straddle_max_increase_{h}s >= {event_thr:.4f}`\n")
    lines.append("\n## Test metrics\n")
    lines.append(f"- ROC AUC: `{auc:.4f}`\n")
    lines.append(f"- Avg precision (PR AUC): `{ap:.4f}`\n")
    lines.append(f"- Brier: `{brier:.5f}`\n")
    lines.append("\n## Baseline (test candidates)\n")
    lines.append(f"- Event rate: `{base_event_rate:.3%}`\n")
    lines.append(f"- P95 max straddle increase: `{base_p95:.4f}`\n")
    lines.append(f"- Mean max straddle increase: `{base_mean:.4f}`\n")
    lines.append(f"- Mean short straddle PnL proxy (=-mean straddle_change): `{base_decay_mean:.4f}`\n")

    lines.append("\n## Risk reduction (test)\n")
    if curves:
        cols = ["keep_frac", "p_cut", "kept", "event_rate", "p95_max_increase", "mean_short_pnl", "p95_spot_range"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for r in curves:
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    else:
        lines.append("- (Not enough test samples to compute curves)\n")

    lines.append("\n## Top features (permutation importance)\n")
    if "top" in imp:
        cols = ["feature", "importance_mean", "importance_std"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for r in imp["top"]:
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    else:
        lines.append(f"- (importance failed) `{imp.get('error','unknown')}`\n")

    report_path = args.out_dir / f"adverse_selection_model_report_{underlying}.md"
    report_path.write_text("\n".join(lines) + "\n")

    print(f"✓ Wrote {report_path}")
    print(f"✓ Wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
