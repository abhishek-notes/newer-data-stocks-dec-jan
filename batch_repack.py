#!/usr/bin/env python3
"""
Batch repack raw options to date-organized format with spot enrichment.
Processes files one at a time to avoid memory exhaustion.
"""

import sys
import polars as pl
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# Configs
RAW_DIR = Path("data/options_date_packed_FULL_v3_SPOT_ENRICHED/raw_options")
OUT_DIR = Path("data/options_date_packed_FULL_v3_SPOT_ENRICHED")
SPOT_DIR = Path("data/spot_data")

def load_spot_data(underlying: str) -> pl.DataFrame:
    """Load and resample spot data."""
    spot_file = SPOT_DIR / f"{underlying}_all.parquet"
    if not spot_file.exists():
        print(f"WARNING: No spot file for {underlying}")
        return None
    
    spot = pl.read_parquet(spot_file).select(['timestamp', 'price']).rename({'price': 'spot_price'})
    
    # Resample to 1-second intervals
    spot = spot.group_by_dynamic('timestamp', every='1s', start_by='datapoint', closed='left', label='left').agg([
        pl.col('spot_price').last()
    ])
    
    # Remove timezone and forward fill
    spot = spot.with_columns([
        pl.col('spot_price').fill_null(strategy='forward', limit=10),
        pl.col('timestamp').dt.replace_time_zone(None)
    ]).sort('timestamp')
    
    return spot

def process_file(file_path: Path, underlying: str, spot: pl.DataFrame, out_dir: Path) -> dict:
    """Process a single raw parquet file and add to date-based output."""
    stats = {"rows": 0, "dates": set(), "errors": []}
    
    try:
        df = pl.read_parquet(file_path)
        if "timestamp" not in df.columns:
            stats["errors"].append(f"No timestamp in {file_path}")
            return stats
        
        stats["rows"] = len(df)
        
        # Add date column
        df = df.with_columns([
            pl.col("timestamp").dt.date().alias("date")
        ])
        
        # Add spot enrichment if available
        if spot is not None:
            df = df.sort("timestamp")
            df = df.join_asof(spot, on="timestamp", strategy="nearest", tolerance="1s")
            
            # Compute derived fields
            df = df.with_columns([
                (pl.col('strike').cast(pl.Float64) - pl.col('spot_price')).alias('distance_from_spot').cast(pl.Float32),
                (((pl.col('strike').cast(pl.Float64) - pl.col('spot_price')) / pl.col('spot_price')) * 100.0).alias('moneyness_pct').cast(pl.Float32),
                pl.when(pl.col('opt_type') == 'CE')
                    .then(pl.max_horizontal([pl.lit(0.0), pl.col('spot_price').cast(pl.Float64) - pl.col('strike').cast(pl.Float64)]))
                    .otherwise(pl.max_horizontal([pl.lit(0.0), pl.col('strike').cast(pl.Float64) - pl.col('spot_price').cast(pl.Float64)]))
                    .alias('intrinsic_value').cast(pl.Float32),
                pl.when((pl.col('bp0').is_not_null()) & (pl.col('sp0').is_not_null()))
                    .then((pl.col('bp0').cast(pl.Float64) + pl.col('sp0').cast(pl.Float64)) / 2.0)
                    .otherwise(pl.col('price').cast(pl.Float64))
                    .alias('mid_price').cast(pl.Float32),
                pl.col('spot_price').cast(pl.Float32)
            ])
            
            df = df.with_columns([
                (pl.col('price').cast(pl.Float64) - pl.col('intrinsic_value').cast(pl.Float64)).alias('time_value').cast(pl.Float32)
            ])
        
        # Write by date
        unique_dates = df["date"].unique().to_list()
        stats["dates"] = set(str(d) for d in unique_dates)
        
        for date_val in unique_dates:
            date_df = df.filter(pl.col("date") == date_val)
            date_str = str(date_val)
            
            output_path = out_dir / date_str / underlying
            output_path.mkdir(parents=True, exist_ok=True)
            
            file_out = output_path / f"part-{underlying.lower()}-0.parquet"
            
            # If file exists, append; otherwise create
            if file_out.exists():
                existing = pl.read_parquet(file_out)
                combined = pl.concat([existing, date_df.drop("date")], how="diagonal")
                combined = combined.unique(subset=["timestamp", "strike", "opt_type"])
                combined = combined.sort(["strike", "opt_type", "timestamp"])
                combined.write_parquet(file_out, compression="zstd")
            else:
                date_df.drop("date").sort(["strike", "opt_type", "timestamp"]).write_parquet(
                    file_out, compression="zstd"
                )
        
    except Exception as e:
        stats["errors"].append(str(e))
    
    return stats

def main():
    print("="*60)
    print("BATCH REPACK: Raw Options to Date-Organized Format")
    print("="*60)
    print(f"Input: {RAW_DIR}")
    print(f"Output: {OUT_DIR}")
    print()
    
    # Collect files by underlying
    files_by_underlying = defaultdict(list)
    for f in RAW_DIR.glob("*.parquet"):
        stem = f.stem.lower()
        if "banknifty" in stem:
            files_by_underlying["BANKNIFTY"].append(f)
        elif "nifty" in stem:
            files_by_underlying["NIFTY"].append(f)
    
    for underlying, files in files_by_underlying.items():
        print(f"\n{underlying}: {len(files)} files")
    
    # Process each underlying
    for underlying, files in files_by_underlying.items():
        print(f"\n>>> Processing {underlying}...")
        
        # Load spot data once
        print(f"  Loading spot data...")
        spot = load_spot_data(underlying)
        if spot is not None:
            print(f"  Loaded {len(spot):,} spot intervals")
        
        # Process files one at a time
        total_rows = 0
        all_dates = set()
        
        for i, f in enumerate(sorted(files)):
            stats = process_file(f, underlying, spot, OUT_DIR)
            total_rows += stats["rows"]
            all_dates.update(stats["dates"])
            
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(files)} files, {total_rows:,} rows, {len(all_dates)} dates")
        
        print(f"\n  {underlying} COMPLETE:")
        print(f"    Files: {len(files)}")
        print(f"    Rows: {total_rows:,}")
        print(f"    Dates: {len(all_dates)}")
        if all_dates:
            dates_sorted = sorted(all_dates)
            print(f"    Range: {dates_sorted[0]} to {dates_sorted[-1]}")
    
    print("\n" + "="*60)
    print("BATCH REPACK COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
