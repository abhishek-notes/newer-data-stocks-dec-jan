#!/bin/bash
#
# FULL DATA PROCESSING PIPELINE
# =============================
#
# This script processes downloaded SQL.gz files through the complete pipeline:
# 1. Extract spot data from NSE files
# 2. Process BANKNIFTY options data
# 3. Process NIFTY options data  
# 4. All outputs are date-organized and spot-enriched
#
# Run with: nohup ./run_full_pipeline.sh > pipeline_log.txt 2>&1 &
#

set -e
cd /Users/abhishek/workspace/nfo/newer\ data\ stocks

PYTHON="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
SCRIPTS_DIR="scripts"
RAW_DIR="data/raw_downloads"
OUTPUT_DIR="data/options_date_packed_FULL_v3_SPOT_ENRICHED"
SPOT_DIR="data/spot_data"
CALENDAR="config/expiry_calendar.csv"

echo "============================================"
echo "FULL DATA PROCESSING PIPELINE"
echo "Started: $(date)"
echo "============================================"
echo ""

# Folders to process
FOLDERS=(
    "till_15December2025"
    "till_30December2025"
    "till_14January2026"
)

# ===========================================
# STEP 1: Extract spot data from NSE files
# ===========================================
echo ">>> STEP 1: Extracting spot data from NSE files"
echo "============================================"

for folder in "${FOLDERS[@]}"; do
    nse_file="$RAW_DIR/$folder/Copy of das_nse_mod.sql.gz"
    spot_out="$SPOT_DIR/$folder"
    
    if [ -f "$nse_file" ]; then
        echo ""
        echo "Processing: $nse_file"
        mkdir -p "$spot_out"
        
        $PYTHON $SCRIPTS_DIR/spot_extraction/extract_spot_indices.py \
            "$nse_file" \
            --output "$spot_out" \
            && echo "  SUCCESS" \
            || echo "  FAILED (non-fatal)"
    else
        echo "SKIP (not found): $nse_file"
    fi
done

echo ""
echo "Spot extraction complete"
echo ""

# ===========================================
# STEP 2: Consolidate new spot data
# ===========================================
echo ">>> STEP 2: Consolidating spot data"
echo "============================================"

$PYTHON -c "
import polars as pl
from pathlib import Path

spot_dir = Path('$SPOT_DIR')

# Load existing consolidated spot
try:
    bn_all = pl.read_parquet(spot_dir / 'BANKNIFTY_all.parquet')
    nf_all = pl.read_parquet(spot_dir / 'NIFTY_all.parquet')
    print(f'Loaded existing: BN={len(bn_all)}, NF={len(nf_all)}')
except:
    bn_all = None
    nf_all = None
    print('No existing consolidated spot found')

# Find new spot files
new_bn = []
new_nf = []

for folder in ['till_15December2025', 'till_30December2025', 'till_14January2026']:
    bn_file = spot_dir / folder / 'banknifty_spot.parquet'
    nf_file = spot_dir / folder / 'nifty_spot.parquet'
    
    if bn_file.exists():
        new_bn.append(pl.read_parquet(bn_file))
        print(f'  Found: {bn_file}')
    if nf_file.exists():
        new_nf.append(pl.read_parquet(nf_file))
        print(f'  Found: {nf_file}')

# Merge new spot data
if new_bn:
    combined_bn = pl.concat([bn_all] + new_bn if bn_all is not None else new_bn)
    combined_bn = combined_bn.unique(['timestamp']).sort('timestamp')
    combined_bn.write_parquet(spot_dir / 'BANKNIFTY_all.parquet', compression='zstd')
    print(f'Written BANKNIFTY_all.parquet: {len(combined_bn)} rows')
    print(f'  Range: {combined_bn[\"timestamp\"].min()} to {combined_bn[\"timestamp\"].max()}')

if new_nf:
    combined_nf = pl.concat([nf_all] + new_nf if nf_all is not None else new_nf)
    combined_nf = combined_nf.unique(['timestamp']).sort('timestamp')
    combined_nf.write_parquet(spot_dir / 'NIFTY_all.parquet', compression='zstd')
    print(f'Written NIFTY_all.parquet: {len(combined_nf)} rows')
    print(f'  Range: {combined_nf[\"timestamp\"].min()} to {combined_nf[\"timestamp\"].max()}')
"

echo ""
echo "Spot consolidation complete"
echo ""

# ===========================================
# STEP 3: Process BANKNIFTY options
# ===========================================
echo ">>> STEP 3: Processing BANKNIFTY options"
echo "============================================"

for folder in "${FOLDERS[@]}"; do
    sqlfile="$RAW_DIR/$folder/Copy of das_bankopt_mod.sql.gz"
    
    if [ -f "$sqlfile" ]; then
        echo ""
        echo "Processing: $sqlfile"
        
        $PYTHON $SCRIPTS_DIR/sql_extraction/process_new_data.py \
            --input-dir "$RAW_DIR/$folder" \
            --output-dir "$OUTPUT_DIR" \
            --calendar "$CALENDAR" \
            --step all \
            --symbol BANKNIFTY \
            && echo "  SUCCESS" \
            || echo "  FAILED"
    else
        echo "SKIP (not found): $sqlfile"
    fi
done

echo ""
echo "BANKNIFTY processing complete"
echo ""

# ===========================================
# STEP 4: Process NIFTY options
# ===========================================
echo ">>> STEP 4: Processing NIFTY options"
echo "============================================"

for folder in "${FOLDERS[@]}"; do
    sqlfile="$RAW_DIR/$folder/Copy of das_niftyopt_mod.sql.gz"
    
    if [ -f "$sqlfile" ]; then
        echo ""
        echo "Processing: $sqlfile"
        
        $PYTHON $SCRIPTS_DIR/sql_extraction/process_new_data.py \
            --input-dir "$RAW_DIR/$folder" \
            --output-dir "$OUTPUT_DIR" \
            --calendar "$CALENDAR" \
            --step all \
            --symbol NIFTY \
            && echo "  SUCCESS" \
            || echo "  FAILED"
    else
        echo "SKIP (not found): $sqlfile"
    fi
done

echo ""
echo "NIFTY processing complete"
echo ""

# ===========================================
# SUMMARY
# ===========================================
echo "============================================"
echo "PIPELINE COMPLETE"
echo "Finished: $(date)"
echo "============================================"
echo ""
echo "Data summary:"
echo "  BANKNIFTY dates: $(ls -d $OUTPUT_DIR/*/BANKNIFTY 2>/dev/null | wc -l)"
echo "  NIFTY dates: $(ls -d $OUTPUT_DIR/*/NIFTY 2>/dev/null | wc -l)"
echo ""
echo "Latest dates:"
ls -d $OUTPUT_DIR/2025-12-* $OUTPUT_DIR/2026-* 2>/dev/null | tail -20 || echo "No new dates"
echo ""
echo "DONE!"
