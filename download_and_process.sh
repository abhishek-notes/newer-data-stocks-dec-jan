#!/bin/bash
#
# DOWNLOAD AND PROCESS MISSING OPTIONS DATA
# ==========================================
#
# This script downloads and processes missing BANKNIFTY and NIFTY data
# from gdrive and processes it into parquet format.
#
# Run with: nohup ./download_and_process.sh > download_log.txt 2>&1 &
#

set -e

cd /Users/abhishek/workspace/nfo/newer\ data\ stocks

# Directories
GDRIVE_BASE="gdrive_b:Stocks Data Backup - Rajesh and Abhishek/Rajesh"
RAW_DIR="data/raw_downloads"
PROCESSED_DIR="data/options_date_packed_FULL_v3_SPOT_ENRICHED"

mkdir -p "$RAW_DIR"

echo "============================================"
echo "Starting download and process at $(date)"
echo "============================================"

# Folders to download (missing data)
FOLDERS=(
    "2025/till_15December2025"
    "2025/till_30December2025"
    "2026/till_14January2026"
)

# Download each folder
for folder in "${FOLDERS[@]}"; do
    echo ""
    echo ">>> Downloading: $folder"
    local_folder="$RAW_DIR/$(basename $folder)"
    mkdir -p "$local_folder"
    
    # Download BANKNIFTY
    echo "  - Downloading BANKNIFTY..."
    rclone copy "$GDRIVE_BASE/$folder/" "$local_folder/" \
        --include "*bankopt*.gz" \
        --progress \
        --transfers 4 \
        || echo "  Warning: BANKNIFTY download issue for $folder"
    
    # Download NIFTY
    echo "  - Downloading NIFTY..."
    rclone copy "$GDRIVE_BASE/$folder/" "$local_folder/" \
        --include "*niftyopt*.gz" \
        --progress \
        --transfers 4 \
        || echo "  Warning: NIFTY download issue for $folder"
    
    echo "  Downloaded to: $local_folder"
    ls -lh "$local_folder/"
done

echo ""
echo "============================================"
echo "Download complete at $(date)"
echo "============================================"
echo ""

# Process each downloaded folder
echo "Starting SQL to Parquet processing..."

for folder in "${FOLDERS[@]}"; do
    local_folder="$RAW_DIR/$(basename $folder)"
    
    # Process BANKNIFTY
    for sql_file in "$local_folder"/*bankopt*.gz; do
        if [ -f "$sql_file" ]; then
            echo ""
            echo ">>> Processing BANKNIFTY: $sql_file"
            python3 scripts/sql_extraction/extract_sql_fast.py \
                "$sql_file" \
                "$PROCESSED_DIR" \
                --symbol BANKNIFTY \
                --verbose \
                || echo "  Error processing $sql_file"
        fi
    done
    
    # Process NIFTY
    for sql_file in "$local_folder"/*niftyopt*.gz; do
        if [ -f "$sql_file" ]; then
            echo ""
            echo ">>> Processing NIFTY: $sql_file"
            python3 scripts/sql_extraction/extract_sql_fast.py \
                "$sql_file" \
                "$PROCESSED_DIR" \
                --symbol NIFTY \
                --verbose \
                || echo "  Error processing $sql_file"
        fi
    done
done

echo ""
echo "============================================"
echo "Processing complete at $(date)"
echo "============================================"

# Count processed dates
echo ""
echo "Summary of processed data:"
echo "BANKNIFTY dates: $(ls -d $PROCESSED_DIR/*/BANKNIFTY 2>/dev/null | wc -l)"
echo "NIFTY dates: $(ls -d $PROCESSED_DIR/*/NIFTY 2>/dev/null | wc -l)"
echo ""
echo "Latest dates:"
ls -d $PROCESSED_DIR/2025-12* $PROCESSED_DIR/2026-* 2>/dev/null | tail -20 || echo "No new dates found"

echo ""
echo "============================================"
echo "All done at $(date)"
echo "============================================"
