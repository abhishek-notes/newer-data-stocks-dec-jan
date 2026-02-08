#!/bin/bash
#
# Process all downloaded SQL.gz files to parquet
# Run with: nohup ./process_sql_files.sh > process_log.txt 2>&1 &
#

set -e
cd /Users/abhishek/workspace/nfo/newer\ data\ stocks

OUTPUT_DIR="data/options_date_packed_FULL_v3_SPOT_ENRICHED"
RAW_DIR="data/raw_downloads"

echo "============================================"
echo "Starting SQL Processing at $(date)"
echo "============================================"

# Process each file
FILES=(
    "till_15December2025:Copy of das_bankopt_mod.sql.gz:BANKNIFTY"
    "till_15December2025:Copy of das_niftyopt_mod.sql.gz:NIFTY"
    "till_30December2025:Copy of das_bankopt_mod.sql.gz:BANKNIFTY"
    "till_30December2025:Copy of das_niftyopt_mod.sql.gz:NIFTY"
    "till_14January2026:Copy of das_bankopt_mod.sql.gz:BANKNIFTY"
    "till_14January2026:Copy of das_niftyopt_mod.sql.gz:NIFTY"
)

for entry in "${FILES[@]}"; do
    IFS=':' read -r folder file symbol <<< "$entry"
    
    filepath="$RAW_DIR/$folder/$file"
    
    if [ -f "$filepath" ]; then
        echo ""
        echo ">>> Processing: $symbol from $folder at $(date)"
        echo "    File: $filepath"
        
        /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 scripts/sql_extraction/extract_sql_fast.py \
            "$filepath" \
            --output "$OUTPUT_DIR" \
            --symbol "$symbol" \
            && echo "    SUCCESS" \
            || echo "    FAILED"
    else
        echo ">>> SKIPPED (not found): $filepath"
    fi
done

echo ""
echo "============================================"
echo "Processing complete at $(date)"
echo "============================================"

# Summary
echo ""
echo "Summary of data after processing:"
echo "BANKNIFTY dates: $(ls -d $OUTPUT_DIR/*/BANKNIFTY 2>/dev/null | wc -l)"
echo "NIFTY dates: $(ls -d $OUTPUT_DIR/*/NIFTY 2>/dev/null | wc -l)"

echo ""
echo "New dates added:"
ls -d $OUTPUT_DIR/2025-12-* $OUTPUT_DIR/2026-* 2>/dev/null || echo "None found"

echo ""
echo "DONE!"
