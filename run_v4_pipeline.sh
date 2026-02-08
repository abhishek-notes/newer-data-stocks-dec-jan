#!/bin/bash
# Run Unified Pipeline v4 on missing BANKNIFTY data

PYTHON="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
SCRIPT="scripts/data_processing/unified_pipeline_v4.py"
OUTPUT_DIR="data/options_date_packed_FULL_v3_SPOT_ENRICHED"
SPOT_DIR="data/spot_data"

echo "============================================"
echo "Starting Unified Pipeline v4 (BANKNIFTY Repair)"
echo "============================================"

# List of folders to process
FOLDERS=(
    "till_15December2025"
    "till_30December2025"
    "till_14January2026"
)

# Base raw dir
RAW_BASE="data/raw_downloads"

for folder in "${FOLDERS[@]}"; do
    echo ""
    echo ">>> Processing folder: $folder"
    
    bn_sql="$RAW_BASE/$folder/Copy of das_bankopt_mod.sql.gz"
    
    if [ -f "$bn_sql" ]; then
        echo "Found: $bn_sql"
        # Run pipeline just for BANKNIFTY file
        $PYTHON "$SCRIPT" \
            --banknifty-file "$bn_sql" \
            --output-dir "$OUTPUT_DIR" \
            --spot-dir "$SPOT_DIR"
    else
        echo "WARNING: File not found: $bn_sql"
    fi
done

echo ""
echo "============================================"
echo "Pipeline Execution Complete"
echo "============================================"
