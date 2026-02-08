#!/usr/bin/env python3
"""
Batch process all dates for market truth extraction
"""
import subprocess
import sys
from pathlib import Path

DATA_PATH = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED")

# Get all date directories
dates = sorted([d.name for d in DATA_PATH.iterdir() if d.is_dir() and d.name.startswith('20')])

print(f"Found {len(dates)} dates to process")
print(f"Dates: {dates[0]} to {dates[-1]}")
print()

success = 0
failed = 0

for i, date in enumerate(dates):
    print(f"[{i+1}/{len(dates)}] Processing {date}...", end=" ", flush=True)
    
    result = subprocess.run(
        [sys.executable, "extract_market_truths.py", "--date", date, "--underlying", "BANKNIFTY", "--save"],
        capture_output=True,
        text=True
    )
    
    if result.returncode == 0:
        # Extract burst count from output
        for line in result.stdout.split('\n'):
            if 'Detected' in line and 'burst' in line:
                print(line.strip().replace('   💥 ', ''))
                break
        success += 1
    else:
        print(f"FAILED: {result.stderr[:100]}")
        failed += 1

print()
print(f"=" * 50)
print(f"Completed: {success} succeeded, {failed} failed")
