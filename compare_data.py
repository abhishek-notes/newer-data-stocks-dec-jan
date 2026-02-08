import polars as pl
import sys
from pathlib import Path

# Paths
OLD_FILE = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED/2025-12-01/BANKNIFTY/part-0.parquet")
NEW_FILE = Path("/Users/abhishek/workspace/nfo/newer data stocks/data/options_date_packed_FULL_v3_SPOT_ENRICHED/2025-12-02/BANKNIFTY/part-0.parquet")

def compare_files():
    print(f"Comparing:")
    print(f"  OLD: {OLD_FILE}")
    print(f"  NEW: {NEW_FILE}")
    
    if not OLD_FILE.exists() or not NEW_FILE.exists():
        print("ERROR: One or more files not found.")
        return

    df_old = pl.read_parquet(OLD_FILE)
    df_new = pl.read_parquet(NEW_FILE)
    
    # 1. Schema Comparison
    print("\n--- 1. Schema Comparison ---")
    cols_old = set(df_old.columns)
    cols_new = set(df_new.columns)
    
    if cols_old == cols_new:
        print("✅ Columns Match exactly.")
        print(f"   Columns: {sorted(list(cols_old))}")
    else:
        print("❌ Column Mismatch!")
        print(f"   Only in OLD: {cols_old - cols_new}")
        print(f"   Only in NEW: {cols_new - cols_old}")
        
    # 2. Data Structure Check
    print("\n--- 2. Data Content Check ---")
    print(f"  OLD Rows: {len(df_old):,}")
    print(f"  NEW Rows: {len(df_new):,}")
    
    # Check Spot Enrichment
    print("\n--- 3. Spot Enrichment Check ---")
    
    def check_spot(df, label):
        nulls = df['spot_price'].null_count()
        zeros = df.filter(pl.col('spot_price') == 0).height
        mean_spot = df['spot_price'].mean()
        print(f"  {label}:")
        print(f"    Null spot_price: {nulls}")
        print(f"    Zero spot_price: {zeros}")
        print(f"    Mean spot_price: {mean_spot:.2f}")
        if 'moneyness_pct' in df.columns:
             print(f"    Mean moneyness:  {df['moneyness_pct'].mean():.2f}")
    
    check_spot(df_old, "OLD (Dec 01)")
    check_spot(df_new, "NEW (Dec 02)")
    
    # Check Volume Delta
    print("\n--- 4. Vol Delta Check ---")
    print(f"  OLD Mean vol_delta: {df_old['vol_delta'].mean():.2f}")
    print(f"  NEW Mean vol_delta: {df_new['vol_delta'].mean():.2f}")

    # Check Opt Type distribution
    print("\n--- 5. Option Types ---")
    print(f"  OLD Puts/Calls: {df_old['opt_type'].value_counts()}")
    print(f"  NEW Puts/Calls: {df_new['opt_type'].value_counts()}")

if __name__ == "__main__":
    compare_files()
