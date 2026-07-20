"""
build_hybrid_dataset.py

Turns raw StockX resale transactions into a (SKU, region) demand-forecasting
training set, then layers on synthetic pre-launch "hype" features
(waitlist signups, social buzz, marketing spend) that are correlated with,
but not identical to, real observed demand.

Usage:
    python build_hybrid_dataset.py --input data/raw/stockx_raw.csv \
                                    --output data/processed/training_data.csv
"""

import argparse
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Step 1: Load + aggregate real transactions into (product, region) rows
# ----------------------------------------------------------------------
def load_and_aggregate(input_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path)
 
    # Raw StockX columns have stray whitespace / inconsistent casing — clean them.
    df.columns = [c.strip() for c in df.columns]
    df["Brand"] = df["Brand"].astype(str).str.strip()
    df["Sneaker Name"] = df["Sneaker Name"].astype(str).str.strip()
    df["Buyer Region"] = df["Buyer Region"].astype(str).str.strip()
 
    # The real StockX file stores prices as currency strings, e.g. " $1,097 "
    # instead of 1097. pandas reads these as text, and text can't be averaged
    # (that's the "dtype 'str' does not support operation 'mean'" error).
    # Strip $ signs, commas, and whitespace, then convert to numeric.
    for price_col in ["Sale Price", "Retail Price"]:
        df[price_col] = (
            df[price_col]
            .astype(str)
            .str.replace(r"[\$,]", "", regex=True)
            .str.strip()
        )
        df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
 
    # Drop rows where price parsing failed entirely (couldn't be salvaged).
    df = df.dropna(subset=["Sale Price", "Retail Price"])
 
    # format="mixed" handles the real file's inconsistent date formats
    # (some rows use M/D/YYYY, others D/M/YYYY) without the dateutil warning/crash.
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed")
    df["Release Date"] = pd.to_datetime(df["Release Date"], format="mixed")
 
    # One row per sale -> collapse to one row per (product, region).
    # Transaction COUNT is our real-world demand proxy: more resale trades
    # in a region means more people wanted that pair there.
    agg = (
        df.groupby(["Sneaker Name", "Buyer Region"])
        .agg(
            units_demanded=("Sale Price", "count"),
            retail_price=("Retail Price", "mean"),
            avg_resale_price=("Sale Price", "mean"),
            release_date=("Release Date", "first"),
            brand=("Brand", "first"),
        )
        .reset_index()
        .rename(columns={"Sneaker Name": "sku_name", "Buyer Region": "region"})
    )
 
    return agg


# ----------------------------------------------------------------------
# Step 2: Derive real-data-based features
# ----------------------------------------------------------------------
def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Region market size proxy: total transactions ever seen in that region
    # across all products, i.e. how "big" that regional buyer base is.
    region_totals = df.groupby("region")["units_demanded"].transform("sum")
    df["region_market_size"] = region_totals

    # Category/tier from brand — collapse to the tiers your schema expects.
    df["product_category"] = "sneaker"
    df["brand_tier"] = np.where(
        df["brand"].str.contains("Off-White", case=False, na=False),
        "luxury",
        "premium",
    )

    df["launch_month"] = df["release_date"].dt.month
    df["is_weekend_launch"] = df["release_date"].dt.dayofweek >= 5

    # Past sell-through proxy: this SKU's demand share within its own region,
    # normalized 0-1 (stand-in for "how well similar past drops performed here").
    df["past_avg_sellthrough"] = (
        df["units_demanded"] / df.groupby("region")["units_demanded"].transform("max")
    ).clip(0, 1)

    return df


# ----------------------------------------------------------------------
# Step 3: Synthesize hype features correlated with (but noisier than) demand
# ----------------------------------------------------------------------
def add_synthetic_hype_features(
    df: pd.DataFrame,
    correlation_strength: float = 0.65,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates waitlist_signups, social_buzz_score, marketing_spend,
    days_of_prelaunch_promo as functions of real demand + noise.

    correlation_strength in [0, 1]: how much of the signal comes from real
    demand vs. random noise. 1.0 = feature is a deterministic function of
    demand (too easy / leaky). 0.0 = pure noise (useless feature).
    0.5-0.7 mimics a realistic imperfect leading indicator.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)

    # Normalize demand to 0-1 so it can be blended with noise on a common scale.
    demand_norm = (df["units_demanded"] - df["units_demanded"].min()) / (
        df["units_demanded"].max() - df["units_demanded"].min() + 1e-9
    )

    def noisy_signal(scale_max, noise_std=0.25):
        noise = rng.normal(0, noise_std, size=n)
        signal = correlation_strength * demand_norm + (1 - correlation_strength) * (
            rng.uniform(0, 1, size=n)
        )
        signal = np.clip(signal + noise, 0, 1)
        return signal * scale_max

    # Waitlist signups: scales with region market size too (bigger regions
    # produce bigger waitlists even for the same relative hype level).
    df["waitlist_signups"] = (
        noisy_signal(scale_max=3000) * (0.5 + 0.5 * df["region_market_size"] /
                                         df["region_market_size"].max())
    ).round().astype(int)

    df["social_buzz_score"] = noisy_signal(scale_max=100).round(1)

    df["marketing_spend"] = (
        noisy_signal(scale_max=50000) + df["retail_price"] * rng.uniform(2, 8, size=n)
    ).round(2)

    df["days_of_prelaunch_promo"] = (
        7 + noisy_signal(scale_max=21, noise_std=0.3)
    ).round().astype(int)

    return df


# ----------------------------------------------------------------------
# Step 4: Assign clean SKU codes and finalize column order
# ----------------------------------------------------------------------
def finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sku_map = {name: f"SNK-{i+100}" for i, name in enumerate(df["sku_name"].unique())}
    df["sku"] = df["sku_name"].map(sku_map)

    final_cols = [
        "sku",
        "region",
        "product_category",
        "retail_price",
        "brand_tier",
        "region_market_size",
        "past_avg_sellthrough",
        "waitlist_signups",
        "social_buzz_score",
        "marketing_spend",
        "days_of_prelaunch_promo",
        "launch_month",
        "is_weekend_launch",
        "units_demanded",
    ]
    return df[final_cols].sort_values(["sku", "region"]).reset_index(drop=True)


def __main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--correlation-strength", type=float, default=0.65)
    args = parser.parse_args()

    agg = load_and_aggregate(args.input)
    agg = add_derived_features(agg)
    agg = add_synthetic_hype_features(agg, correlation_strength=args.correlation_strength)
    final = finalize(agg)

    final.to_csv(args.output, index=False)
    print(f"Wrote {len(final)} rows to {args.output}")
    print(final.head())


if __name__ == "__main__":
    __main()