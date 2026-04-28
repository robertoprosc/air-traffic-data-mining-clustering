from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def load_and_clean(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df = df.dropna().copy()
    df["Operating Airline"] = df["Operating Airline"].astype(str).str.strip()
    df["Activity Period"] = pd.to_datetime(df["Activity Period"].astype(str), format="%Y%m")
    df["Year"] = df["Activity Period"].dt.year
    df["Month"] = df["Activity Period"].dt.month
    return df


def plot_airline_series(df: pd.DataFrame, airline: str, out_dir: Path) -> None:
    pax = df[df["Operating Airline"] == airline].copy()
    ts = pax.groupby("Activity Period")["Passenger Count"].sum().to_frame()

    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_subplot(111)
    ts.plot(ax=ax, legend=False)
    ax.set_title(f"Passenger Count Over Time - {airline}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Passenger Count")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / "passenger_count_timeseries.png")
    plt.close(fig)

    decomposition = seasonal_decompose(ts, model="additive", period=12)
    dec_fig = decomposition.plot()
    dec_fig.set_size_inches(12, 8)
    dec_fig.tight_layout()
    dec_fig.savefig(out_dir / "seasonal_decomposition_additive.png")
    plt.close(dec_fig)

    ts_diff = ts.diff().dropna()
    fig2 = plt.figure(figsize=(12, 4))
    ax2 = fig2.add_subplot(111)
    ts_diff["Passenger Count"].plot(ax=ax2)
    ax2.set_title(f"First Difference - {airline}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Passenger Count Diff")
    ax2.grid(True)
    fig2.tight_layout()
    fig2.savefig(out_dir / "passenger_count_first_difference.png")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Air traffic exploratory time-series analysis.")
    parser.add_argument("--data", default="data/raw/air_traffic_data.csv", help="Path to air traffic CSV file.")
    parser.add_argument("--airline", default="United Airlines", help="Airline name to analyze.")
    parser.add_argument("--out-dir", default="outputs/figures", help="Output directory for plots.")
    args = parser.parse_args()

    df = load_and_clean(Path(args.data))
    plot_airline_series(df, args.airline, Path(args.out_dir))
    print(f"Analysis complete. Plots saved in '{args.out_dir}'.")


if __name__ == "__main__":
    main()

