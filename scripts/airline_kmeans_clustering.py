from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def prepare_matrix(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path).dropna().copy()
    df["Operating Airline"] = df["Operating Airline"].astype(str).str.strip()
    df["Activity Period"] = pd.to_datetime(df["Activity Period"].astype(str), format="%Y%m")
    df["Year"] = df["Activity Period"].dt.year
    df["Month"] = df["Activity Period"].dt.month

    pivot = (
        df.groupby(["Operating Airline", "Year"])["Passenger Count"]
        .sum()
        .unstack(fill_value=0)
    )
    return pivot


def run_clustering(matrix: pd.DataFrame, n_clusters: int, out_dir: Path) -> None:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(matrix)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(x_scaled)

    result = matrix.copy()
    result["cluster"] = labels
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "airline_clusters.csv")

    inertia = []
    k_values = range(1, min(11, len(matrix) + 1))
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(x_scaled)
        inertia.append(km.inertia_)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    ax.plot(list(k_values), inertia, marker="o")
    ax.set_title("Elbow Plot for KMeans")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / "elbow_plot.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="KMeans clustering for airlines on yearly passenger profile.")
    parser.add_argument("--data", default="data/raw/air_traffic_data.csv", help="Path to source CSV.")
    parser.add_argument("--clusters", type=int, default=4, help="Number of clusters.")
    parser.add_argument("--out-dir", default="outputs/figures", help="Directory to save outputs.")
    args = parser.parse_args()

    matrix = prepare_matrix(Path(args.data))
    run_clustering(matrix, args.clusters, Path(args.out_dir))
    print(f"Clustering complete. Results saved in '{args.out_dir}'.")


if __name__ == "__main__":
    main()

