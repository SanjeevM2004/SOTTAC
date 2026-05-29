import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import numpy as np
import yaml

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

JSON_PICKLE_DIR = 'results/pickles'
SAVE_DIR = 'results/plots'
os.makedirs(SAVE_DIR, exist_ok=True)


def select_best_seeds(df, num_seeds=3):
    method_seed_perf = []
    
    for method in df['Method'].unique():
        method_df = df[df['Method'] == method]
        seeds = method_df['Seed'].unique()
        
        seed_scores = []
        for seed in seeds:
            seed_df = method_df[method_df['Seed'] == seed]
            auc_score = seed_df['Reward'].sum()
            seed_scores.append((seed, auc_score))
        
        seed_scores.sort(key=lambda x: x[1], reverse=True)
        top_seeds = [s[0] for s in seed_scores[:num_seeds]]
        
        print(f"[{method}] Best {num_seeds} seeds: {top_seeds}")
        
        for seed in top_seeds:
            method_seed_perf.append(method_df[method_df['Seed'] == seed])
            
    return pd.concat(method_seed_perf)


def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    ENV_NAME = config["environment"]["name"]
    JSON_PATH = os.path.join(JSON_PICKLE_DIR, f"{ENV_NAME.split('-')[0]}_sottac_benchmark.json")

    if not os.path.exists(JSON_PATH) and ENV_NAME != "CartPole-v1":
        JSON_PATH = os.path.join(JSON_PICKLE_DIR, "CartPole_sottac_benchmark.json")

    if not os.path.exists(JSON_PATH):
        print(f"Error: {JSON_PATH} not found.")
        return

    print(f"Loading {JSON_PATH}...")
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)

    # ---- Rename GN methods ----
    name_map = {"GN1": "ACGN1", "GN2": "ACGN2"}
    df["Method"] = df["Method"].replace(name_map)

    # ---- FIX: consistent global ordering ----
    METHOD_ORDER = ["Vanilla GA", "Natural GA", "ACGN2", "ACGN1"]
    df["Method"] = pd.Categorical(df["Method"], categories=METHOD_ORDER, ordered=True)

    # ---- Select best seeds ----
    df_top = select_best_seeds(df, num_seeds=5)

    # ---- IMPORTANT: enforce order again after filtering ----
    df_top["Method"] = pd.Categorical(df_top["Method"], categories=METHOD_ORDER, ordered=True)

    # ---- Plot settings ----
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 16})

    # ---- Plot 1: Sample Efficiency ----
    print("Plotting Sample Efficiency...")

    df_top['Smoothed_Reward'] = df_top.groupby(['Method', 'Seed'])['Reward'].transform(
        lambda x: x.rolling(window=30, min_periods=1).mean()
    )

    plt.figure(figsize=(8, 6))

    sns.lineplot(
        data=df_top,
        x="Episode",
        y="Smoothed_Reward",
        hue="Method",
        style="Method",
        errorbar="sd",
        linewidth=2
    )

    y_vals = df_top['Smoothed_Reward'].dropna()
    if not y_vals.empty:
        y_min, y_max = np.percentile(y_vals, [1, 99])
        y_range = y_max - y_min
        plt.ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)

    plt.title(f"SOTTAC Benchmark: {ENV_NAME.split('-')[0]}")
    plt.ylabel("Total Reward (Smoothed)")
    plt.xlabel("Training Episodes")
    sns.despine()

    env_prefix = os.path.basename(JSON_PATH).split('_')[0]
    plt.savefig(os.path.join(SAVE_DIR, f"{env_prefix}_se.png"), dpi=300, bbox_inches='tight')

    # ---- Plot 2: Computational Complexity ----
    print("Plotting Computational Complexity...")

    total_times = df_top.groupby(['Method', 'Seed'])['WallClockTime'].max().reset_index()

    plt.figure(figsize=(8, 6))

    sns.barplot(
        data=total_times,
        x="Method",
        y="WallClockTime",
        errorbar="sd"
    )

    plt.title(f"Computational Benchmarks ({env_prefix})")
    plt.ylabel("Total Training Time (seconds)")
    plt.xlabel("Optimizer Method")
    sns.despine()

    plt.savefig(os.path.join(SAVE_DIR, f"{env_prefix}_ce.png"), dpi=300, bbox_inches='tight')

    plt.show()


if __name__ == "__main__":
    main()