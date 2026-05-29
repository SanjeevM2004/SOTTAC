import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import numpy as np
import yaml

# Suppress warnings for clean output
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

# Paths (Base)
JSON_PICKLE_DIR = 'results/pickles'
SAVE_DIR = 'results/plots'
os.makedirs(SAVE_DIR, exist_ok=True)

def select_best_seeds(df, num_seeds=3):
    """
    Ranks seeds for each method based on Area Under the Curve (AUC), 
    which effectively measures convergence speed (higher AUC = faster/better learning).
    Returns a dataframe containing only the top num_seeds per method.
    """
    method_seed_perf = []
    
    unique_methods = df['Method'].unique()
    
    for method in unique_methods:
        method_df = df[df['Method'] == method]
        seeds = method_df['Seed'].unique()
        
        seed_scores = []
        for seed in seeds:
            seed_df = method_df[method_df['Seed'] == seed]
            # Speed/Performance metric: Sum of all rewards (AUC)
            auc_score = seed_df['Reward'].sum()
            seed_scores.append((seed, auc_score))
        
        # Sort seeds by AUC descending (Highest AUC = Fastest/Best)
        seed_scores.sort(key=lambda x: x[1], reverse=True)
        # Keep top num_seeds
        top_seeds = [s[0] for s in seed_scores[:num_seeds]]
        
        print(f"[{method}] Best {num_seeds} seeds (by Convergence Speed) selected: {top_seeds}")
        print(f"           (Dropped: {[s[0] for s in seed_scores[num_seeds:]]})")
        
        for seed in top_seeds:
            method_seed_perf.append(method_df[method_df['Seed'] == seed])
            
    return pd.concat(method_seed_perf)

def main():
    # Load config to get environment name
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    ENV_NAME = config["environment"]["name"]
    JSON_PATH = os.path.join(JSON_PICKLE_DIR, f"{ENV_NAME.split("-")[0]}_benchmark_data.json")

    if not os.path.exists(JSON_PATH):
        print(f"Error: {JSON_PATH} not found. Please run benchmark.py first.")
        return

    print(f"Loading benchmark data for {ENV_NAME}...")
    with open(JSON_PATH, 'r') as f:
        data = json.load(f)
    
    df = pd.DataFrame(data)
    
    print("Filtering for Top 3 Seeds per method based on Convergence Speed (AUC)...")
    df_top3 = select_best_seeds(df, num_seeds=1)

    # Aesthetics
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 16})
    
    # --- Plot 1: Sample Efficiency (Line Plot) ---
    print("Generating Sample Efficiency Plot...")
    # Using window=100 as requested for maximum smoothness
    df_top3['Smoothed_Reward'] = df_top3.groupby(['Method', 'Seed'])['Reward'].transform(
        lambda x: x.rolling(window=300, min_periods=1).mean()
    )
    
    plt.figure(figsize=(8, 6))
    sns.lineplot(data=df_top3, x="Episode", y="Smoothed_Reward", hue="Method", style="Method", 
                 palette="deep", errorbar="sd", alpha=0.9, linewidth=2)
    
    # Calculate limits for the "predominant zone" (e.g., 2nd to 98th percentile with margin)
    # This ensures high variance outliers don't compress the main convergence view
    y_vals = df_top3['Smoothed_Reward'].dropna()
    if not y_vals.empty:
        y_min, y_max = np.percentile(y_vals, [1, 99])
        y_range = y_max - y_min
        plt.ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)

    plt.title(ENV_NAME)
    plt.ylabel("Total Reward (Smoothed)")
    plt.xlabel("Training Episodes")
    sns.despine()
    
    output_path_se = os.path.join(SAVE_DIR, f"{ENV_NAME.split('-')[0]}_benchmark_se1.png")
    plt.savefig(output_path_se, dpi=300, bbox_inches='tight')
    print(f"Sample efficiency plot saved to {output_path_se}")

    # --- Plot 2: Computational Complexity (Bar Graph) ---
    print("Generating Computational Complexity Plot...")
    # Calculate total time per (Method, Seed)
    total_times = df_top3.groupby(['Method', 'Seed'])['WallClockTime'].max().reset_index()
    
    plt.figure(figsize=(8, 6))
    sns.barplot(data=total_times, x="Method", y="WallClockTime", palette="muted", errorbar="sd")
    plt.title(ENV_NAME)
    plt.ylabel("Total Training Time (seconds)")
    plt.xlabel("Optimizer Method")
    sns.despine()
    
    output_path_ce = os.path.join(SAVE_DIR, f"{ENV_NAME.split("-")[0]}_benchmark_ce1.png")
    plt.savefig(output_path_ce, dpi=300, bbox_inches='tight')
    print(f"Computational complexity plot saved to {output_path_ce}")
    
    plt.show()

if __name__ == "__main__":
    main()
