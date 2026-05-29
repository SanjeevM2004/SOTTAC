import gymnasium as gym
import torch
import numpy as np
import pandas as pd
import time
import json
import os
import yaml
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
import matplotlib.pyplot as plt
import seaborn as sns
from ascent_optimizers.VGA import vga_optimizer
from ascent_optimizers.NGA import nga_optimizer
from ascent_optimizers.GN2 import gn2_optimizer
from ascent_optimizers.GN1 import gn1_optimizer

pd.set_option('mode.use_inf_as_na', False)

plt.ion()
sns.set_theme(style="whitegrid", context="paper")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.canvas.manager.set_window_title('Live Benchmark')

def update_live_plot(data_list, active_seed=None, active_method=None, env_name="Unknown"):
    if len(data_list) == 0: return
    df = pd.DataFrame(data_list)

    df['Reward'] = df.groupby(['Method', 'Seed'])['Reward'].transform(
        lambda x: x.rolling(window=10, min_periods=1).mean()
    )
    
    axes[0].clear()
    axes[1].clear()
    
    sns.lineplot(data=df, x="Episode", y="Reward", hue="Method", style="Method", ax=axes[0], palette="deep", errorbar="sd", ci="sd", alpha=0.9)
    if active_seed is not None and active_method is not None:
        active_df = df[(df["Seed"] == active_seed) & (df["Method"] == active_method)]
        if not active_df.empty:
            sns.lineplot(data=active_df, x="Episode", y="Reward", ax=axes[0], color="grey", alpha=0.6, legend=False)
    axes[0].set_title("Sample Efficiency (Mean ± 1 SD + Active Seed)")

    sns.lineplot(data=df, x="WallClockTime", y="Reward", hue="Method", style="Method", ax=axes[1], palette="deep", errorbar="sd", ci="sd", alpha=0.9)
    if active_seed is not None and active_method is not None:
        active_df = df[(df["Seed"] == active_seed) & (df["Method"] == active_method)]
        if not active_df.empty:
            sns.lineplot(data=active_df, x="WallClockTime", y="Reward", ax=axes[1], color="grey", alpha=0.6, legend=False)
    axes[1].set_title("Computational Efficiency (Mean ± 1 SD + Active Seed)")
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.01)
    os.makedirs("results/plots", exist_ok=True)
    plt.savefig(f"results/plots/{env_name}_benchmark_results.png", dpi=300)

SEEDS = [42, 100, 2026, 777, 1234]
OPTIMIZERS = {
    "Vanilla GA": vga_optimizer,
    "GN2": gn2_optimizer,
    "Natural GA": nga_optimizer,
    }

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

ENV_NAME = config["environment"]["name"]
episodes = config["training"]["episodes"]
gamma = config["training"]["gamma"]
os.makedirs("results/pickles", exist_ok=True)
JSON_PATH = f"results/pickles/{ENV_NAME.split("-")[0]}_benchmark_data.json"

benchmark_data = []
completed_runs = set()

if os.path.exists(JSON_PATH):
    try:
        with open(JSON_PATH, "r") as f:
            benchmark_data = json.load(f)
        for item in benchmark_data:
            if item["Episode"] == episodes - 1:
                completed_runs.add((item["Method"], item["Seed"]))
        print(f"Loaded existing data! Found {len(completed_runs)} completed (Method, Seed) pairs.")
    except Exception as e:
        print("Could not load existing JSON. Starting fresh.")
        benchmark_data = []

for method, optimizer_fn in OPTIMIZERS.items():
    print(f"\n{'='*40}\nStarting Benchmark for: {method}\n{'='*40}")
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    action_space_type = config["environment"]["action_space"]
    opt_params = config["optimizer"][action_space_type].get(method, config["optimizer"][action_space_type]["GN2"])
    for seed in SEEDS:
        if (method, seed) in completed_runs:
            print(f"  -> Skipping Seed: {seed} (Already completed)")
            continue   
        print(f"  -> Running Seed: {seed}")

        benchmark_data = [d for d in benchmark_data if not (d["Method"] == method and d["Seed"] == seed)]
        torch.manual_seed(seed)
        np.random.seed(seed)
        env = gym.make(config["environment"]["name"], max_episode_steps=config["environment"]["max_episode_steps"])
        state_dim = env.observation_space.shape[0]
        if config["environment"]["action_space"] == "discrete":
            action_dim = env.action_space.n
        else:
            action_dim = env.action_space.shape[0]

        model_type = config["training"]["model"]
        if model_type == "LinearSoftmax":
            from models.linear_softmax import LinearSoftmaxPolicy, select_action, compute_returns
            policy = LinearSoftmaxPolicy(state_dim, action_dim)
        elif model_type == "PolicyNetwork":
            from models.policy_network import PolicyNetwork, select_action, compute_returns
            policy = PolicyNetwork(state_dim, action_dim)
        elif model_type == "GaussianPolicyNetwork":
            from models.gaussian_policy_network import GaussianPolicyNetwork, select_action, compute_returns
            policy = GaussianPolicyNetwork(state_dim, action_dim)
        elif model_type == "LinearGaussian":
            from models.linear_gaussian import LinearGaussianPolicy, select_action, compute_returns
            policy = LinearGaussianPolicy(state_dim, action_dim)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        start_time = time.time()
        
        for episode in range(episodes):
            state, _ = env.reset(seed=seed if episode == 0 else None)
            log_probs = []
            rewards = []
            done = False
            while not done:
                action, log_prob = select_action(policy, state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                log_probs.append(log_prob)
                rewards.append(reward)
                state = next_state

            returns = compute_returns(rewards, gamma)
            returns = torch.tensor(returns, dtype=torch.float32)            
            total_reward = sum(rewards)

            elapsed_time = time.time() - start_time

            benchmark_data.append({
                "Method": method,
                "Seed": seed,
                "Episode": episode,
                "Reward": total_reward,
                "WallClockTime": elapsed_time
            })

            optimizer_fn(policy.parameters(), log_probs, returns, **opt_params)
            
            if episode % 20 == 0:
                print(f"     Ep {episode:4d} | Reward {total_reward:6.1f} | Elapsed {elapsed_time:6.2f}s")
                update_live_plot(benchmark_data, active_seed=seed, active_method=method, env_name=ENV_NAME.split("-")[0])

        with open(JSON_PATH, "w") as f:
            json.dump(benchmark_data, f, indent=4)

with open(JSON_PATH, "w") as f:
    json.dump(benchmark_data, f, indent=4)
    
print(f"\nBenchmarking complete! Results saved to {JSON_PATH} and results/plots/{ENV_NAME.split("-")[0]}_benchmark_results.png")
plt.ioff()
plt.show()
