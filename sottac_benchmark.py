import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import time
import json
import os
import yaml
import warnings
import concurrent.futures
import multiprocessing
import queue as q

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

from ascent_optimizers.actor_optimizer import actor_optimizer
from ascent_optimizers.critic_optimizer import critic_optimizer
from models.actor import Actor, select_action
from models.critic import Critic

pd.set_option('mode.use_inf_as_na', False)

# ----------------------------------------------------
# Worker Function (Isolated from Main Process GUI)
# ----------------------------------------------------
def benchmark_worker(args):
    method, seed, config, queue = args
    device = torch.device("cpu")
    
    env_name = config["environment"]["name"]
    episodes = config["training"]["episodes"]
    gamma = config["training"]["gamma"]
    batch_size = config["training"].get("batch_size", 32)
    action_space_type = config["environment"]["action_space"]
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    env = gym.make(env_name, max_episode_steps=config["environment"]["max_episode_steps"])
    opt_params = config["optimizer"][action_space_type].get(method, config["optimizer"][action_space_type]["Vanilla GA"])
    
    state_dim = env.observation_space.shape[0]
    if action_space_type == "discrete":
        action_dim = env.action_space.n
    else:
        action_dim = env.action_space.shape[0]

    actor = Actor(state_dim, action_dim, config["training"]["model"]).to(device)
    critic = Critic(state_dim).to(device)
    sgd_actor_optimizer = optim.SGD(actor.parameters(), lr=config["optimizer"][action_space_type][method]["lr"])
    adam_critic_optimizer = optim.Adam(critic.parameters(), lr=config["optimizer"][action_space_type]["Critic"]["lr"])

    states_buf = []
    log_probs_buf = []
    entropies_buf = []
    rewards_buf = []
    next_states_buf = []
    dones_buf = []
    local_data_chunk = []
    
    start_time = time.time()
    
    for episode in range(episodes):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        done = False
        total_reward = 0

        while not done:
            action, log_prob, entropy = select_action(actor, state, device=device)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            states_buf.append(state)
            log_probs_buf.append(log_prob)
            entropies_buf.append(entropy)
            rewards_buf.append(reward)
            next_states_buf.append(next_state)
            dones_buf.append(done)

            state = next_state
            total_reward += reward

            if len(states_buf) >= batch_size:
                b_states = torch.as_tensor(np.array(states_buf), dtype=torch.float32).to(device)
                b_log_probs = torch.stack(log_probs_buf).to(device).squeeze(-1)
                b_entropies = torch.stack(entropies_buf).to(device).squeeze(-1)
                b_rewards = torch.as_tensor(np.array(rewards_buf), dtype=torch.float32).to(device)
                b_next_states = torch.as_tensor(np.array(next_states_buf), dtype=torch.float32).to(device)
                b_dones = torch.as_tensor(np.array(dones_buf), dtype=torch.float32).to(device)

                with torch.no_grad():
                    v_s = critic(b_states).squeeze(-1)
                    v_sp = critic(b_next_states).squeeze(-1)
                    
                    b_advantages = torch.zeros(len(b_rewards), dtype=torch.float32, device=device)
                    last_gae = 0.0
                    lam = 0.95
                    
                    for t in reversed(range(len(b_rewards))):
                        delta = b_rewards[t] + gamma * v_sp[t] * (1 - b_dones[t]) - v_s[t]
                        b_advantages[t] = last_gae = delta + gamma * lam * (1 - b_dones[t]) * last_gae
                        
                    td_targets = b_advantages + v_s

                actor_optimizer(actor.parameters(), b_log_probs, b_advantages, b_entropies, method, sgd_actor_optimizer, **opt_params)
                
                for _ in range(config["optimizer"][action_space_type]["Critic"]["iterations"]):
                    current_values = critic(b_states).squeeze(-1)
                    critic_optimizer(critic.parameters(), current_values, td_targets, adam_critic_optimizer)

                states_buf = []
                log_probs_buf = []
                entropies_buf = []
                rewards_buf = []
                next_states_buf = []
                dones_buf = []

        elapsed_time = time.time() - start_time
        local_data_chunk.append({
            "Method": method,
            "Seed": seed,
            "Episode": episode,
            "Reward": total_reward,
            "WallClockTime": elapsed_time
        })
        
        # Inter-Process Communication: Stream partial data visually!
        if episode > 0 and episode % 500 == 0:
            queue.put(("DATA", method, seed, local_data_chunk.copy()))
            local_data_chunk.clear()
             
        if episode > 0 and episode % 1000 == 0:
             print(f"      [{method} -> Seed {seed:4d}] | Episode {episode:4d} Complete!")

    print(f"  [SUCCESS] {method} -> Seed {seed} natively converged securely!")
    
    if local_data_chunk:
        queue.put(("DATA", method, seed, local_data_chunk.copy()))
        local_data_chunk.clear()
        
    queue.put(("DONE", method, seed, None))
    return True


# ----------------------------------------------------
# Main Process Controller
# ----------------------------------------------------
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.ion()
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.canvas.manager.set_window_title('SOT-TAC Parallel Benchmark')

    def update_live_plot(data_list, env_name="Unknown"):
        if len(data_list) == 0: return
        df = pd.DataFrame(data_list)
        df['Reward'] = df.groupby(['Method', 'Seed'])['Reward'].transform(
            lambda x: x.rolling(window=10, min_periods=1).mean()
        )
        axes[0].clear()
        axes[1].clear()
        
        sns.lineplot(data=df, x="Episode", y="Reward", hue="Method", style="Method", ax=axes[0], palette="deep", errorbar="sd", ci="sd", alpha=0.9)
        axes[0].set_title("Sample Efficiency (Mean ± 1 SD)")

        sns.lineplot(data=df, x="WallClockTime", y="Reward", hue="Method", style="Method", ax=axes[1], palette="deep", errorbar="sd", ci="sd", alpha=0.9)
        axes[1].set_title("Computational Efficiency (Mean ± 1 SD)")
        
        plt.tight_layout()
        plt.draw()
        plt.pause(0.01)  # Faster render pause
        os.makedirs("results/plots", exist_ok=True)
        plt.savefig(f"results/plots/{env_name}_sottac_benchmark.png", dpi=300)

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    ENV_NAME = config["environment"]["name"]
    episodes = config["training"]["episodes"]
    
    os.makedirs("results/pickles", exist_ok=True)
    JSON_PATH = f"results/pickles/{ENV_NAME.split('-')[0]}_sottac_benchmark.json"

    benchmark_data = []
    completed_runs = set()

    if os.path.exists(JSON_PATH):
        try:
            with open(JSON_PATH, "r") as f:
                benchmark_data = json.load(f)
            for item in benchmark_data:
                if item["Episode"] >= episodes - 50:
                    completed_runs.add((item["Method"], item["Seed"]))
            print(f"Loaded existing data! Found {len(completed_runs)} completed (Method, Seed) pairs.")
        except Exception as e:
            print("Could not load existing JSON. Starting fresh.")
            benchmark_data = []

    SEEDS = [42, 100, 2026, 777, 1234]
    METHODS = ["Vanilla GA", "GN1", "GN2", "Natural GA", "Policy Hessian"]

    # Manager establishes a safe Windows memory bridge
    manager = multiprocessing.Manager()
    ipc_queue = manager.Queue()

    for method in METHODS:
        print(f"\n{'='*50}\nStarting Parallel Cluster Benchmark: {method}\n{'='*50}")
        
        pending_seeds = [s for s in SEEDS if (method, s) not in completed_runs]
        
        if not pending_seeds:
            print(f"  -> {method} is already 100% completed across all vectors!")
            continue

        benchmark_data = [d for d in benchmark_data if not (d["Method"] == method and d["Seed"] in pending_seeds)]
        
        worker_args = [(method, s, config, ipc_queue) for s in pending_seeds]
        
        print(f"  -> Deploying {len(pending_seeds)} Seeds across {len(pending_seeds)} CPU processes dynamically...")
        
        try:
            # Parallel Execution Core!
            with concurrent.futures.ProcessPoolExecutor(max_workers=len(pending_seeds)) as executor:
                futures = [executor.submit(benchmark_worker, arg) for arg in worker_args]
                
                active_workers = len(pending_seeds)
                
                # Active Inter-Process Listening Bridge!
                while active_workers > 0:
                    try:
                        # Non-blocking aggressive listen with tight timeout!
                        msg = ipc_queue.get(timeout=0.5)
                        msg_type, msg_method, msg_seed, msg_data = msg
                        
                        if msg_type == "DONE":
                            active_workers -= 1
                        elif msg_type == "DATA":
                            benchmark_data.extend(msg_data)
                            with open(JSON_PATH, "w") as f:
                                json.dump(benchmark_data, f, indent=4)
                            update_live_plot(benchmark_data, env_name=ENV_NAME.split('-')[0])
                            
                    except q.Empty:
                        pass # No messages received from the invisible CPUs right now
                        
        except KeyboardInterrupt:
            print("\n[!] Emergency Signal Caught. Brutally tearing down ProcessPool architecture securely...")
            plt.ioff()
            plt.close('all')
            # Force close python completely so zombie processes don't melt task manager!
            os._exit(1)

    print(f"\nBenchmarking complete! Results saved to {JSON_PATH} and results/plots/{ENV_NAME.split('-')[0]}_sottac_benchmark.png")
    plt.ioff()
    plt.show()
