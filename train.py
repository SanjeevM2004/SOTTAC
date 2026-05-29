import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from ascent_optimizers.VGA import vga_optimizer
from ascent_optimizers.NGA import nga_optimizer
from ascent_optimizers.GN1 import gn1_optimizer
from ascent_optimizers.GN2 import gn2_optimizer
from training_plotter import TrainingPlotter
import yaml

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Definitions
env = gym.make(config["environment"]["name"], max_episode_steps=config["environment"]["max_episode_steps"])
reward_per_step = config["environment"]["reward_per_step"]
max_reward = None
if reward_per_step:
    max_reward = config["environment"]["max_episode_steps"] * reward_per_step
recent_rewards = []
running_sum = 0
window_size = config["training"]["plotting"]["window_size"]
if max_reward:
    threshold = max_reward-5
method = config["optimizer"]["method"]
action_space_type = config["environment"]["action_space"]
opt_params = config["optimizer"][action_space_type][method]
gamma = config["training"]["gamma"]
episodes = config["training"]["episodes"]
state_dim = env.observation_space.shape[0]

if action_space_type == "discrete":
    action_dim = env.action_space.n
else:
    action_dim = env.action_space.shape[0]
plotting = config["training"]["plotting"]
# Optimizer selection
optimizers = {
    "Vanilla GA": vga_optimizer,
    "Natural GA": nga_optimizer,
    "GN1": gn1_optimizer,
    "GN2": gn2_optimizer,
}
if config["training"]["model"] == "PolicyNetwork":
    from models.policy_network import PolicyNetwork, select_action, compute_returns
    policy = PolicyNetwork(state_dim, action_dim)
elif config["training"]["model"] == "LinearSoftmax":
    from models.linear_softmax import LinearSoftmaxPolicy, select_action, compute_returns
    policy = LinearSoftmaxPolicy(state_dim, action_dim)
elif config["training"]["model"] == "GaussianPolicyNetwork":
    from models.gaussian_policy_network import GaussianPolicyNetwork, select_action, compute_returns
    policy = GaussianPolicyNetwork(state_dim, action_dim)
elif config["training"]["model"] == "LinearGaussian":
    from models.linear_gaussian import LinearGaussianPolicy, select_action, compute_returns
    policy = LinearGaussianPolicy(state_dim, action_dim)
plotter = TrainingPlotter(window_size=window_size, save_path=f"results/plots/{plotting['plotname']}.png", load_existing=plotting['load_existing'], pickle_path=f"results/pickles/{plotting['plotname']}.pkl")

# Training Loop
for episode in range(episodes):

    # Reset Environment
    state, _ = env.reset()
    log_probs = []
    rewards = []
    done = False

    # Record trajectories
    while not done:
        action, log_prob = select_action(policy, state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        log_probs.append(log_prob)
        rewards.append(reward)
        state = next_state

    # Compute returns
    returns = compute_returns(rewards, gamma)
    returns = torch.tensor(returns, dtype=torch.float32)
    total_reward = sum(rewards)

    optimizer_fn = optimizers[method]
    optimizer_fn(policy.parameters(), log_probs, returns, **opt_params)

    if episode % 10 == 0:
        plotter.update(total_reward, episode, model_name=method)
        print(f"Episode {episode}, Total Reward: {total_reward}")