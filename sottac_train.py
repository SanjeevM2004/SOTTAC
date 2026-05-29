import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from ascent_optimizers.actor_optimizer import actor_optimizer
from ascent_optimizers.critic_optimizer import critic_optimizer
from models.actor import Actor, select_action
from models.critic import Critic
from training_plotter import TrainingPlotter
import yaml
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

env = gym.make(config["environment"]["name"], max_episode_steps=config["environment"]["max_episode_steps"])
reward_per_step = config["environment"]["reward_per_step"]
window_size = config["training"]["plotting"]["window_size"]
method = config["optimizer"]["method"]
action_space_type = config["environment"]["action_space"]
opt_params = config["optimizer"][action_space_type][method]
gamma = config["training"]["gamma"]
episodes = config["training"]["episodes"]
batch_size = config["training"].get("batch_size", 128)
state_dim = env.observation_space.shape[0]

if action_space_type == "discrete":
    action_dim = env.action_space.n
else:
    action_dim = env.action_space.shape[0]
plotting = config["training"]["plotting"]

actor = Actor(state_dim, action_dim, config["training"]["model"]).to(device)
critic = Critic(state_dim).to(device)
plotter = TrainingPlotter(window_size=window_size, save_path=f"results/plots/{plotting['plotname']}.png", load_existing=plotting['load_existing'], pickle_path=f"results/pickles/{plotting['plotname']}.pkl")

adam_critic_optimizer = optim.Adam(critic.parameters(), lr=config["optimizer"][action_space_type]["Critic"]["lr"])
sgd_actor_optimizer = optim.SGD(actor.parameters(), lr=opt_params["lr"])

states_buf = []
log_probs_buf = []
entropies_buf = []
rewards_buf = []
next_states_buf = []
dones_buf = []
critic_states_buf = []
critic_targets_buf = []

for episode in range(episodes):
    state, _ = env.reset()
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
            
            for _ in range(5):
                current_values = critic(b_states).squeeze(-1)
                critic_optimizer(critic.parameters(), current_values, td_targets, adam_critic_optimizer)

            states_buf = []
            log_probs_buf = []
            entropies_buf = []
            rewards_buf = []
            next_states_buf = []
            dones_buf = []

    if episode % 10 == 0:
        plotter.update(total_reward, episode, model_name=method)
        print(f"Episode {episode}, Total Reward: {total_reward}")