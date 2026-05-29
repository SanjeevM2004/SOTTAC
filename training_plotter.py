import matplotlib.pyplot as plt
import numpy as np
import pickle
import os


class TrainingPlotter:
    def __init__(
        self,
        window_size=20,
        save_path="results/plots/model_performance2.png",
        load_existing=True,
        pickle_path="results/pickles/model_performance2.pkl",
    ):
        self.window_size = window_size
        self.save_path = save_path
        self.pickle_path = pickle_path
        self.default_model = "Model"
        self.data = {}
        self.loaded = not load_existing

        plt.ion()

    def moving_stats(self, rewards):
        means = []
        stds = []
        for i in range(len(rewards)):
            start = max(0, i - self.window_size + 1)
            window = rewards[start : i + 1]
            means.append(np.mean(window))
            stds.append(np.std(window))
        return np.array(means), np.array(stds)

    def load_existing(self):
        if self.loaded:
            return
        if os.path.exists(self.pickle_path):
            with open(self.pickle_path, "rb") as f:
                loaded_data = pickle.load(f)
            for model_name, content in loaded_data.items():
                if model_name not in self.data:
                    self.data[model_name] = {
                        "episodes": [],
                        "rewards": [],
                    }
                if isinstance(content, list):
                    self.data[model_name]["rewards"].extend(content)
                    self.data[model_name]["episodes"].extend(
                        list(range(len(content)))
                    )
                elif isinstance(content, dict):
                    self.data[model_name]["rewards"].extend(
                        content.get("rewards", [])
                    )
                    self.data[model_name]["episodes"].extend(
                        content.get("episodes", [])
                    )
        self.loaded = True

        if len(self.data) > 0:
            self.plot_all()

    def save(self):
        with open(self.pickle_path, "wb") as f:
            pickle.dump(self.data, f)

    def plot_all(self):

        plt.clf()

        for name, content in self.data.items():
            episodes = np.array(content["episodes"])
            rewards = np.array(content["rewards"])
            if len(rewards) == 0:
                continue
            order = np.argsort(episodes)
            episodes = episodes[order]
            rewards = rewards[order]
            means, stds = self.moving_stats(rewards)
            plt.plot(episodes, means, label=name)
            plt.fill_between(
                episodes,
                means - stds,
                means + stds,
                alpha=0.2,
            )

        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Training Curve")
        plt.legend()

        plt.pause(0.01)
        plt.savefig(self.save_path)

    def update(self, reward, episode, model_name=None, plot_every=5, save_every=20):

        self.load_existing()

        if model_name is None:
            model_name = self.default_model
        if model_name not in self.data:
            self.data[model_name] = {
                "episodes": [],
                "rewards": [],
            }
        if len(self.data[model_name]["episodes"]) > 0:
            last_ep = self.data[model_name]["episodes"][-1]
        else:
            last_ep = -1
        if episode > last_ep:
            self.data[model_name]["episodes"].append(episode)
            self.data[model_name]["rewards"].append(reward)
        if episode % save_every == 0:
            self.save()
        if episode % plot_every == 0:
            self.plot_all()

    def close(self):
        self.save()
        plt.ioff()
        plt.show()