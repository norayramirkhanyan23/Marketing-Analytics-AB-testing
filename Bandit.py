import numpy as np
import pandas as pd
from loguru import logger
from abc import ABC, abstractmethod


class Bandit(ABC):
    # DO NOT REMOVE ANYTHING FROM THIS CLASS
    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):

        pass


class EpsilonGreedy(Bandit):
    def __init__(self, p, n_trials=20000):
        self.p = p
        self.n_arms = len(p)
        self.n_trials = n_trials
        self.counts = np.zeros(self.n_arms)  # Tracks number of pulls per arm
        self.values = np.zeros(self.n_arms)  # Tracks estimated values for each arm
        self.rewards = []  # To store rewards for visualization

    def __repr__(self):
        return f"EpsilonGreedy(bandits={self.n_arms})"

    def pull(self, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_arms)  # Explore: pick a random arm
        else:
            return np.argmax(self.values)  # Exploit: pick the best arm

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]

    def experiment(self):
        for t in range(1, self.n_trials + 1):
            epsilon = 1 / t  # Decay epsilon as 1/t
            arm = self.pull(epsilon)
            reward = np.random.randn() + self.p[arm]  # Simulate reward from Gaussian
            self.update(arm, reward)
            self.rewards.append(reward)

    def report(self):
        total_reward = np.sum(self.rewards)
        max_reward = np.max(self.p) * self.n_trials  # Best possible reward
        regret = max_reward - total_reward  # Regret
        logger.info(f"[EpsilonGreedy] Total Reward: {total_reward:.2f}")
        logger.info(f"[EpsilonGreedy] Total Regret: {regret:.2f}")
        # Save to CSV
        df = pd.DataFrame({
            "Bandit": np.argmax(self.values),
            "Reward": self.rewards,
            "Algorithm": "EpsilonGreedy"
        })
        df.to_csv("EpsilonGreedy_rewards.csv", index=False)
        return self.rewards


class ThompsonSampling(Bandit):
    def __init__(self, p, n_trials=20000):
        self.p = p
        self.n_arms = len(p)
        self.n_trials = n_trials
        self.alpha = np.ones(self.n_arms)  # Alpha parameter for Beta distribution
        self.beta = np.ones(self.n_arms)   # Beta parameter for Beta distribution
        self.rewards = []  # To store rewards for visualization

    def __repr__(self):
        return f"ThompsonSampling(bandits={self.n_arms})"

    def pull(self):
        samples = np.random.beta(self.alpha, self.beta)  # Sample from Beta distribution
        return np.argmax(samples)  # Choose arm with highest sample

    def update(self, arm, reward):
        if reward > 0:
            self.alpha[arm] += 1  # Success: Update alpha
        else:
            self.beta[arm] += 1  # Failure: Update beta

    def experiment(self):
        for _ in range(self.n_trials):
            arm = self.pull()
            reward = np.random.randn() + self.p[arm]  # Simulate reward from Gaussian
            self.update(arm, reward)
            self.rewards.append(reward)

    def report(self):
        total_reward = np.sum(self.rewards)
        max_reward = np.max(self.p) * self.n_trials  # Best possible reward
        regret = max_reward - total_reward  # Regret
        logger.info(f"[ThompsonSampling] Total Reward: {total_reward:.2f}")
        logger.info(f"[ThompsonSampling] Total Regret: {regret:.2f}")
        # Save to CSV
        df = pd.DataFrame({
            "Bandit": np.argmax(self.alpha),
            "Reward": self.rewards,
            "Algorithm": "ThompsonSampling"
        })
        df.to_csv("Thompson_rewards.csv", index=False)
        return self.rewards


class Visualization():
    def plot1(self, rewards_dict):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        for algo, rewards in rewards_dict.items():
            plt.plot(np.cumsum(rewards), label=algo)
        plt.title("Cumulative Rewards per Algorithm")
        plt.xlabel("Trial")
        plt.ylabel("Cumulative Reward")
        plt.legend()
        plt.grid()
        plt.show()

    def plot2(self, rewards_dict):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 5))
        for algo, rewards in rewards_dict.items():
            regret = np.cumsum(np.max(list(rewards_dict.values()), axis=0) - rewards)
            plt.plot(regret, label=f"{algo} Regret")
        plt.title("Cumulative Regret Comparison")
        plt.xlabel("Trial")
        plt.ylabel("Cumulative Regret")
        plt.legend()
        plt.grid()
        plt.show()


def comparison():
    Bandit_Reward = [1, 2, 3, 4]
    trials = 20000

    eg = EpsilonGreedy(Bandit_Reward, trials)
    ts = ThompsonSampling(Bandit_Reward, trials)

    eg.experiment()
    ts.experiment()

    eg_rewards = eg.report()
    ts_rewards = ts.report()

    vis = Visualization()
    vis.plot1({"EpsilonGreedy": eg_rewards, "ThompsonSampling": ts_rewards})
    vis.plot2({"EpsilonGreedy": eg_rewards, "ThompsonSampling": ts_rewards})


if __name__ == "__main__":
    comparison()
