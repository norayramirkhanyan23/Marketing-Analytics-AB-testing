import numpy as np
import pandas as pd
from loguru import logger
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt

# Bandit class (unchanged from the original)
class Bandit(ABC):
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


# New HybridBandit class combining EpsilonGreedy and ThompsonSampling
class HybridBandit(Bandit):
    """
    This class implements a hybrid approach that uses both EpsilonGreedy and ThompsonSampling algorithms.
    - Phase 1: Use EpsilonGreedy for exploration (with decaying epsilon).
    - Phase 2: Switch to ThompsonSampling for exploitation.
    """

    def __init__(self, p, n_trials=20000, explore_trials=5000):
        self.p = p
        self.n_trials = n_trials
        self.explore_trials = explore_trials  # Number of trials for exploration phase
        self.counts = np.zeros(len(p))  # Tracks number of pulls per arm
        self.values = np.zeros(len(p))  # Estimated values for each arm (EpsilonGreedy)
        self.alpha = np.ones(len(p))  # Alpha parameter for Beta distribution (ThompsonSampling)
        self.beta = np.ones(len(p))   # Beta parameter for Beta distribution (ThompsonSampling)
        self.rewards = []  # To store rewards for visualization

    def __repr__(self):
        return f"HybridBandit(bandits={len(self.p)})"

    def pull(self, epsilon=None):

        if epsilon is not None:
            # Exploration: EpsilonGreedy
            if np.random.rand() < epsilon:
                return np.random.randint(len(self.p))  # Explore: random arm
            else:
                return np.argmax(self.values)  # Exploit: best arm
        else:
            # Exploitation: ThompsonSampling
            samples = np.random.beta(self.alpha, self.beta)  # Sample from Beta distribution
            return np.argmax(samples)  # Choose arm with highest sample

    def update(self, arm, reward, epsilon=None):

        if epsilon is not None:
            # EpsilonGreedy update
            self.counts[arm] += 1
            self.values[arm] += (reward - self.values[arm]) / self.counts[arm]
        else:
            # ThompsonSampling update
            if reward > 0:
                self.alpha[arm] += 1  # Success: Update alpha
            else:
                self.beta[arm] += 1  # Failure: Update beta

    def experiment(self):

        for t in range(1, self.n_trials + 1):
            if t <= self.explore_trials:
                # Exploration phase: EpsilonGreedy
                epsilon = 1 / t  # Decaying epsilon
                arm = self.pull(epsilon)
            else:
                # Exploitation phase: ThompsonSampling
                arm = self.pull()  # No epsilon for ThompsonSampling
            reward = np.random.randn() + self.p[arm]  # Simulate Gaussian reward
            self.update(arm, reward, epsilon if t <= self.explore_trials else None)
            self.rewards.append(reward)

    def report(self):

        total_reward = np.sum(self.rewards)
        best_reward = np.max(self.p) * self.n_trials  # Best possible reward
        regret = best_reward - total_reward  # Regret
        logger.info(f"[HybridBandit] Total Reward: {total_reward:.2f}")
        logger.info(f"[HybridBandit] Total Regret: {regret:.2f}")
        # Save the rewards and bandit choices to CSV
        df = pd.DataFrame({
            "Bandit": np.argmax(self.values),
            "Reward": self.rewards,
            "Algorithm": "HybridBandit"
        })
        df.to_csv("Hybrid_rewards.csv", index=False)
        return self.rewards


# Visualization Class
class Visualization():
    def plot1(self, rewards_dict):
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

    hb = HybridBandit(Bandit_Reward, trials)

    hb.experiment()

    hb_rewards = hb.report()

    vis = Visualization()
    vis.plot1({"HybridBandit": hb_rewards})
    vis.plot2({"HybridBandit": hb_rewards})


if __name__ == "__main__":
    comparison()
