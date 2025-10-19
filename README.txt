Files in This Folder:
BAndit.py: MAin script

Bandit_Improved.py: Main script implementing the hybrid bandit algorithm with EpsilonGreedy and ThompsonSampling.

EpsilonGreedy_rewards.csv: Contains rewards and arms selected during EpsilonGreedy trials.

Thompson_rewards.csv: Contains rewards and arms selected during ThompsonSampling trials.

Hybrid_rewards.csv: Contains rewards and arms selected during the Hybrid Approach (EpsilonGreedy + ThompsonSampling).

How to Run:

Install Dependencies:
Run the following command to install the required libraries:

pip install numpy pandas loguru matplotlib


Run the Script:
After installing the dependencies, run the Bandit_Improved.py script:

python Bandit_Improved.py


This will:

Execute the experiment for 20,000 trials.

Generate CSV files containing the rewards and arm pulls.

Display plots comparing cumulative rewards and regrets for both algorithms.

Project Overview:

This project implements a multi-armed bandit problem with two algorithms:

EpsilonGreedy: Explores arms with decaying epsilon and exploits the best arm.

ThompsonSampling: Uses probability distributions (Beta distribution) to select arms.

Improvement: Hybrid Approach:

The Hybrid Approach starts with EpsilonGreedy for exploration and switches to ThompsonSampling for exploitation after the initial exploration phase.

Bonus:

The hybrid approach combines EpsilonGreedy and ThompsonSampling to balance exploration and exploitation, which can lead to better overall performance.