# Reinforcement Learning Based Adaptive Routing for Software Defined Networks

## Overview

This project analyzes how reinforcement learning can improve routing decisions in Software Defined Networks under changing network conditions such as link failures, congestion, and topology changes.

The project compares a Q-learning based adaptive routing approach with ECMP routing across different SDN topology scenarios. It also studies how Q-learning performance changes with different hyperparameters such as learning rate, discount factor, and exploration rate.

## Research Focus

This project explores the following questions:

1. How do realistic SDN environments with link-failure scenarios affect reinforcement learning based routing performance?
2. How sensitive is Q-learning performance to learning rate, discount factor, and exploration rate?
3. How does Q-learning compare with ECMP routing?
4. How does topology complexity affect routing performance?
5. How can visualization and statistical testing help interpret routing behavior?

## Key Features

- Q-learning based adaptive routing analysis
- ECMP baseline comparison
- Complex adaptive and ECMP-perfect topology scenarios
- Link-failure and rerouting performance analysis
- Hyperparameter sensitivity analysis
- Reward, latency, and topology-based performance evaluation
- Statistical testing using t-tests and ANOVA
- Poster-ready research interpretations

## Repository Structure

```text
reinforcement-learning-sdn-routing/
├── analysis/
│   └── sdn_rl_routing_analysis.ipynb
├── src/
│   └── sdn_rl_analysis.py
├── data/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Jupyter Notebook
- Reinforcement Learning
- Q-learning
- Software Defined Networking

## How to Run

1. Clone this repository.

```bash
git clone https://github.com/alekhyakummitha/reinforcement-learning-sdn-routing.git
cd reinforcement-learning-sdn-routing
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Add experiment CSV files to the expected data folder.

```text
data/experiment_2_data/
```

Expected example structure:

```text
data/experiment_2_data/
├── complex_adaptive/
│   ├── ecmp/
│   └── q_learning/
└── ecmp_perfect/
    ├── ecmp/
    └── q_learning/
```

4. Open the notebook.

```bash
jupyter notebook analysis/sdn_rl_routing_analysis.ipynb
```

## Results Summary

The analysis shows that Q-learning can outperform ECMP in complex adaptive topology scenarios, especially under dynamic routing conditions such as link failures and topology changes.

The notebook also shows that Q-learning performance is sensitive to hyperparameter selection. Learning rate, discount factor, and exploration rate all affect latency and routing behavior.

## Notes

The raw experiment data is not included in this repository. Add only data that is allowed to be shared publicly.

Do not upload private datasets, system logs with personal information, passwords, API keys, or machine-specific files.

## Future Improvements

- Add Mininet topology scripts
- Add Ryu controller implementation
- Add automated experiment runner
- Add clean result plots as images
- Add a dashboard for routing behavior visualization
