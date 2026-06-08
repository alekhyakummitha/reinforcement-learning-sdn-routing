"""
SDN RL Routing Analysis

This script was extracted from the Jupyter notebook for reference.
For best readability and results, use analysis/sdn_rl_routing_analysis.ipynb.
"""

# %%
import pandas as pd
import glob
import os
import numpy as np
import re
from pathlib import Path

base_dir = Path("data/experiment_2_data")

files = glob.glob(str(base_dir / "**" / "log.csv"), recursive=True)

dfs = []

for f in files:
    df = pd.read_csv(f)
    p = Path(f)

    # -----------------------------
    # FIND ROOT ANCHOR
    # -----------------------------
    parts = p.parts
    i = parts.index("experiment_2_data")

    topology = parts[i + 1]
    method   = parts[i + 2]

    # -----------------------------
    # HANDLE STRUCTURE DIFFERENCE
    # -----------------------------
    # ECMP:   topology/method/run_0/log.csv
    # Q-learning: topology/method/params/run_0/log.csv

    if method == "q_learning":
        params = parts[i + 3]
        run_id = parts[i + 4]
    else:
        params = "baseline"
        run_id = parts[i + 3]

    df["topology"] = topology
    df["method"] = method
    df["params"] = params
    df["run_id"] = run_id

    dfs.append(df)

df_main = pd.concat(dfs, ignore_index=True)

# -----------------------------
# CLEAN NUMERICS
# -----------------------------
df_main["reward"] = pd.to_numeric(df_main["reward"], errors="coerce")
df_main["latency"] = pd.to_numeric(df_main["latency"], errors="coerce")
df_main = df_main.dropna(subset=["reward", "latency"])

# -----------------------------
# PARSE Q-LEARNING PARAMS
# -----------------------------
def parse_params(p):
    p = str(p)
    match = re.search(r"a([\d.]+)_g([\d.]+)_e([\d.]+)", p)

    if match:
        return pd.Series([
            float(match.group(1)),
            float(match.group(2)),
            float(match.group(3))
        ])

    return pd.Series([np.nan, np.nan, np.nan])

df_main[["alpha","gamma","epsilon"]] = np.nan

mask = df_main["method"] == "q_learning"
df_main.loc[mask, ["alpha","gamma","epsilon"]] = (
    df_main.loc[mask, "params"].apply(parse_params)
)
print(df_main.head())
print(df_main.columns)
import matplotlib.pyplot as plt

# %%
print(df_main.head())
print(df_main.columns)

# %%
df_main = df_main.dropna(subset=["reward", "latency"])

# %%
df_main.groupby("method")["latency"].mean()

# %%
df_reward = df_main[["step", "reward", "topology", "method"]]

# %%
df_reward.head()

# %%
df_latency = df_main[["step", "latency", "topology", "method"]]

# %%
df_latency.head()

# %%
#  DONT RUN THIS  df_main[["alpha", "gamma", "epsilon"]] = df_main.apply(parse_params, axis=1)

# %%
df_q = df_main[df_main["method"] == "q_learning"].copy()

#df_q = df_q.dropna(subset=["alpha", "gamma", "epsilon", "reward"])
df_q = df_q.dropna(subset=["reward", "latency", "alpha", "gamma", "epsilon", "run_id"])

#  collapse timestep → run-level
df_rq2 = df_q.groupby(
    ["topology", "alpha", "gamma", "epsilon", "run_id"]
).agg(
    reward_mean=("reward", "mean"),
    latency_mean=("latency", "mean")
).reset_index()

# df_rq2 = df_q.groupby(
#    ["topology", "alpha", "gamma", "epsilon"]
# )["reward"].mean().reset_index()

# %%
df_rq2.head()

# %%
print(df_main.groupby(["alpha","gamma","epsilon"]).size())

# %%
#df_main.head()
df_main.groupby(["method","topology"]).size()

# %%
# shows 1 run
df.head()

# %%
# shows all runs
df_main.head()

# %%
df_compare = df_main.groupby(
    ["method", "topology", "run_id"]
)["latency"].mean().reset_index()

df_compare.groupby(["method","topology"])["latency"].mean()

# %%
sns.lineplot(
    data=df_main,
    x="step",
    y="latency",
    hue="method",
    style="topology",
    estimator="mean",
    errorbar="sd"
)

# %%
df_rq2[["alpha","gamma","epsilon"]].drop_duplicates()

# %%
df_q = df_main[df_main["method"] == "q_learning"].copy()

df_q.groupby(["topology", "alpha", "gamma", "epsilon"]).size()

# %%
# put reward column back

df_rq2 = df_q.groupby(
    ["topology","alpha","gamma","epsilon"]
)[["reward","latency"]].mean().reset_index()

# %%
df_rq2.groupby(["alpha","gamma","epsilon"])["reward"].mean()

# %%
import seaborn as sns

sns.lineplot(
    data=df_rq2,
    x="step",
    y="reward",
    hue="alpha"
)

# %%
df_q = df_main[df_main["method"] == "q_learning"].copy()

# collapse timestep → run-level performance
df_rq2 = df_q.groupby(
    ["topology", "alpha", "gamma", "epsilon", "run_id"]
)["latency"].mean().reset_index()

# %%
plt.figure(figsize=(8,5))

sns.boxplot(
    data=df_rq2,
    x="alpha",
    y="latency",
    hue="topology"
)

plt.title("RQ2: Effect of Learning Rate (α) on Latency")
plt.ylabel("Average Latency")
plt.show()

# %%
plt.figure(figsize=(8,5))

sns.boxplot(
    data=df_rq2,
    x="gamma",
    y="latency",
    hue="topology"
)

plt.title("RQ2: Effect of Discount Factor (γ)")
plt.show()

# %%
plt.figure(figsize=(8,5))

sns.boxplot(
    data=df_rq2,
    x="epsilon",
    y="latency",
    hue="topology"
)

plt.title("RQ2: Effect of Exploration Rate (ε)")
plt.show()

# %%
df_rq3 = df_main.groupby(
    ["method", "topology", "run_id"]
)["latency"].mean().reset_index()

# %%
plt.figure(figsize=(8,5))

sns.barplot(
    data=df_rq3,
    x="topology",
    y="latency",
    hue="method",
    errorbar="sd"
)

plt.title("RQ3: Q-learning vs ECMP")
plt.ylabel("Average Latency")
plt.show()

# %%
plt.figure(figsize=(8,5))

sns.lineplot(
    data=df_main,
    x="step",
    y="latency",
    hue="method",
    style="topology",
    estimator="mean",
    errorbar="sd"
)

plt.title("RQ4: Performance Across Topologies")
plt.show()

# %%
plt.figure(figsize=(10,5))

sns.lineplot(
    data=df_main,
    x="step",
    y="reward",
    hue="method",
    estimator="mean",
    errorbar="sd"
)

plt.title("RQ5: Learning Curve (Reward Over Time)")
plt.show()

# %%
plt.figure(figsize=(6,4))

sns.countplot(
    data=df_main[df_main["method"] == "q_learning"],
    x="action"
)

plt.title("RQ5: Action Distribution (Learned Policy)")
plt.show()

# %%
sns.heatmap(
    df_usage.pivot_table(
        values="Usage",
        index="Link",
        columns="method"
    ),
    annot=True,
    cmap="coolwarm"
)

plt.title("RQ5: Link Utilization Heatmap")
plt.show()

# %%
df_stat = df_main.groupby(
    ["method", "topology", "run_id"]
)["latency"].mean().reset_index()

df_stat.groupby("method")["latency"].mean()

# %%
from scipy.stats import ttest_ind

ecmp = df_stat[df_stat["method"] == "ecmp"]["latency"]
qlearn = df_stat[df_stat["method"] == "q_learning"]["latency"]

ttest_ind(ecmp, qlearn, equal_var=False)

# %%
from scipy.stats import ttest_ind

for topo in df_main["topology"].unique():

    df_top = df_main[df_main["topology"] == topo]

    # collapse timesteps → ONE VALUE PER RUN
    df_runs = df_top.groupby(
        ["method", "run_id"]
    )["latency"].mean().reset_index()

    ecmp = df_runs[df_runs["method"] == "ecmp"]["latency"]
    ql = df_runs[df_runs["method"] == "q_learning"]["latency"]

    t_stat, p_val = ttest_ind(ecmp, ql, equal_var=False)

    print(f"{topo}")
    print(f"  t = {t_stat:.3f}, p = {p_val:.3e}")
    print(f"  n_ecmp = {len(ecmp)}, n_ql = {len(ql)}\n")

# %%
sns.boxplot(
    data=df_main.groupby(["method","topology","run_id"])["latency"].mean().reset_index(),
    x="topology",
    y="latency",
    hue="method"
)

# %%
from scipy.stats import f_oneway

# collapse to independent samples first
df_q_runs = df_main[df_main["method"] == "q_learning"].groupby(
    ["run_id", "alpha", "gamma", "epsilon"]
)["latency"].mean().reset_index()

for param in ["alpha", "gamma", "epsilon"]:

    groups = [
        df_q_runs[df_q_runs[param] == v]["latency"].values
        for v in sorted(df_q_runs[param].dropna().unique())
    ]

    f_stat, p_val = f_oneway(*groups)

    print(f"{param}")
    print(f"  F = {f_stat:.3f}, p = {p_val:.3e}\n")
