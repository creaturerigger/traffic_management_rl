"""Evaluate the trained A3C traffic-signal-control policy against SUMO's
fixed-time signal baseline on the Ingolstadt21 network.

Runs a number of paired evaluation episodes: the trained agent and the
fixed-time baseline are each run on the same sequence of SUMO random seeds,
so both see the same traffic demand realizations. For each episode, the
system-wide mean vehicle waiting time is recorded. The script reports
summary statistics (mean/std per group), a paired t-test (and the
non-parametric Wilcoxon signed-rank test as a robustness check), the percent
improvement, and saves a comparison plot and the raw per-episode data.

Usage:
    python evaluate.py --episodes 10 --actor-weights a3c_actor.pth
"""
import argparse
import os

import numpy as np
import torch
from scipy import stats
import matplotlib.pyplot as plt

# sumo_rl/traci require SUMO_HOME to be set before they are imported.
# env.py performs this bootstrap as a side effect of being imported.
from env import SumoTrafficLightEnv, INGOLSTADT21_NET_FILE, INGOLSTADT21_ROUTE_FILE
from sumo_rl.environment.env import SumoEnvironment
from a3c import A3C
from utils import get_adjacency_matrix_city

DISCOUNT_FACTOR = 0.99
LEARNING_RATE = 0.001
HIDDEN_DIM = 16

BEGIN_TIME = 57600
NUM_SECONDS = 61200 - 57600


def run_fixed_ts_episode(use_gui, seed):
    """Run one episode with SUMO's own fixed-time signal program (ignoring
    any RL control) and return the mean system-wide vehicle waiting time.

    sumo_rl's `fixed_ts` baseline only works through the raw single-agent
    `SumoEnvironment.step(action=None)` path, not through the PettingZoo
    multi-agent wrapper used for training/evaluating the RL agent (see
    https://github.com/LucasAlegre/sumo-rl/issues/197), so this bypasses
    SumoTrafficLightEnv entirely.
    """
    raw_env = SumoEnvironment(
        net_file=INGOLSTADT21_NET_FILE,
        route_file=INGOLSTADT21_ROUTE_FILE,
        begin_time=BEGIN_TIME,
        num_seconds=NUM_SECONDS,
        use_gui=use_gui,
        fixed_ts=True,
        sumo_seed=seed,
        yellow_time=2,
    )
    raw_env.reset()
    waiting_times = []
    done = False
    while not done:
        _, _, dones, info = raw_env.step(action=None)
        waiting_times.append(info["system_mean_waiting_time"])
        done = dones["__all__"]
    raw_env.close()
    return float(np.mean(waiting_times))


def run_trained_episode(env, agent, mask, seed):
    """Run one episode with the trained (greedy) agent in control and
    return the mean system-wide vehicle waiting time.
    """
    state = env.reset(seed=seed)
    waiting_times = []
    done = False
    while not done:
        actions = agent.choose_action(state, mask, greedy=True)
        next_state, _, dones, info = env.get_observation_from_env(action=actions)
        waiting_times.append(env.get_system_mean_waiting_time(info))
        state = next_state
        done = all(dones.values())
    return float(np.mean(waiting_times))


def load_agent(actor_weights, num_agents, obs_size, action_size_dict):
    agent = A3C(num_agents, obs_size, action_size_dict, HIDDEN_DIM,
                DISCOUNT_FACTOR, LEARNING_RATE)
    agent.actor_network.load_state_dict(
        torch.load(actor_weights, map_location="cpu"))
    agent.actor_network.eval()
    return agent


def summarize(name, values):
    values = np.asarray(values)
    print(f"{name}: mean={values.mean():.2f}s, std={values.std(ddof=1):.2f}s, "
          f"n={len(values)}")
    return values


def plot_comparison(baseline, trained, output_path):
    fig, (ax_box, ax_episodes) = plt.subplots(1, 2, figsize=(10, 4.5))

    ax_box.boxplot([baseline, trained], tick_labels=["Fixed-time", "Trained agent"])
    ax_box.set_ylabel("Mean system waiting time per episode (s)")
    ax_box.set_title("Waiting time distribution")

    episodes = np.arange(1, len(baseline) + 1)
    ax_episodes.plot(episodes, baseline, "o-", label="Fixed-time baseline")
    ax_episodes.plot(episodes, trained, "o-", label="Trained agent")
    ax_episodes.set_xlabel("Evaluation episode")
    ax_episodes.set_ylabel("Mean waiting time (s)")
    ax_episodes.set_title("Per-episode comparison (paired seeds)")
    ax_episodes.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Saved comparison plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10,
                         help="Number of paired evaluation episodes to run.")
    parser.add_argument("--actor-weights", default="a3c_actor.pth",
                         help="Path to trained actor network weights.")
    parser.add_argument("--use-gui", action="store_true",
                         help="Run SUMO with the GUI (slower).")
    parser.add_argument("--seed-start", type=int, default=1000,
                         help="First SUMO random seed; seeds increment "
                              "by 1 per episode.")
    parser.add_argument("--output-prefix", default="evaluation",
                         help="Prefix for the output plot/CSV files.")
    args = parser.parse_args()

    adj_matrix = get_adjacency_matrix_city(INGOLSTADT21_NET_FILE)
    mask = torch.Tensor(adj_matrix)
    seeds = [args.seed_start + i for i in range(args.episodes)]

    print(f"Running {args.episodes} paired episodes "
          f"(seeds {seeds[0]}..{seeds[-1]})\n")

    # --- Fixed-time baseline ---
    print("Evaluating fixed-time baseline...")
    baseline_waiting_times = [run_fixed_ts_episode(args.use_gui, seed=s)
                               for s in seeds]

    # --- Trained agent ---
    print("Evaluating trained agent...")
    trained_env = SumoTrafficLightEnv(use_gui=args.use_gui)
    action_size_dict = {
        agent_id: int(getattr(trained_env.env.action_space(agent_id), "n"))
        for agent_id in trained_env.env.agents
    }
    agent = load_agent(args.actor_weights, trained_env.num_agents,
                        trained_env.num_observations_per_intersection,
                        action_size_dict)
    trained_waiting_times = [run_trained_episode(trained_env, agent, mask, seed=s)
                              for s in seeds]
    trained_env.env.close()

    print()
    baseline_arr = summarize("Fixed-time baseline", baseline_waiting_times)
    trained_arr = summarize("Trained agent", trained_waiting_times)

    improvement = (baseline_arr.mean() - trained_arr.mean()) / baseline_arr.mean() * 100
    print(f"\nMean waiting time change: {improvement:+.1f}% "
          f"({'reduction' if improvement > 0 else 'increase'})")

    t_stat, p_value = stats.ttest_rel(baseline_arr, trained_arr)
    print(f"\nPaired t-test: t={t_stat:.3f}, p={p_value:.4f}")
    try:
        w_stat, w_p = stats.wilcoxon(baseline_arr, trained_arr)
        print(f"Wilcoxon signed-rank test: W={w_stat:.3f}, p={w_p:.4f}")
    except ValueError:
        w_p = None
        print("Wilcoxon test skipped (identical paired samples).")

    alpha = 0.05
    if p_value < alpha and improvement > 0:
        verdict = ("Statistically significant reduction in waiting time "
                   f"(p={p_value:.4f} < {alpha}).")
    elif p_value < alpha and improvement < 0:
        verdict = ("Statistically significant INCREASE in waiting time "
                   f"(p={p_value:.4f} < {alpha}) \u2014 the agent is performing "
                   "worse than the fixed-time baseline.")
    else:
        verdict = (f"No statistically significant difference detected "
                   f"(p={p_value:.4f} >= {alpha}).")
    print(f"\nVerdict: {verdict}")

    csv_path = f"{args.output_prefix}.csv"
    np.savetxt(csv_path,
               np.column_stack([seeds, baseline_arr, trained_arr]),
               delimiter=",", header="seed,fixed_time_waiting_time,trained_waiting_time",
               comments="")
    print(f"\nSaved per-episode data to {csv_path}")

    plot_comparison(baseline_arr, trained_arr, f"{args.output_prefix}.png")


if __name__ == "__main__":
    main()
