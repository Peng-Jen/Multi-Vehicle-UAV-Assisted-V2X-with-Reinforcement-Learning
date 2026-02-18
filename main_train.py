import os
import argparse
import numpy as np
import torch
from tqdm import tqdm

from config import Config, SCENARIOS
from env.vehicular_env import MultiVehicularUAVEnv
from agent.dqn_agent import DQNAgent
from utils.logger import SimpleLogger
from utils.plot import plot_training_curves

from utils.baselines import (
    run_policy,
    policy_random,
    make_policy_fixed,
    policy_greedy_one_step,
    summarize_results,
)


def train_dqn(env, cfg, save_dir="results"):
    # Select device automatically
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize DQN agent
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_space_n,
        cfg=cfg,
        device=device,
    )

    # Logger to store per-episode statistics
    logger = SimpleLogger()
    global_step = 0

    # Progress bar over episodes
    pbar = tqdm(range(cfg.num_episodes), desc=f"Training ({cfg.scenario})")

    for ep in pbar:
        state = env.reset()

        episode_reward = 0.0

        # Lists for episode-level diagnostics
        sum_latency_list = []
        avg_latency_list = []
        handover_list = []
        uav_power_idx_list = []
        node_loads_list = []
        mean_batt_list = []
        min_batt_list = []

        last_loss = 0.0
        last_mean_q = 0.0

        for t in range(cfg.max_steps_per_episode):
            # Epsilon-greedy action selection
            action = agent.select_action(state)

            # Environment transition
            next_state, reward, done, info = env.step(action)

            # Store transition in replay buffer
            agent.store_transition(state, action, reward, next_state, done)
            state = next_state

            # Accumulate reward and metrics
            episode_reward += reward
            sum_latency_list.append(info.get("sum_latency", np.nan))
            avg_latency_list.append(info.get("avg_latency", np.nan))
            handover_list.append(info.get("handover_count", 0))
            mean_batt_list.append(info.get("mean_uav_battery", np.nan))
            min_batt_list.append(info.get("min_uav_battery", np.nan))
            uav_power_idx_list.append(action)

            # Optional node load statistics
            if "node_loads" in info:
                node_loads_list.append(np.array(info["node_loads"], dtype=np.float32))

            # Start learning only after warm-up steps
            if global_step > cfg.start_learning_step:
                last_loss, last_mean_q = agent.update()
            else:
                last_loss, last_mean_q = 0.0, 0.0

            # Periodically update target network
            if global_step % cfg.target_update_interval == 0:
                agent.update_target_network()

            global_step += 1
            if done:
                break

        # Episode-level aggregation
        ep_sum_latency = float(np.nanmean(sum_latency_list)) if sum_latency_list else float("nan")
        ep_avg_latency = float(np.nanmean(avg_latency_list)) if avg_latency_list else float("nan")
        ep_handovers = int(np.sum(handover_list)) if handover_list else 0
        ep_mean_batt = float(np.nanmean(mean_batt_list)) if mean_batt_list else float("nan")
        ep_min_batt  = float(np.nanmin(min_batt_list)) if min_batt_list else float("nan")

        # Action usage distribution
        action_counts = np.bincount(np.array(uav_power_idx_list), minlength=env.action_space_n)
        action_frac = (action_counts / max(1, action_counts.sum())).tolist()

        # Mean node load over the episode
        mean_node_loads = None
        if len(node_loads_list) > 0:
            mean_node_loads = np.mean(np.stack(node_loads_list, axis=0), axis=0).tolist()

        # Log episode statistics
        logger.log(
            episode=ep,
            episode_reward=float(episode_reward),
            ep_sum_latency=ep_sum_latency,
            ep_avg_latency=ep_avg_latency,
            ep_handovers=ep_handovers,
            last_loss=float(last_loss),
            last_mean_q=float(last_mean_q),
            epsilon=float(agent._get_epsilon()),
            action_frac=action_frac,
            mean_node_loads=mean_node_loads,
            ep_mean_batt=ep_mean_batt,
            ep_min_batt=ep_min_batt,
        )

        # Update progress bar display
        pbar.set_postfix({
            "R": f"{episode_reward:.1f}",
            "sumLat": f"{ep_sum_latency:.1f}",
            "avgLat": f"{ep_avg_latency:.1f}",
            "HO": ep_handovers,
            "loss": f"{last_loss:.4f}",
            "eps": f"{agent._get_epsilon():.2f}",
        })

    history = logger.get()

    # Save plots
    os.makedirs(save_dir, exist_ok=True)
    plot_training_curves(
        history,
        save_dir=save_dir,
        uav_power_levels=getattr(env, "uav_power_levels", None),
        num_bs=getattr(env, "num_bs", None),
        num_uavs=getattr(env, "num_uavs", None),
    )

    return agent, history


def evaluate_dqn(env, agent, cfg, num_episodes=50, max_steps=None):
    # Use training episode length if not specified
    if max_steps is None:
        max_steps = cfg.max_steps_per_episode

    results = []
    for ep in range(num_episodes):
        s = env.reset()
        done = False
        t = 0

        ep_reward = 0.0
        sum_lat_list, avg_lat_list = [], []
        ho_list, action_list = [], []

        while not done:
            # Greedy action (epsilon = 0)
            a = agent.act_greedy(s)
            s, r, done, info = env.step(a)

            ep_reward += r
            t += 1

            sum_lat_list.append(info.get("sum_latency", np.nan))
            avg_lat_list.append(info.get("avg_latency", np.nan))
            ho_list.append(info.get("handover_count", 0))
            action_list.append(a)

            if t >= max_steps:
                break

        # Action distribution
        action_hist = np.bincount(np.array(action_list), minlength=env.action_space_n)
        action_frac = (action_hist / max(1, action_hist.sum())).tolist()

        results.append({
            "episode_reward": float(ep_reward),
            "mean_sum_latency": float(np.nanmean(sum_lat_list)),
            "mean_avg_latency": float(np.nanmean(avg_lat_list)),
            "total_handovers": int(np.sum(ho_list)),
            "action_frac": action_frac,
        })

    return results


def run_baselines(env, cfg, num_episodes=5):
    print("\n=== Baseline evaluation ===")

    # Simple baseline policies
    res_random = run_policy(env, policy_random, num_episodes=num_episodes, max_steps=cfg.max_steps_per_episode)
    res_low    = run_policy(env, make_policy_fixed(0), num_episodes=num_episodes, max_steps=cfg.max_steps_per_episode)
    res_mid    = run_policy(env, make_policy_fixed(min(1, env.action_space_n - 1)), num_episodes=num_episodes, max_steps=cfg.max_steps_per_episode)
    res_high   = run_policy(env, make_policy_fixed(env.action_space_n - 1), num_episodes=num_episodes, max_steps=cfg.max_steps_per_episode)

    # One-step greedy baseline (requires env.peek_step)
    if not hasattr(env, "peek_step"):
        print("Greedy-OneStep skipped: env.peek_step() not found. Please add snapshot/restore/peek_step to env.")
        res_greedy = None
    else:
        res_greedy = run_policy(env, policy_greedy_one_step, num_episodes=num_episodes, max_steps=cfg.max_steps_per_episode)

    # Print summaries
    summarize_results("Random", res_random)
    summarize_results("Fixed-L", res_low)
    summarize_results("Fixed-M", res_mid)
    summarize_results("Fixed-H", res_high)
    if res_greedy is not None:
        summarize_results("Greedy1", res_greedy)

    return {
        "random": res_random,
        "fixed_low": res_low,
        "fixed_mid": res_mid,
        "fixed_high": res_high,
        "greedy_one_step": res_greedy,
    }


def parse_args():
    # Parse scenario name from command line
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=list(SCENARIOS.keys()),
        help="Scenario name. e.g., urban or highway",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config()

    # Resolve scenario
    scenario = args.scenario if args.scenario is not None else cfg.scenario
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}. Available: {list(SCENARIOS.keys())}")

    cfg.scenario = scenario
    env_kwargs = dict(SCENARIOS[cfg.scenario])
    cfg.max_steps_per_episode = env_kwargs["episode_length"]

    # Train DQN
    env_train = MultiVehicularUAVEnv(**env_kwargs)
    save_dir = os.path.join("results", cfg.scenario)
    agent, history = train_dqn(env_train, cfg, save_dir=save_dir)

    # Evaluate DQN (greedy)
    env_eval_dqn = MultiVehicularUAVEnv(**env_kwargs)
    res_dqn = evaluate_dqn(env_eval_dqn, agent, cfg, num_episodes=50)

    # Evaluate baselines
    env_eval_base = MultiVehicularUAVEnv(**env_kwargs)
    baseline_results = run_baselines(env_eval_base, cfg, num_episodes=5)

    # Print DQN in baseline table format
    print("\n=== DQN evaluation (epsilon=0) ===")
    summarize_results("DQN", res_dqn)

    return {
        "scenario": cfg.scenario,
        "dqn": res_dqn,
        "baselines": baseline_results,
        "history": history,
    }


if __name__ == "__main__":
    main()
