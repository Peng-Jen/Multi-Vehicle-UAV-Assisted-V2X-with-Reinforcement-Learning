import numpy as np


def run_policy(env, policy_fn, num_episodes=50, max_steps=None, seed=0):
    # Run a given (non-learning) policy for evaluation
    rng = np.random.default_rng(seed)
    results = []

    for ep in range(num_episodes):
        s = env.reset()
        done = False
        t = 0

        ep_reward = 0.0
        sum_lat_list, avg_lat_list = [], []
        ho_list, action_list = [], []

        while not done:
            # Select action using the provided policy function
            a = policy_fn(env, s, rng)
            s, r, done, info = env.step(a)

            ep_reward += r
            t += 1

            # Collect evaluation metrics from env info
            sum_lat_list.append(info.get("sum_latency", np.nan))
            avg_lat_list.append(info.get("avg_latency", np.nan))
            ho_list.append(info.get("handover_count", 0))
            action_list.append(a)

            if max_steps is not None and t >= max_steps:
                break

        # Compute per-episode action distribution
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

# Simple baselines
def policy_random(env, state, rng):
    # Uniformly random action
    return int(rng.integers(0, env.action_space_n))


def make_policy_fixed(action_idx):
    # Always return a fixed action
    def _policy(env, state, rng):
        return int(action_idx)
    return _policy


# Strong greedy baseline (true one-step lookahead)
def policy_greedy_one_step(env, state, rng):
    """
    One-step greedy policy using full action sweep.

    Requires env.peek_step(action), which evaluates an action
    without changing the environment state.
    """
    best_a = 0
    best_cost = float("inf")

    for a in range(env.action_space_n):
        reward, info, done = env.peek_step(a)

        # Extract immediate cost components from env info
        sum_latency = float(info.get("sum_latency", 0.0))
        handovers = float(info.get("handover_count", 0.0))
        power_cost = float(info.get("power_cost", 0.0))  # optional term

        # Immediate cost (aligned with env reward definition)
        cost = sum_latency + env.handover_penalty * handovers + power_cost

        if cost < best_cost:
            best_cost = cost
            best_a = a

    return int(best_a)


def summarize_results(name, res):
    # Print aggregated evaluation results in a compact table row
    import numpy as np
    print(
        f"{name:>10s} | "
        f"reward={np.mean([r['episode_reward'] for r in res]):.3f} | "
        f"sumLat={np.mean([r['mean_sum_latency'] for r in res]):.3f} | "
        f"avgLat={np.mean([r['mean_avg_latency'] for r in res]):.3f} | "
        f"HO={np.mean([r['total_handovers'] for r in res]):.3f}"
    )
