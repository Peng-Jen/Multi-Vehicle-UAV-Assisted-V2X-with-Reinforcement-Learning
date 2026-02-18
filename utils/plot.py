import os
import numpy as np
import matplotlib.pyplot as plt


def _ensure_dir(path: str):
    # Create directory if it does not exist
    os.makedirs(path, exist_ok=True)


def _get_list(history, key, default=np.nan):
    # Extract a list of values for a given key from logger history
    # Missing keys are filled with default (NaN)
    return [h.get(key, default) for h in history]


def _has_any_key(history, key: str) -> bool:
    # Check whether the key appears in at least one history record
    return any(key in h for h in history)


def _all_nan(x) -> bool:
    # Check if all values are NaN (used to skip empty plots)
    arr = np.array(x, dtype=np.float32)
    return np.all(np.isnan(arr))


def _action_label(a_idx: int, uav_power_levels):
    # Generate readable label for each action (UAV power level)
    if uav_power_levels is None:
        return f"action {a_idx}"
    if 0 <= a_idx < len(uav_power_levels):
        return f"power x{uav_power_levels[a_idx]:.2f}"
    return f"action {a_idx}"


def _node_label(node_idx: int, num_bs, num_uavs):
    # Label node index as BS or UAV for plotting
    if num_bs is None or num_uavs is None:
        return f"node {node_idx}"
    if node_idx < num_bs:
        return f"BS{node_idx}"
    return f"UAV{node_idx - num_bs}"


def _smooth(x, w=20):
    """
    Moving average smoothing with edge correction.
    This avoids artificial drops near the beginning/end.
    """
    x = np.asarray(x, dtype=np.float32)
    if w <= 1 or len(x) < w:
        return x

    y = np.zeros_like(x)
    half = w // 2

    for i in range(len(x)):
        l = max(0, i - half)
        r = min(len(x), i + half + 1)
        y[i] = x[l:r].mean()

    return y


def plot_training_curves(history, save_dir="results", uav_power_levels=None, num_bs=None, num_uavs=None):
    """
    Plot and save training curves from SimpleLogger history.

    history: list of dicts, one per episode.
    Only available keys will be plotted.
    """
    _ensure_dir(save_dir)

    # Extract logged metrics
    episodes = _get_list(history, "episode", default=0)
    rewards = _get_list(history, "episode_reward")
    sum_lat = _get_list(history, "ep_sum_latency")
    avg_lat = _get_list(history, "ep_avg_latency")
    handovers = _get_list(history, "ep_handovers", default=0)
    epsilons = _get_list(history, "epsilon")
    losses = _get_list(history, "last_loss")

    # Episode reward curve
    plt.figure()
    plt.plot(episodes, _smooth(rewards))
    plt.xlabel("Episode")
    plt.ylabel("Episode Reward")
    plt.title("Training Reward")
    plt.savefig(os.path.join(save_dir, "reward.png"), bbox_inches="tight", dpi=200)
    plt.close()

    # Sum latency per episode
    plt.figure()
    plt.plot(episodes, _smooth(sum_lat))
    plt.xlabel("Episode")
    plt.ylabel("Mean Sum Latency (per episode)")
    plt.title("System Sum Latency")
    plt.savefig(os.path.join(save_dir, "sum_latency.png"), bbox_inches="tight", dpi=200)
    plt.close()

    # Average latency per episode
    plt.figure()
    plt.plot(episodes, _smooth(avg_lat))
    plt.xlabel("Episode")
    plt.ylabel("Mean Avg Latency (per episode)")
    plt.title("Average Latency")
    plt.savefig(os.path.join(save_dir, "avg_latency.png"), bbox_inches="tight", dpi=200)
    plt.close()

    # Handover count
    plt.figure()
    plt.plot(episodes, _smooth(handovers))
    plt.xlabel("Episode")
    plt.ylabel("Total Handovers (per episode)")
    plt.title("Handover Count")
    plt.savefig(os.path.join(save_dir, "handover.png"), bbox_inches="tight", dpi=200)
    plt.close()

    # Epsilon schedule (if logged)
    if not _all_nan(epsilons):
        plt.figure()
        plt.plot(episodes, epsilons)
        plt.xlabel("Episode")
        plt.ylabel("Epsilon")
        plt.title("Exploration Schedule")
        plt.savefig(os.path.join(save_dir, "epsilon.png"), bbox_inches="tight", dpi=200)
        plt.close()

    # DQN loss curve (last update per episode)
    if not _all_nan(losses):
        plt.figure()
        plt.plot(episodes, losses)
        plt.xlabel("Episode")
        plt.ylabel("Last Loss (per episode)")
        plt.title("DQN Loss")
        plt.savefig(os.path.join(save_dir, "loss.png"), bbox_inches="tight", dpi=200)
        plt.close()

    # Action (UAV power) usage over training
    action_frac = [h.get("action_frac", None) for h in history]
    if all(a is not None for a in action_frac):
        A = np.array(action_frac, dtype=np.float32)  # [episodes, action_dim]
        plt.figure()
        for a in range(A.shape[1]):
            plt.plot(
                episodes,
                _smooth(A[:, a], w=30),
                label=_action_label(a, uav_power_levels),
            )
        plt.xlabel("Episode")
        plt.ylabel("Action Fraction")
        plt.title("UAV Power Policy Usage")
        plt.legend(loc="best")
        plt.savefig(os.path.join(save_dir, "policy_action_fraction.png"), bbox_inches="tight", dpi=200)
        plt.close()

    # Mean node load trend (BS + UAV)
    mean_node_loads = [h.get("mean_node_loads", None) for h in history]
    if any(m is not None for m in mean_node_loads):
        first = next(m for m in mean_node_loads if m is not None)
        dim = len(first)

        # Build [episodes, nodes] array with NaN padding
        M = np.full((len(history), dim), np.nan, dtype=np.float32)
        for i, m in enumerate(mean_node_loads):
            if m is None:
                continue
            M[i, :] = np.array(m, dtype=np.float32)

        plt.figure()
        for j in range(dim):
            plt.plot(episodes, _smooth(M[:, j]), label=_node_label(j, num_bs, num_uavs))
        plt.xlabel("Episode")
        plt.ylabel("Mean Load (vehicles)")
        plt.title("Mean Node Load")
        plt.legend(loc="best")
        plt.savefig(os.path.join(save_dir, "mean_node_loads.png"), bbox_inches="tight", dpi=200)
        plt.close()

    # UAV battery statistics
    # Plotted only if at least one battery-related key exists
    if (
        _has_any_key(history, "ep_mean_batt")
        or _has_any_key(history, "ep_min_batt")
        or _has_any_key(history, "ep_max_batt")
    ):
        mean_b = np.array(_get_list(history, "ep_mean_batt"), dtype=np.float32)
        min_b  = np.array(_get_list(history, "ep_min_batt"), dtype=np.float32)
        max_b  = np.array(_get_list(history, "ep_max_batt"), dtype=np.float32)

        # (a) Mean / min / max battery curves
        plt.figure()
        drawn = False
        if not np.all(np.isnan(mean_b)):
            plt.plot(episodes, _smooth(mean_b), label="mean_uav_battery")
            drawn = True
        if not np.all(np.isnan(min_b)):
            plt.plot(episodes, _smooth(min_b), label="min_uav_battery")
            drawn = True
        if not np.all(np.isnan(max_b)):
            plt.plot(episodes, _smooth(max_b), label="max_uav_battery")
            drawn = True

        plt.xlabel("Episode")
        plt.ylabel("Battery (0~1)")
        plt.title("UAV Battery Statistics")
        if drawn:
            plt.legend(loc="best")
        plt.savefig(os.path.join(save_dir, "battery.png"), bbox_inches="tight", dpi=200)
        plt.close()

        # (b) Mean–min battery gap (highlights imbalance)
        if not (np.all(np.isnan(mean_b)) or np.all(np.isnan(min_b))):
            gap = mean_b - min_b
            plt.figure()
            plt.plot(episodes, _smooth(gap))
            plt.xlabel("Episode")
            plt.ylabel("mean - min battery")
            plt.title("Battery Dispersion")
            plt.savefig(os.path.join(save_dir, "battery_gap.png"), bbox_inches="tight", dpi=200)
            plt.close()
