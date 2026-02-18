import math
import numpy as np
from typing import Dict, Any, Tuple, List

from .topology import Node, Vehicle


class MultiVehicularUAVEnv:
    """
    Multi-vehicle, multi-UAV, multi-BS environment.

    RL action:
      - A single global UAV power level (discrete).

    Vehicle association:
      - Deterministic, per-vehicle association to node with max effective SNR.

    Battery model:
      - Continuous battery in [0,1]
      - Battery affects effective UAV transmit power smoothly (no hard cutoff)

    Reward:
      - Negative latency + handover + power cost (+ optional battery penalty)
      - Normalized per vehicle for stable DQN training
    """

    def __init__(
        self,
        # Scenario scale
        num_vehicles: int = 20,
        num_bs: int = 3,
        num_uavs: int = 2,

        # Time and mobility
        road_length: float = 2000.0,
        dt: float = 1.0,
        episode_length: int = 200,
        vehicle_speed_min: float = 15.0,
        vehicle_speed_max: float = 30.0,

        # Channel parameters
        tx_power_bs: float = 1.0,
        tx_power_uav_base: float = 0.7,
        pathloss_alpha_bs: float = 2.0,
        pathloss_alpha_uav: float = 1.7,
        eps: float = 1e-6,

        # RL action space
        uav_power_levels: List[float] = None,

        # Capacity constraints
        bs_capacity: int = 30,
        uav_capacity: int = 12,

        # Cost terms
        handover_penalty: float = 0.2,
        uav_power_cost_weight: float = 0.0,

        # Battery parameters
        uav_init_battery: float = 1.0,
        uav_battery_idle_drain: float = 1e-4,
        uav_battery_power_drain: float = 3e-4,
        uav_battery_min: float = 0.05,
        battery_penalty: float = 0.0,

        # Channel randomness
        fading_std: float = 0.0,
        seed: int = 42,
    ):
        # RNG for reproducibility
        self.rng = np.random.default_rng(seed)

        # Scenario size
        self.num_vehicles = int(num_vehicles)
        self.num_bs = int(num_bs)
        self.num_uavs = int(num_uavs)

        # Episode control
        self.road_length = float(road_length)
        self.dt = float(dt)
        self.episode_length = int(episode_length)
        self.current_step = 0

        # Vehicle mobility
        self.vehicle_speed_min = float(vehicle_speed_min)
        self.vehicle_speed_max = float(vehicle_speed_max)

        # Channel model
        self.tx_power_bs = float(tx_power_bs)
        self.tx_power_uav_base = float(tx_power_uav_base)
        self.pathloss_alpha_bs = float(pathloss_alpha_bs)
        self.pathloss_alpha_uav = float(pathloss_alpha_uav)
        self.eps = float(eps)
        self.fading_std = float(fading_std)

        # Discrete UAV power control (global)
        if uav_power_levels is None:
            uav_power_levels = [0.5, 1.0, 1.5]
        self.uav_power_levels = list(map(float, uav_power_levels))
        self.uav_power_level_idx = min(1, len(self.uav_power_levels) - 1)

        # Capacity limits
        self.bs_capacity = int(bs_capacity)
        self.uav_capacity = int(uav_capacity)

        # Reward weights
        self.handover_penalty = float(handover_penalty)
        self.uav_power_cost_weight = float(uav_power_cost_weight)

        # UAV battery state
        self.uav_init_battery = float(uav_init_battery)
        self.uav_battery_idle_drain = float(uav_battery_idle_drain)
        self.uav_battery_power_drain = float(uav_battery_power_drain)
        self.uav_battery_min = float(uav_battery_min)
        self.battery_penalty = float(battery_penalty)

        # Initialize nodes and vehicles
        self.bs_nodes: List[Node] = self._init_bs_nodes(self.num_bs)
        self.uav_nodes: List[Node] = self._init_uav_nodes(self.num_uavs)
        self.vehicles: List[Vehicle] = self._init_vehicles(self.num_vehicles)

        # Per-UAV battery vector
        self.uav_batteries = np.full((self.num_uavs,), self.uav_init_battery, dtype=np.float32)

        # Track previous associations for handover counting
        self.prev_assignments = np.full((self.num_vehicles,), -1, dtype=np.int32)

    # Gym-like API
    @property
    def action_space_n(self) -> int:
        return len(self.uav_power_levels)

    @property
    def state_dim(self) -> int:
        """
        Aggregated state (fixed dim):
          distances: mean/min nearest BS, mean/min nearest UAV  -> 4
          load ratios: mean load ratio BS, mean load ratio UAV  -> 2
          battery: mean battery, min battery (across UAVs)      -> 2
          last action: one-hot power level                      -> A
          time: normalized t                                    -> 1
        """
        return 4 + 2 + 2 + len(self.uav_power_levels) + 1

    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.vehicles = self._init_vehicles(self.num_vehicles)
        self.prev_assignments[:] = -1
        self.uav_power_level_idx = min(1, len(self.uav_power_levels) - 1)
        self.uav_batteries[:] = self.uav_init_battery
        return self._get_state(assignments=None)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.current_step += 1
        self.uav_power_level_idx = int(action)

        # battery drain
        power_mult = float(self.uav_power_levels[self.uav_power_level_idx])
        drain = self.uav_battery_idle_drain + self.uav_battery_power_drain * (power_mult ** 2)

        # all UAVs share the same chosen power level => all drain equally (simple)
        self.uav_batteries -= float(drain)
        self.uav_batteries = np.clip(self.uav_batteries, 0.0, 1.0)

        # move vehicles
        for v in self.vehicles:
            v.step(self.dt, self.road_length)

        # association
        assignments, snrs = self._associate_all_vehicles()

        # load / capacity
        node_loads = self._compute_node_loads(assignments)
        node_caps = self._node_capacities()

        # latency
        latencies = self._compute_latencies(assignments, snrs, node_loads, node_caps)

        # handovers
        handovers = (assignments != self.prev_assignments) & (self.prev_assignments != -1)
        handover_count = int(handovers.sum())

        # reward
        sum_latency = float(latencies.sum())
        avg_latency = sum_latency / max(1, self.num_vehicles)

        # power cos
        power_cost = self.uav_power_cost_weight * power_mult
        power_cost_scaled = float(power_cost) / max(1, self.num_vehicles)

        handover_rate = float(handover_count) / max(1, self.num_vehicles)

        # optional battery penalty: penalize low battery (smooth)
        mean_b = float(np.mean(self.uav_batteries)) if self.num_uavs > 0 else 0.0
        min_b = float(np.min(self.uav_batteries)) if self.num_uavs > 0 else 0.0
        
        # "low battery severity" in [0,1]
        low_severity = max(0.0, (self.uav_battery_min - min_b) / (self.uav_battery_min + self.eps))

        reward = (
            - avg_latency
            - self.handover_penalty * handover_rate
            - power_cost_scaled
            - self.battery_penalty * low_severity
        )

        # update prev assignments
        self.prev_assignments = assignments.copy()

        # done
        done = self.current_step >= self.episode_length

        # next state
        next_state = self._get_state(assignments=assignments)

        info = {
            "sum_latency": sum_latency,
            "avg_latency": float(np.mean(latencies)),
            "handover_count": handover_count,
            "handover_rate": float(handover_rate),
            "uav_power_multiplier": float(power_mult),
            "power_cost": float(power_cost_scaled),  # scaled version (per-vehicle)
            "node_loads": node_loads,
            "node_caps": node_caps,
            "uav_batteries": self.uav_batteries.copy(),
            "mean_uav_battery": mean_b,
            "min_uav_battery": min_b,
            "battery_drain": float(drain),
        }

        return next_state, float(reward), done, info

    # initialization helpers
    def _init_bs_nodes(self, k: int) -> List[Node]:
        bs = []
        if k == 1:
            xs = [self.road_length / 2.0]
        else:
            xs = np.linspace(0.0, self.road_length, k).tolist()
        for x in xs:
            bs.append(Node(x=float(x), y=120.0, z=0.0))
        return bs

    def _init_uav_nodes(self, m: int) -> List[Node]:
        uavs = []
        altitude = 200.0
        if m == 1:
            xs = [self.road_length / 2.0]
        else:
            xs = np.linspace(self.road_length * 0.25, self.road_length * 0.75, m).tolist()
        for x in xs:
            uavs.append(Node(x=float(x), y=0.0, z=altitude))
        return uavs

    def _init_vehicles(self, n: int) -> List[Vehicle]:
        return [
            Vehicle.random_vehicle(
                road_length=self.road_length,
                speed_min=self.vehicle_speed_min,
                speed_max=self.vehicle_speed_max,
                y=0.0
            )
            for _ in range(n)
        ]

    # association
    def _distance(self, v: Vehicle, node: Node) -> float:
        dx = v.x - node.x
        dy = v.y - node.y
        dz = 0.0 - node.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _snr_bs(self, d: float) -> float:
        return self.tx_power_bs / (d ** self.pathloss_alpha_bs + self.eps)

    def _battery_factor(self, uav_local_idx: int) -> float:
        """
        Smooth battery factor in [0,1]:
          b <= b_min  => 0
          b >= 1      => ~1
        """
        if self.num_uavs <= 0:
            return 0.0
        b = float(self.uav_batteries[uav_local_idx])
        # map [b_min, 1] -> [0, 1]
        denom = (1.0 - self.uav_battery_min) + self.eps
        x = (b - self.uav_battery_min) / denom
        return float(np.clip(x, 0.0, 1.0))

    def _snr_uav(self, d: float, uav_local_idx: int) -> float:
        power_mult = float(self.uav_power_levels[self.uav_power_level_idx])
        effective_power = self.tx_power_uav_base * power_mult

        # effective power scaled by battery factor
        b_factor = self._battery_factor(uav_local_idx)
        effective_power *= b_factor

        return effective_power / (d ** self.pathloss_alpha_uav + self.eps)

    def _apply_fading(self, snr: float) -> float:
        if self.fading_std <= 0.0:
            return snr
        z = 1.0 + self.rng.normal(0.0, self.fading_std)
        z = max(0.05, z)
        return snr * z

    def _associate_all_vehicles(self) -> Tuple[np.ndarray, np.ndarray]:
        total_nodes = self.num_bs + self.num_uavs
        assignments = np.zeros((self.num_vehicles,), dtype=np.int32)
        chosen_snrs = np.zeros((self.num_vehicles,), dtype=np.float32)

        for i, v in enumerate(self.vehicles):
            best_idx = 0
            best_snr = -1.0

            # BS
            for b_idx, bs in enumerate(self.bs_nodes):
                d = self._distance(v, bs)
                snr = self._apply_fading(self._snr_bs(d))
                if snr > best_snr:
                    best_snr = snr
                    best_idx = b_idx

            # UAV
            for u_local_idx, uav in enumerate(self.uav_nodes):
                d = self._distance(v, uav)
                snr = self._apply_fading(self._snr_uav(d, u_local_idx))
                node_idx = self.num_bs + u_local_idx
                if snr > best_snr:
                    best_snr = snr
                    best_idx = node_idx

            assignments[i] = best_idx
            chosen_snrs[i] = best_snr

        assert assignments.min() >= 0 and assignments.max() < total_nodes
        return assignments, chosen_snrs

    def _node_capacities(self) -> np.ndarray:
        return np.array(
            [self.bs_capacity] * self.num_bs + [self.uav_capacity] * self.num_uavs,
            dtype=np.float32
        )

    def _compute_node_loads(self, assignments: np.ndarray) -> np.ndarray:
        total_nodes = self.num_bs + self.num_uavs
        loads = np.zeros((total_nodes,), dtype=np.int32)
        for a in assignments:
            loads[int(a)] += 1
        return loads

    def _compute_latencies(
        self,
        assignments: np.ndarray,
        chosen_snrs: np.ndarray,
        node_loads: np.ndarray,
        node_caps: np.ndarray
    ) -> np.ndarray:
        base = 1.0 / (chosen_snrs + self.eps)

        ratio = node_loads.astype(np.float32) / (node_caps + self.eps)
        load_factor_per_node = 1.0 + ratio ** 2

        lat = np.zeros((self.num_vehicles,), dtype=np.float32)
        for i in range(self.num_vehicles):
            node_idx = int(assignments[i])
            lat[i] = base[i] * load_factor_per_node[node_idx]
        return lat

    # state
    def _get_state(self, assignments: np.ndarray | None) -> np.ndarray:
        nearest_bs = []
        nearest_uav = []
        for v in self.vehicles:
            d_bs = min(self._distance(v, bs) for bs in self.bs_nodes) if self.bs_nodes else self.road_length
            d_uav = min(self._distance(v, u) for u in self.uav_nodes) if self.uav_nodes else self.road_length
            nearest_bs.append(d_bs)
            nearest_uav.append(d_uav)

        nearest_bs = np.array(nearest_bs, dtype=np.float32)
        nearest_uav = np.array(nearest_uav, dtype=np.float32)

        mean_d_bs = float(nearest_bs.mean())
        min_d_bs = float(nearest_bs.min())
        mean_d_uav = float(nearest_uav.mean())
        min_d_uav = float(nearest_uav.min())

        if assignments is None:
            mean_load_bs = 0.0
            mean_load_uav = 0.0
        else:
            loads = self._compute_node_loads(assignments).astype(np.float32)
            caps = self._node_capacities()
            ratios = loads / (caps + self.eps)

            bs_ratios = ratios[:self.num_bs] if self.num_bs > 0 else np.array([0.0], dtype=np.float32)
            uav_ratios = ratios[self.num_bs:] if self.num_uavs > 0 else np.array([0.0], dtype=np.float32)

            mean_load_bs = float(bs_ratios.mean()) if len(bs_ratios) else 0.0
            mean_load_uav = float(uav_ratios.mean()) if len(uav_ratios) else 0.0

        mean_b = float(np.mean(self.uav_batteries)) if self.num_uavs > 0 else 0.0
        min_b  = float(np.min(self.uav_batteries)) if self.num_uavs > 0 else 0.0

        onehot = np.zeros((len(self.uav_power_levels),), dtype=np.float32)
        onehot[self.uav_power_level_idx] = 1.0

        t_norm = float(self.current_step / max(1, self.episode_length))

        state = np.array(
            [
                mean_d_bs, min_d_bs, mean_d_uav, min_d_uav,
                mean_load_bs, mean_load_uav,
                mean_b, min_b,
                *onehot,
                t_norm
            ],
            dtype=np.float32
        )
        return state

    # snapshot (greedy oracle)
    def snapshot(self) -> dict:
        veh_state = [(v.x, v.y, v.speed) for v in self.vehicles]
        snap = {
            "current_step": self.current_step,
            "uav_power_level_idx": self.uav_power_level_idx,
            "prev_assignments": self.prev_assignments.copy(),
            "vehicles": veh_state,
            "uav_batteries": self.uav_batteries.copy(),
            "rng_state": self.rng.bit_generator.state,
        }
        return snap

    def restore(self, snap: dict) -> None:
        self.current_step = snap["current_step"]
        self.uav_power_level_idx = snap["uav_power_level_idx"]
        self.prev_assignments = snap["prev_assignments"].copy()

        for v, (x, y, spd) in zip(self.vehicles, snap["vehicles"]):
            v.x = float(x)
            v.y = float(y)
            v.speed = float(spd)

        self.uav_batteries = snap["uav_batteries"].copy()
        self.rng.bit_generator.state = snap["rng_state"]

    def peek_step(self, action: int):
        snap = self.snapshot()
        _next_state, reward, done, info = self.step(action)
        self.restore(snap)
        return reward, info, done
