# Multi-Vehicle UAV-Assisted V2X with Reinforcement Learning

## Overview

This project studies UAV-assisted vehicular networks (V2X) under different deployment scenarios (urban dense vs. highway sparse).
We model a system with multiple vehicles, multiple ground base stations (BS), and multiple UAVs, where vehicles dynamically associate with the best node based on wireless channel conditions.

A Deep Q-Network (DQN) agent learns a global UAV power control policy that balances:
- end-to-end latency,
- handover stability,
- **UAV energy/battery budget (long-term constraint)**,
- instantaneous power cost.

The project also includes several strong heuristic baselines for comparison.

---

## Problem Setting

- Multiple vehicles move along a road segment.
- Vehicles connect to either ground base stations (BS) or UAVs.
- Association is deterministic: each vehicle selects the node with the highest effective SNR.
- The RL agent controls a **global UAV transmit power level** (discrete).
- **Each UAV has a battery level that decays over time; low battery smoothly reduces the UAV’s effective transmit power, creating a long-term trade-off between latency reduction and energy sustainability.**

---

## Channel and Battery Model

For BS links, the SNR follows a simplified path-loss model:

$$
\mathrm{SNR}_{\mathrm{BS}}(d) = \frac{P_{\mathrm{BS}}}{d^{\alpha_{\mathrm{BS}}} + \varepsilon}.
$$



For UAV links, the effective transmit power is scaled by a **battery factor** $f(b)\in[0,1]$:

$$
\mathrm{SNR}_{\mathrm{UAV}}(d,b) = \frac{P_{\mathrm{UAV}} \cdot f(b)}{d^{\alpha_{\mathrm{UAV}}} + \varepsilon},
$$

where $b\in[0,1]$ is the UAV battery level. The battery decays every step and lower battery reduces $f(b)$, which weakens UAV links over time.

---

## Latency Model

For each vehicle,
- Base latency is inversely proportional to SNR:
  
$$
\text{base\\_latency}_i = \frac{1}{\text{SNR}_i + \varepsilon}
$$

- Congestion is modeled via a quadratic load factor:

$$
\text{latency} = \frac{1}{\text{SNR}} \times \left(1 + \left(\frac{\text{load}}{\text{capacity}}\right)^2\right)
$$

- Final latency:

$$
\text{latency}_i = \text{base\\_latency}_i\times\text{load\\_factor}
$$

This creates realistic competition between BSs and UAVs.

---

## Reward Function

The agent maximizes a per-vehicle normalized reward:

$$
R = - \mathrm{avg\\_latency}
    - \lambda_h \cdot \mathrm{handover\\_rate}
    - \mathrm{power\\_cost\\_scaled}
    - \lambda_b \cdot \mathrm{low\\_severity}.
$$

Where:
- $\mathrm{avg\\_ latency} = \frac{1}{N}\sum_{i=1}^{N}\mathrm{latency}_i$ is the mean latency across vehicles.
- $\mathrm{handover\\_rate} = \frac{1}{N}\cdot(\\#\text{handovers})$ is the number of handovers per vehicle.
- $\mathrm{power\\_cost\\_scaled} = \frac{p}{N}\cdot\lambda_p$ is the per-vehicle scaled instantaneous power cost, where
  - $p$ is the chosen UAV power multiplier (discrete action),
  - $\lambda_p$ corresponds to `uav_power_cost_weight` in code.
- $\mathrm{low\\_ severity}$ is a smooth battery shortage penalty based on the minimum UAV battery:
  
$$
\mathrm{low\\_severity}=\max\left(0,\frac{b_{\min}-\min_j b_j}{b_{\min}+\varepsilon}\right),
$$

where $b_j\in[0,1]$ is UAV $j$'s battery level and $b_{\min}$ is the minimum battery threshold (`uav_battery_min`).
- $\lambda_h$ corresponds to `handover_penalty`, and $\lambda_b$ corresponds to `battery_penalty`.

This reward creates a long-term trade-off: higher UAV power can reduce latency in the short term but drains battery faster, which weakens future UAV links and may increase latency later.

---

## Scenarios

- **Urban Dense**: high congestion, strong BS coverage, moderate UAV usage
- **Highway Sparse**: low congestion, coverage gaps, UAV-dominant communication

---

## Baselines

- Random UAV power
- Fixed Low / Medium / High UAV power
- Greedy one-step latency minimization (oracle baseline)

---

## Code Structure
```
.
├── env/
│   ├── vehicular_env.py
│   └── topology.py
├── agent/
│   └── dqn_agent.py
├── utils/
│   ├── baselines.py
│   ├── logger.py
│   └── plot.py
├── config.py
├── main_train.py
└── results/
```

### How to Run
```
python main_train.py --scenario <urban>/<highway>
```

Results (training curves and evaluation plots) will be saved under `results/<scenario>/`.

## Notes

This project is intended as:
- a **course final project** for **Advanced Wireless Networking**, National Taiwan University, and
- a reproducible RL side project demonstrating system-level decision making in wireless networks.
