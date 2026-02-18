class Config:
    # Scenario name used to select environment parameters
    scenario = "urban"  # default setting

    # Training control
    num_episodes = 500              # Total number of training episodes
    max_steps_per_episode = None    # If None, use scenario-defined episode length

    # DQN hyperparameters
    gamma = 0.99                    # Discount factor
    lr = 1e-3                       # Learning rate
    batch_size = 64                 # Mini-batch size for replay sampling
    replay_buffer_size = 100_000    # Maximum replay buffer capacity
    start_learning_step = 1_000     # Delay before starting gradient updates
    target_update_interval = 1_000  # Target network update frequency (steps)

    # Epsilon-greedy exploration schedule
    epsilon_start = 1.0             # Initial exploration rate
    epsilon_end = 0.05              # Minimum exploration rate
    epsilon_decay_steps = 50_000    # Steps to anneal epsilon linearly


# Scenario-specific environment parameters
SCENARIOS = {
    "urban": dict(
        # Network scale
        num_vehicles=60,
        num_bs=6,
        num_uavs=3,

        # Mobility and time settings
        road_length=1200.0,
        dt=1.0,                      # Time step duration
        episode_length=200,
        vehicle_speed_min=6.0,
        vehicle_speed_max=14.0,

        # Channel and transmission parameters
        tx_power_bs=1.0,
        tx_power_uav_base=0.55,
        pathloss_alpha_bs=2.2,
        pathloss_alpha_uav=1.95,
        fading_std=0.05,

        # Association capacity constraints
        bs_capacity=25,
        uav_capacity=10,

        # UAV power control
        uav_power_levels=[0.6, 1.0, 1.4, 1.8],
        handover_penalty=0.3,        # Cost for switching serving nodes
        uav_power_cost_weight=2e5,   # Weight for UAV power consumption in reward

        # UAV battery model
        uav_init_battery=1.0,
        uav_battery_idle_drain=1e-4,
        uav_battery_power_drain=4e-4,
        uav_battery_min=0.10,
        battery_penalty=0.15,        # Penalty when battery is critically low
    ),

    "highway": dict(
        # Network scale
        num_vehicles=25,
        num_bs=3,
        num_uavs=2,

        # Mobility and time settings
        road_length=3000.0,
        dt=1.0,
        episode_length=250,
        vehicle_speed_min=22.0,
        vehicle_speed_max=36.0,

        # Channel and transmission parameters
        tx_power_bs=1.0,
        tx_power_uav_base=0.75,
        pathloss_alpha_bs=2.0,
        pathloss_alpha_uav=1.75,
        fading_std=0.02,

        # Association capacity constraints
        bs_capacity=40,
        uav_capacity=12,

        # UAV power control
        uav_power_levels=[0.6, 1.0, 1.4, 1.8],
        handover_penalty=0.2,
        uav_power_cost_weight=8e4,

        # UAV battery model
        uav_init_battery=1.0,
        uav_battery_idle_drain=1e-4,
        uav_battery_power_drain=6e-4,
        uav_battery_min=0.10,
        battery_penalty=0.15,
    ),
}
