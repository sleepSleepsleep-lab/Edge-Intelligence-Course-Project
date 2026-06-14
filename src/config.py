import torch
import numpy as np

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Color palette
COLORS = {
    'green':  '#71C58B',  # (113, 197, 139)
    'red':    '#EF8979',  # (239, 137, 121)
    'teal':   '#8DCCC2',  # (141, 204, 194)
    'gold':   '#EAC49A',  # (234, 196, 154)
    'purple': '#8A6C87',  # (138, 108, 135)
}
COLORS_RGB = {
    'green':  (113/255, 197/255, 139/255),
    'red':    (239/255, 137/255, 121/255),
    'teal':   (141/255, 204/255, 194/255),
    'gold':   (234/255, 196/255, 154/255),
    'purple': (138/255, 108/255, 135/255),
}
DPI = 800

# System parameters
NUM_USERS = 8
NUM_EDGE_SERVERS = 4
NUM_CLOUD = 1

# Communication
BANDWIDTH = 10e6       # 10 MHz per sub-channel
NOISE_POWER = 1e-9     # -60 dBm
TX_POWER_USER = 0.2    # 200 mW
TX_POWER_ES = 1.0      # 1 W

# Computation (CPU cycles/s)
F_LOCAL = [1.0e9, 1.5e9, 0.8e9, 1.2e9, 1.0e9, 1.3e9, 0.9e9, 1.1e9]  # per user
F_EDGE = [10e9, 8e9, 12e9, 9e9]  # per edge server
F_CLOUD = 100e9

# Task parameters
TASK_DATA_MIN = 0.5e6   # 0.5 MB
TASK_DATA_MAX = 5e6     # 5 MB
TASK_CYCLES_PER_BIT = [500, 1500]  # CPU cycles per bit
TASK_DEADLINE_MIN = 0.5  # 0.5 s
TASK_DEADLINE_MAX = 3.0  # 3.0 s

# Energy coefficients
KAPPA_LOCAL = 1e-27  # effective switched capacitance
P_IDLE = 0.05        # idle power (W)

# DRL hyperparameters
LR_ACTOR = 1e-4
LR_CRITIC = 3e-4
GAMMA = 0.99
TAU = 0.005
BUFFER_CAPACITY = 100000
BATCH_SIZE = 128
MAX_EPISODES = 1000
MAX_STEPS = 200
HIDDEN_DIM = 256

# State/Action dimensions
STATE_DIM = NUM_USERS * 4 + NUM_EDGE_SERVERS * 2  # per-user task info + per-server load
ACTION_DIM = NUM_USERS * 2  # per-user: (offloaded_ratio, server_choice)
