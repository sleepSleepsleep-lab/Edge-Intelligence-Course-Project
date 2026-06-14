import numpy as np
from config import *


class MECEnvironment:
    def __init__(self, num_users=NUM_USERS, num_servers=NUM_EDGE_SERVERS):
        self.K = num_users
        self.M = num_servers
        self.state_dim = self.K * 4 + self.M * 2
        self.action_dim = self.K * 2

        if self.K <= len(F_LOCAL):
            self.f_local = np.array(F_LOCAL[:self.K])
        else:
            rng = np.random.RandomState(self.K)
            self.f_local = rng.uniform(0.8e9, 1.8e9, self.K)
        if self.M <= len(F_EDGE):
            self.f_edge = np.array(F_EDGE[:self.M])
        else:
            rng = np.random.RandomState(self.M)
            self.f_edge = rng.uniform(7e9, 15e9, self.M)
        self.reset()

    def reset(self):
        self.step_count = 0
        self.tasks = []
        for k in range(self.K):
            D = np.random.uniform(TASK_DATA_MIN, TASK_DATA_MAX)
            C = D * np.random.uniform(*TASK_CYCLES_PER_BIT)
            tau = np.random.uniform(TASK_DEADLINE_MIN, TASK_DEADLINE_MAX)
            self.tasks.append({'D': D, 'C': C, 'tau': tau, 'priority': np.random.choice([1, 2, 3], p=[0.5, 0.3, 0.2])})

        self.channels = np.random.rayleigh(1.0, (self.K, self.M)) * 1e-6
        self.server_load = np.zeros(self.M)
        return self._get_state()

    def _get_state(self):
        state = []
        for k in range(self.K):
            t = self.tasks[k]
            state.extend([t['D'] / TASK_DATA_MAX, t['C'] / (TASK_DATA_MAX * TASK_CYCLES_PER_BIT[1]),
                          t['tau'] / TASK_DEADLINE_MAX, t['priority'] / 3.0])
        for m in range(self.M):
            state.extend([self.server_load[m] / self.f_edge[m], min(self.channels[:, m]) / 1e-5])
        return np.array(state, dtype=np.float32)

    def step(self, action):
        action = action.reshape(self.K, 2)
        total_energy = 0.0
        total_latency = 0.0
        success_count = 0
        priority_bonus = 0.0

        es_load = np.zeros(self.M)
        es_task_count = np.zeros(self.M)

        for k in range(self.K):
            t = self.tasks[k]
            alpha = np.clip(action[k, 0], 0.01, 1.0)
            server_idx = int(np.clip(np.floor(action[k, 1] * self.M), 0, self.M - 1))

            # Local computation
            local_cycles = alpha * t['C']
            local_time = local_cycles / self.f_local[k]
            local_energy = KAPPA_LOCAL * self.f_local[k] ** 2 * local_cycles

            # Offloaded computation
            off_cycles = (1 - alpha) * t['C']
            off_data = (1 - alpha) * t['D']
            h = self.channels[k, server_idx]
            rate = BANDWIDTH * np.log2(1 + TX_POWER_USER * h / NOISE_POWER)
            tx_time = off_data / (rate + 1e-9)
            tx_energy = TX_POWER_USER * tx_time

            comp_time = off_cycles / (self.f_edge[server_idx] / max(1, es_task_count[server_idx] + 1) + 1e-9)
            offload_time = tx_time + comp_time

            total_time = max(local_time, offload_time)
            total_energy += local_energy + tx_energy + P_IDLE * total_time
            total_latency += total_time

            if total_time <= t['tau']:
                success_count += 1
                priority_bonus += t['priority'] * 2.0

            es_load[server_idx] += off_cycles
            es_task_count[server_idx] += 1

        self.server_load = es_load
        self.channels *= 0.95
        self.channels += np.random.rayleigh(0.3, (self.K, self.M)) * 1e-6

        reward = (-total_energy / 1e3 - total_latency / self.K + priority_bonus) / 10.0
        self.step_count += 1
        done = self.step_count >= MAX_STEPS

        return self._get_state(), reward, done, {
            'energy': total_energy / 1e3,
            'latency': total_latency / self.K,
            'success_rate': success_count / self.K
        }

    def sample_action(self):
        return np.random.uniform(0, 1, self.action_dim).astype(np.float32)


class MECEnvironmentNoChannel(MECEnvironment):
    def _get_state(self):
        state = super()._get_state()
        base = self.K * 4
        for m in range(self.M):
            state[base + m * 2 + 1] = 0.0
        return state


class MECEnvWrapper:
    def __init__(self):
        self.env = MECEnvironment()

    def reset(self):
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    @property
    def state_dim(self): return self.env.state_dim

    @property
    def action_dim(self): return self.env.action_dim
