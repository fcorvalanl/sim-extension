"""1.1.4 Validación de las rutas de los receptores (sin el simulador real)."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from sim_extension.mobility import PedestrianNetwork, ReceiverRoutes, SafeZones


def grid_network(n=6, spacing=50.0):
    """Red en grilla de n x n nodos, separados `spacing` metros."""
    nodes, edges = {}, []
    for i in range(n):
        for j in range(n):
            nodes[f"{i}_{j}"] = [i * spacing - 125, j * spacing - 125]
            if i > 0:
                edges.append([f"{i-1}_{j}", f"{i}_{j}", spacing])
            if j > 0:
                edges.append([f"{i}_{j-1}", f"{i}_{j}", spacing])
    return PedestrianNetwork(data=dict(nodes=nodes, edges=edges))


ZONES = SafeZones(data=[dict(name="norte", polygon=[[-140, 140], [-100, 140], [-100, 170], [-140, 170]]),
                        dict(name="sur", polygon=[[100, -170], [140, -170], [140, -140], [100, -140]])])


class WalkingSim(gym.Env):
    """Simulador ficticio: cada peatón camina 1,3 m/s en línea recta a su meta."""
    def __init__(self, n=4):
        self.n = n
        self.action_space = gym.spaces.Box(-1, 1, (2,))
        self.observation_space = gym.spaces.Box(-1, 1, (2,))
        self._manual_rx_pos = self._manual_rx_goals = None

    def reset(self, seed=None, options=None):
        pos = np.array(self._manual_rx_pos, dtype=float)
        goals = np.array(self._manual_rx_goals, dtype=float)
        self.rt = SimpleNamespace(rx_list=[SimpleNamespace(position=list(p)) for p in pos])
        state = np.zeros((self.n, 10))
        state[:, 0:2], state[:, 6:8] = pos[:, :2], goals[:, :2]
        self.mobility_manager = SimpleNamespace(sfm_goals_2d=goals[:, :2].copy(), sfm_current_state=state)
        return np.zeros(2), {}

    def step(self, action):
        mm = self.mobility_manager
        for i, rx in enumerate(self.rt.rx_list):
            p = np.array(rx.position[:2])
            d = mm.sfm_current_state[i, 6:8] - p
            dist = np.linalg.norm(d)
            p = p + (d / dist * min(1.3, dist) if dist > 1e-9 else 0)
            rx.position = [p[0], p[1], 1.5]
        return np.zeros(2), 0.0, False, False, {}


IFACE = SimpleNamespace(get_receivers_xy=lambda u: np.array([rx.position[:2] for rx in u.rt.rx_list]))


def test_route_follows_network():
    net = grid_network()
    path = net.path_xy("0_0", "2_0")
    assert len(path) == 3 and np.allclose(path[-1], [-25, -125])


def test_safe_zone_sampling_inside():
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert ZONES.contains(0, ZONES.sample_point(0, rng))


def test_initial_positions_on_network_and_same_seed_same_start():
    env = ReceiverRoutes(WalkingSim(), IFACE, "random_waypoint", 4, grid_network())
    env.reset(seed=7)
    a = np.array(env.unwrapped._manual_rx_pos)
    env.reset(seed=7)
    b = np.array(env.unwrapped._manual_rx_pos)
    assert np.allclose(a, b)
    assert np.all(np.abs(a[:, :2]) <= 130)


def test_random_waypoint_keeps_moving():
    env = ReceiverRoutes(WalkingSim(), IFACE, "random_waypoint", 4, grid_network(),
                         min_trip_m=50, max_trip_m=150)
    env.reset(seed=1)
    first_goals = env.unwrapped.mobility_manager.sfm_goals_2d.copy()
    moved = []
    for _ in range(400):
        before = IFACE.get_receivers_xy(env.unwrapped)
        env.step(np.zeros(2))
        moved.append(np.linalg.norm(IFACE.get_receivers_xy(env.unwrapped) - before, axis=1))
    assert np.mean(moved[-50:]) > 0.5                        # siguen caminando al final
    assert not np.allclose(env.unwrapped.mobility_manager.sfm_goals_2d, first_goals)


def test_evacuation_reaches_zones_and_stays():
    env = ReceiverRoutes(WalkingSim(), IFACE, "evacuation", 4, grid_network(), zones=ZONES)
    env.reset(seed=3)
    for _ in range(400):
        _, _, _, _, info = env.step(np.zeros(2))
    assert info["rx_evacuated"] == 1.0
    before = IFACE.get_receivers_xy(env.unwrapped)
    env.step(np.zeros(2))
    assert np.allclose(IFACE.get_receivers_xy(env.unwrapped), before)   # se quedan


def test_goal_written_in_both_places():
    env = ReceiverRoutes(WalkingSim(), IFACE, "random_waypoint", 4, grid_network())
    env.reset(seed=2)
    env._set_goal(0, np.array([10.0, 20.0]))
    mm = env.unwrapped.mobility_manager
    assert np.allclose(mm.sfm_goals_2d[0], [10, 20]) and np.allclose(mm.sfm_current_state[0, 6:8], [10, 20])
