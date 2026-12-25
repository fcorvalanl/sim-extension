"""1.1.4 Validación de la movilidad con zona de seguridad común (sin el simulador real)."""
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from sim_extension.safe_zone import ZONE_RADIUS_M, Footprints, SafeZoneMobility

FOOTPRINTS = Path(__file__).resolve().parents[1] / "data" / "scenes" / "simple_street_canyon" / "footprints.json"


@pytest.fixture(scope="module")
def fp():
    return Footprints(FOOTPRINTS)


class WalkingSim(gym.Env):
    """Simulador ficticio: cada peatón camina 1,3 m/s en línea recta hacia su meta y,
    como el real, no avanza si ese paso lo mete en un edificio."""
    def __init__(self, n, fp):
        self.n, self.fp = n, fp
        self.action_space = gym.spaces.Box(-1, 1, (2,))
        self.observation_space = gym.spaces.Box(-1, 1, (2,))
        self._manual_rx_pos = self._manual_rx_goals = None

    def reset(self, seed=None, options=None):
        pos = np.array(self._manual_rx_pos, dtype=float)
        goals = np.array(self._manual_rx_goals, dtype=float)
        self.receptores = [SimpleNamespace(x=p[0], y=p[1], z=1.5) for p in pos]
        state = np.zeros((self.n, 10))
        state[:, 0:2], state[:, 6:8] = pos[:, :2], goals[:, :2]
        self.mobility_manager = SimpleNamespace(sfm_goals_2d=goals[:, :2].copy(), sfm_current_state=state)
        return np.zeros(2), {}

    def step(self, action):
        mm = self.mobility_manager
        for i, rx in enumerate(self.receptores):
            p = np.array([rx.x, rx.y])
            d = mm.sfm_current_state[i, 6:8] - p
            dist = np.linalg.norm(d)
            q = p + (d / dist * min(1.3, dist) if dist > 1e-9 else 0)
            x0, x1, y0, y1 = self.fp.rects.T
            if not np.any((x0 < q[0]) & (q[0] < x1) & (y0 < q[1]) & (q[1] < y1)):
                rx.x, rx.y = q
        return np.zeros(2), 0.0, False, False, {}


IFACE = SimpleNamespace(get_receivers_xy=lambda u: np.array([[r.x, r.y] for r in u.receptores]))


def make(fp, n=10):
    return SafeZoneMobility(WalkingSim(n, fp), IFACE, n, fp)


def test_footprints_simple_street_canyon(fp):
    assert len(fp.rects) == 6
    assert not fp.free([0.0, 20.0])            # dentro de building_4
    assert fp.free([0.0, 0.0])                 # calle central
    assert fp.visible([-80.0, 0.0], [80.0, 0.0])     # a lo largo de la calle central


def test_shortest_path_never_crosses_buildings(fp):
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = fp.sample_free(rng), fp.sample_free(rng)
        pts = [a] + fp.shortest_path(a, b)
        assert np.allclose(pts[-1], b)
        assert all(fp.visible(p, q) for p, q in zip(pts[:-1], pts[1:]))


def test_path_goes_around_a_building(fp):
    a, b = np.array([0.0, 45.0]), np.array([0.0, 2.0])      # a cada lado de building_4
    route = fp.shortest_path(a, b)
    assert len(route) >= 2                                     # no va en línea recta
    assert not fp.visible(a, b)


def test_zone_is_common_and_starts_are_far_and_distinct(fp):
    env = make(fp)
    _, info = env.reset(seed=3)
    c = np.array(info["safe_zone"])
    finals = np.array(env.finals)
    starts = np.array(env.unwrapped._manual_rx_pos)[:, :2]
    assert np.all(np.linalg.norm(finals - c, axis=1) <= ZONE_RADIUS_M + 1e-9)   # misma zona
    assert np.all(np.linalg.norm(starts - c, axis=1) >= 40.0)
    assert len({tuple(np.round(s, 3)) for s in starts}) == len(starts)          # orígenes distintos
    assert all(fp.free(s) for s in starts) and fp.free(c, margin=ZONE_RADIUS_M)


def test_same_seed_same_episode_and_zone_changes_between_episodes(fp):
    env = make(fp)
    _, a = env.reset(seed=7)
    pa = np.array(env.unwrapped._manual_rx_pos)
    _, b = env.reset(seed=7)
    assert a["safe_zone"] == b["safe_zone"] and np.allclose(pa, env.unwrapped._manual_rx_pos)
    zones = {tuple(np.round(env.reset()[1]["safe_zone"], 3)) for _ in range(5)}   # sin semilla
    assert len(zones) == 5


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_everyone_reaches_the_zone_within_an_episode(fp, seed):
    env = make(fp)
    env.reset(seed=seed)
    for _ in range(300):
        _, _, _, _, info = env.step(None)
    assert info["rx_in_zone"] == 1.0
