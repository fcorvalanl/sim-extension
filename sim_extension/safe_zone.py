"""
1.2 Movilidad con zona de seguridad común (escenas sin red peatonal).

Acordado con los profesores el 25-12-2026: en cada episodio se elige al azar UNA
zona de seguridad, común a todos los receptores. Cada receptor parte en un punto
al azar, distinto para cada uno, y camina hacia esa zona; al llegar, se queda en
un punto propio dentro de ella. La aleatoriedad está en dónde parten los
receptores y dónde queda la zona; el destino es el mismo para todos.

Por qué hace falta una ruta: el simulador mueve a cada peatón en línea recta hacia
su meta (modelo de fuerzas sociales) y lo detiene si su paso atraviesa un edificio.
Este wrapper, sin modificar el simulador, le entrega como meta el siguiente punto de
una ruta que rodea los edificios, y la cambia al llegar (igual que mobility.py).

La ruta es la más corta entre edificios de planta rectangular: se busca en el grafo
de visibilidad formado por el origen, el destino y las esquinas de los edificios
(agrandados en CLEARANCE_M). Los edificios salen de data/scenes/<escena>/
footprints.json (scripts/scene_footprints.py).

Mismo mecanismo que mobility.py: posiciones y metas iniciales en _manual_rx_pos /
_manual_rx_goals antes de reset(); las metas siguientes, en
mobility_manager.sfm_goals_2d y en las columnas 6-7 de sfm_current_state.
"""
import heapq
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

RX_HEIGHT = 1.5
ZONE_RADIUS_M = 10.0       # radio de la zona de seguridad
CLEARANCE_M = 2.0          # distancia mínima de un peatón a un edificio o al borde
MIN_START_DIST_M = 40.0    # distancia mínima (en línea recta) entre el origen y la zona
MIN_SPACING_M = 1.5        # separación mínima entre los puntos finales dentro de la zona


class Footprints:
    """Edificios de planta rectangular y área de la escena, en metros."""

    def __init__(self, path=None, data=None, clearance=CLEARANCE_M):
        data = data if data is not None else json.loads(Path(path).read_text())
        self.area = np.asarray(data["area"], dtype=float)               # x0, x1, y0, y1
        self.rects = np.array([b["rect"] for b in data["buildings"]], dtype=float).reshape(-1, 4)
        self.clearance = float(clearance)
        c = self.clearance
        self.blocked = self.rects + np.array([-c, c, -c, c])            # edificios agrandados
        # Esquinas del grafo: un poco fuera de la zona bloqueada, y dentro del área
        e = c + 0.5
        corners = []
        for x0, x1, y0, y1 in self.rects:
            corners += [(x0 - e, y0 - e), (x0 - e, y1 + e), (x1 + e, y0 - e), (x1 + e, y1 + e)]
        self.corners = np.array([p for p in corners if self.free(p)], dtype=float).reshape(-1, 2)

    # ------------------------------------------------------------ geometría
    def inside_area(self, p, margin=None):
        m = self.clearance if margin is None else margin
        x0, x1, y0, y1 = self.area
        return x0 + m <= p[0] <= x1 - m and y0 + m <= p[1] <= y1 - m

    def free(self, p, margin=0.0):
        """El punto está dentro del área y fuera de todo edificio agrandado (+ margin)."""
        p = np.asarray(p, dtype=float)
        if not self.inside_area(p, self.clearance + margin):
            return False
        b = self.blocked + np.array([-margin, margin, -margin, margin])
        inside = (b[:, 0] < p[0]) & (p[0] < b[:, 1]) & (b[:, 2] < p[1]) & (p[1] < b[:, 3])
        return not inside.any()

    def visible(self, a, b):
        """El segmento a-b no cruza ningún edificio agrandado (prueba de losas)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        for x0, x1, y0, y1 in self.blocked:
            t0, t1 = 0.0, 1.0
            ok = False
            for lo, hi, p, q in ((x0, x1, a[0], d[0]), (y0, y1, a[1], d[1])):
                if abs(q) < 1e-12:
                    if not (lo < p < hi):          # paralelo y fuera de la losa
                        ok = True
                        break
                    continue
                ta, tb = sorted(((lo - p) / q, (hi - p) / q))
                t0, t1 = max(t0, ta), min(t1, tb)
                if t0 >= t1 - 1e-9:                # no se superponen las losas
                    ok = True
                    break
            if not ok:
                return False
        return True

    def shortest_path(self, a, b):
        """Puntos de paso de a hasta b (sin a, con b), rodeando los edificios."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        if self.visible(a, b):
            return [b]
        nodes = [a, b] + list(self.corners)
        n = len(nodes)
        dist, prev, done = np.full(n, np.inf), [-1] * n, np.zeros(n, bool)
        dist[0] = 0.0
        heap = [(0.0, 0)]
        while heap:
            d, i = heapq.heappop(heap)
            if done[i]:
                continue
            done[i] = True
            if i == 1:
                break
            for j in range(1, n):
                if done[j] or not self.visible(nodes[i], nodes[j]):
                    continue
                nd = d + float(np.linalg.norm(nodes[j] - nodes[i]))
                if nd < dist[j]:
                    dist[j], prev[j] = nd, i
                    heapq.heappush(heap, (nd, j))
        if not np.isfinite(dist[1]):               # sin ruta: directo (no debería ocurrir)
            return [b]
        path, k = [], 1
        while k != 0:
            path.append(nodes[k].copy())
            k = prev[k]
        return path[::-1]

    def sample_free(self, rng, margin=0.0, tries=1000):
        x0, x1, y0, y1 = self.area
        for _ in range(tries):
            p = rng.uniform([x0, y0], [x1, y1])
            if self.free(p, margin):
                return p
        raise RuntimeError("No se encontró un punto libre en la escena.")


def path_length(start, route):
    pts = [np.asarray(start, float)] + [np.asarray(p, float) for p in route]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])))


class SafeZoneMobility(gym.Wrapper):
    """Zona de seguridad común por episodio; cada receptor camina hacia ella por una
    ruta que rodea los edificios. info['rx_in_zone']: fracción de receptores dentro."""

    def __init__(self, env, iface, n_receivers, footprints, zone_radius_m=ZONE_RADIUS_M,
                 min_start_dist_m=MIN_START_DIST_M, arrive_radius_m=2.0,
                 stuck_steps=20, stuck_dist_m=1.0, seed=0):
        super().__init__(env)
        self.iface, self.n, self.fp = iface, n_receivers, footprints
        self.radius, self.min_start = zone_radius_m, min_start_dist_m
        self.arrive, self.stuck_steps, self.stuck_dist = arrive_radius_m, stuck_steps, stuck_dist_m
        self.rng = np.random.default_rng(seed)
        self.zone_center = None

    # ----------------------------------------------------------- sorteo del episodio
    def _zone_and_points(self):
        rng, fp = self.rng, self.fp
        # Centro de la zona: con todo el círculo libre de edificios
        c = fp.sample_free(rng, margin=self.radius)
        # Punto final de cada receptor: dentro del círculo, separados entre sí
        finals = []
        for _ in range(200 * self.n):
            if len(finals) == self.n:
                break
            r, a = self.radius * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            p = c + r * np.array([np.cos(a), np.sin(a)])
            if fp.free(p) and all(np.linalg.norm(p - q) >= MIN_SPACING_M for q in finals):
                finals.append(p)
        while len(finals) < self.n:                       # zona muy llena: se repiten puntos
            finals.append(finals[len(finals) % max(len(finals), 1)].copy() if finals else c.copy())
        # Orígenes: libres y a más de min_start del centro de la zona
        starts = []
        for _ in range(self.n):
            for _ in range(1000):
                p = fp.sample_free(rng)
                if np.linalg.norm(p - c) >= self.min_start:
                    break
            starts.append(p)
        return c, starts, finals

    def _set_goal(self, i, g):
        mm = self.env.unwrapped.mobility_manager
        mm.sfm_goals_2d[i] = g[:2]
        mm.sfm_current_state[i, 6] = float(g[0])
        mm.sfm_current_state[i, 7] = float(g[1])

    def reset(self, *, seed=None, options=None, **kwargs):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.zone_center, starts, self.finals = self._zone_and_points()
        self.routes = [self.fp.shortest_path(s, f) for s, f in zip(starts, self.finals)]
        self.idx, self.done = [0] * self.n, [False] * self.n
        u = self.env.unwrapped
        u._manual_rx_pos = [(float(s[0]), float(s[1]), RX_HEIGHT) for s in starts]
        u._manual_rx_goals = [(float(r[0][0]), float(r[0][1]), RX_HEIGHT) for r in self.routes]
        obs, info = self.env.reset(seed=seed, options=options, **kwargs)
        self.history = [np.array(starts)]
        info = dict(info, safe_zone=self.zone_center.tolist(), rx_in_zone=0.0,
                    route_length_m=[path_length(s, r) for s, r in zip(starts, self.routes)])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pos = self.iface.get_receivers_xy(self.env.unwrapped)
        self.history = (self.history + [pos])[-(self.stuck_steps + 1):]
        for i in range(self.n):
            if self.done[i]:
                continue
            goal = self.routes[i][self.idx[i]]
            if np.linalg.norm(pos[i] - goal) <= self.arrive:
                if self.idx[i] + 1 < len(self.routes[i]):
                    self.idx[i] += 1
                    self._set_goal(i, self.routes[i][self.idx[i]])
                else:
                    self.done[i] = True                  # llegó: se queda en su punto final
            elif (len(self.history) > self.stuck_steps and
                  np.linalg.norm(pos[i] - self.history[0][i]) < self.stuck_dist):
                # Atascado (por ejemplo, empujado contra un edificio por otros peatones):
                # ruta nueva desde donde está
                self.routes[i] = self.fp.shortest_path(pos[i], self.finals[i])
                self.idx[i] = 0
                self._set_goal(i, self.routes[i][0])
        info = dict(info)
        info["safe_zone"] = self.zone_center.tolist()
        info["rx_in_zone"] = float(np.mean(
            np.linalg.norm(pos - self.zone_center, axis=1) <= self.radius + self.arrive))
        return obs, reward, terminated, truncated, info
