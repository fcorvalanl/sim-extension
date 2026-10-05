"""
1.2 Movilidad de los receptores: rutas por la red peatonal.

El simulador mueve a cada peatón con el SFM, en línea
recta hacia UNA meta por episodio, y lo detiene si su paso atraviesa un
edificio. Con metas lejanas, muchos peatones quedan atascados contra edificios.
Este wrapper, sin modificar el simulador, guía a cada peatón por la red
peatonal de OpenStreetMap: le entrega como meta el siguiente punto de su ruta,
y la cambia al llegar.

Modos:
  random_waypoint  Movilidad normal. Cada peatón viaja a un destino al azar de
                   la red (entre min_trip_m y max_trip_m de recorrido); al
                   llegar, elige otro. Es el modelo de punto de paso aleatorio
                   restringido a la red de calles.
  evacuation       Evacuación. Cada peatón parte en un punto al azar de la red y
                   camina por la ruta más corta hasta la zona de seguridad más
                   cercana (por distancia de recorrido); al llegar, se queda en
                   un punto al azar dentro de la zona.
Si un peatón queda atascado (se mueve menos de stuck_dist_m en stuck_steps
pasos), se recalcula su ruta desde el nodo más cercano.

Implementación: la meta de cada peatón vive en mobility_manager.sfm_goals_2d y
en las columnas 6-7 del estado del SFM
(mobility_manager.sfm_current_state); se actualizan ambas. Las posiciones y
metas iniciales se fijan con _manual_rx_pos / _manual_rx_goals antes de reset().
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

RX_HEIGHT = 1.5


class PedestrianNetwork:
    """Red peatonal en coordenadas locales (walk_network.json de build_scene.py)."""

    def __init__(self, path=None, data=None):
        import networkx as nx
        self.nx = nx
        data = data if data is not None else json.loads(Path(path).read_text())
        G = nx.Graph()
        for k, xy in data["nodes"].items():
            G.add_node(str(k), xy=np.asarray(xy, dtype=float))
        for u, v, length in data["edges"]:
            if str(u) in G and str(v) in G and u != v:
                G.add_edge(str(u), str(v), length=float(length))
        biggest = max(nx.connected_components(G), key=len)       # componente conexa mayor
        self.G = G.subgraph(biggest).copy()
        self.ids = list(self.G.nodes)
        self.xy = np.array([self.G.nodes[n]["xy"] for n in self.ids])

    def nearest(self, p):
        return self.ids[int(np.argmin(np.linalg.norm(self.xy - np.asarray(p)[:2], axis=1)))]

    def path_xy(self, a, b):
        nodes = self.nx.shortest_path(self.G, a, b, weight="length")
        return [self.G.nodes[n]["xy"].copy() for n in nodes]

    def distances_from(self, a):
        return self.nx.single_source_dijkstra_path_length(self.G, a, weight="length")


class SafeZones:
    """Zonas de seguridad: polígonos en coordenadas locales (safe_zones_local.json)."""

    def __init__(self, path=None, data=None):
        from matplotlib.path import Path as MplPath
        data = data if data is not None else json.loads(Path(path).read_text())
        self.zones = []
        for z in data:
            poly = np.asarray(z["polygon"], dtype=float)
            self.zones.append(dict(name=z.get("name", f"zona_{len(self.zones)}"),
                                   poly=poly, path=MplPath(poly), centroid=poly.mean(axis=0)))

    def sample_point(self, k, rng, tries=200):
        z = self.zones[k]
        lo, hi = z["poly"].min(axis=0), z["poly"].max(axis=0)
        for _ in range(tries):
            p = rng.uniform(lo, hi)
            if z["path"].contains_point(p):
                return p
        return z["centroid"].copy()

    def contains(self, k, p):
        return bool(self.zones[k]["path"].contains_point(np.asarray(p)[:2]))


class ReceiverRoutes(gym.Wrapper):
    def __init__(self, env, iface, mode, n_receivers, network, zones=None,
                 arrive_radius_m=2.0, min_trip_m=100.0, max_trip_m=400.0,
                 stuck_steps=20, stuck_dist_m=1.0, seed=0):
        super().__init__(env)
        if mode not in ("random_waypoint", "evacuation"):
            raise ValueError("mode debe ser 'random_waypoint' o 'evacuation'")
        if mode == "evacuation" and zones is None:
            raise ValueError("La evacuación necesita zonas de seguridad")
        self.iface, self.mode, self.n = iface, mode, n_receivers
        self.net, self.zones = network, zones
        self.arrive, self.min_trip, self.max_trip = arrive_radius_m, min_trip_m, max_trip_m
        self.stuck_steps, self.stuck_dist = stuck_steps, stuck_dist_m
        self.rng = np.random.default_rng(seed)
        if zones is not None:
            self.zone_nodes = [network.nearest(z["centroid"]) for z in zones.zones]

    # ----------------------------------------------------------- rutas
    def _random_trip(self, start):
        dist = self.net.distances_from(start)
        ok = [n for n, d in dist.items() if self.min_trip <= d <= self.max_trip]
        if not ok:                                   # red pequeña: el destino más lejano
            ok = [max(dist, key=dist.get)]
        dest = ok[int(self.rng.integers(len(ok)))]
        return self.net.path_xy(start, dest), None

    def _evacuation_route(self, start):
        dist = self.net.distances_from(start)
        reach = [(dist.get(zn, np.inf), k) for k, zn in enumerate(self.zone_nodes)]
        d, k = min(reach)
        if not np.isfinite(d):
            k = int(np.argmin([np.linalg.norm(self.net.G.nodes[start]["xy"] - z["centroid"])
                               for z in self.zones.zones]))
            route = [self.net.G.nodes[start]["xy"].copy()]
        else:
            route = self.net.path_xy(start, self.zone_nodes[k])
        route.append(self.zones.sample_point(k, self.rng))      # punto final dentro de la zona
        return route, k

    def _new_route(self, start):
        return self._random_trip(start) if self.mode == "random_waypoint" \
            else self._evacuation_route(start)

    # ----------------------------------------------------------- metas en el simulador
    def _set_goal(self, i, g):
        mm = self.env.unwrapped.mobility_manager
        mm.sfm_goals_2d[i] = g[:2]
        mm.sfm_current_state[i, 6] = float(g[0])
        mm.sfm_current_state[i, 7] = float(g[1])

    def reset(self, *, seed=None, options=None, **kwargs):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        starts = self.rng.choice(len(self.net.ids), size=self.n, replace=len(self.net.ids) < self.n)
        self.routes, self.zone_of, self.idx, self.done = [], [], [], []
        pos, goals = [], []
        for s in starts:
            node = self.net.ids[int(s)]
            route, k = self._new_route(node)
            p0 = route[0] + self.rng.normal(0, 0.5, size=2)      # evita superposición exacta
            self.routes.append(route)
            self.zone_of.append(k)
            self.idx.append(1 if len(route) > 1 else 0)
            self.done.append(False)
            pos.append((float(p0[0]), float(p0[1]), RX_HEIGHT))
            g = route[self.idx[-1]]
            goals.append((float(g[0]), float(g[1]), RX_HEIGHT))
        u = self.env.unwrapped
        u._manual_rx_pos, u._manual_rx_goals = pos, goals
        out = self.env.reset(seed=seed, options=options, **kwargs)
        self.history = [np.array([p[:2] for p in pos])]
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        u = self.env.unwrapped
        pos = self.iface.get_receivers_xy(u)
        self.history = (self.history + [pos])[-(self.stuck_steps + 1):]
        for i in range(self.n):
            if self.done[i]:
                continue
            goal = self.routes[i][self.idx[i]]
            if np.linalg.norm(pos[i] - goal) <= self.arrive:
                if self.idx[i] + 1 < len(self.routes[i]):
                    self.idx[i] += 1
                elif self.mode == "random_waypoint":
                    self.routes[i], _ = self._new_route(self.net.nearest(pos[i]))
                    self.idx[i] = 1 if len(self.routes[i]) > 1 else 0
                else:
                    self.done[i] = True               # evacuado: se queda en la zona
                    continue
                self._set_goal(i, self.routes[i][self.idx[i]])
            elif (len(self.history) > self.stuck_steps and
                  np.linalg.norm(pos[i] - self.history[0][i]) < self.stuck_dist):
                # Atascado: nueva ruta desde el nodo más cercano
                self.routes[i], k = self._new_route(self.net.nearest(pos[i]))
                if k is not None:
                    self.zone_of[i] = k
                self.idx[i] = 0
                self._set_goal(i, self.routes[i][0])
        info = dict(info)
        if self.mode == "evacuation":
            info["rx_evacuated"] = float(np.mean([
                self.zones.contains(self.zone_of[i], pos[i]) for i in range(self.n)]))
        return obs, reward, terminated, truncated, info
