"""
1.1.1 Modelo de consumo energético de propulsión y comunicación.

Propulsión: Zeng, Xu & Zhang (2019), "Energy Minimization for Wireless
Communication With Rotary-Wing UAV", IEEE Trans. Wireless Commun., 18(4).
Vuelo a altura fija: solo interviene la velocidad horizontal. Las pequeñas
correcciones de altura del control PI (< 3 m) no se contabilizan.
Comunicación: modelo lineal de consumo de estaciones base del proyecto EARTH
(Auer et al., 2011, IEEE Wireless Communications 18(5)):
    P_comm = P0_bs + delta_p * P_tx
con los parámetros de una celda pico (P0_bs = 6,8 W, delta_p = 4,0; potencia
máxima 0,13 W). La potencia de transmisión es la que usa el trazador de rayos
(20 dBm = 0,1 W); envs.py la lee del simulador.

Física pura: no depende de Gymnasium ni del simulador.
"""
from dataclasses import dataclass

import numpy as np


def dbm_to_w(dbm: float) -> float:
    return 10 ** ((dbm - 30) / 10)


@dataclass(frozen=True)
class UAVParams:
    """Parámetros físicos. Propulsión: Zeng et al. (2019), Tabla I."""
    W: float = 20.0        # peso [N]
    rho: float = 1.225     # densidad del aire [kg/m^3]
    R: float = 0.4         # radio del rotor [m]
    A: float = 0.503       # área del disco del rotor [m^2]
    Omega: float = 300.0   # velocidad angular de las aspas [rad/s]
    U_tip: float = 120.0   # velocidad de la punta del aspa [m/s]
    s: float = 0.05        # solidez del rotor
    d0: float = 0.6        # razón de arrastre del fuselaje
    k: float = 0.1         # corrección de potencia inducida
    delta: float = 0.012   # coeficiente de arrastre del perfil
    P_tx: float = 0.1      # potencia de transmisión total [W]; envs.py la lee del trazador
    bs_P0: float = 6.8     # consumo fijo de la estación base [W] (EARTH, celda pico)
    bs_delta_p: float = 4.0  # pendiente de la potencia de salida (EARTH, celda pico);
                             # incluye la eficiencia del amplificador

    @property
    def P0(self) -> float:
        """Potencia de perfil de las aspas en hover [W]."""
        return self.delta / 8 * self.rho * self.s * self.A * self.Omega**3 * self.R**3

    @property
    def Pi(self) -> float:
        """Potencia inducida en hover [W]."""
        return (1 + self.k) * self.W**1.5 / np.sqrt(2 * self.rho * self.A)

    @property
    def v0(self) -> float:
        """Velocidad inducida media en hover [m/s]."""
        return np.sqrt(self.W / (2 * self.rho * self.A))

    @property
    def P_hover(self) -> float:
        """Potencia de propulsión en hover [W]."""
        return self.P0 + self.Pi


def propulsion_power(V: float, p: UAVParams) -> float:
    """Potencia de propulsión [W] a velocidad horizontal V [m/s]."""
    blade = p.P0 * (1 + 3 * V**2 / p.U_tip**2)
    induced = p.Pi * np.sqrt(np.sqrt(1 + V**4 / (4 * p.v0**4)) - V**2 / (2 * p.v0**2))
    parasite = 0.5 * p.d0 * p.rho * p.s * p.A * V**3
    return float(blade + induced + parasite)


def communication_power(p: UAVParams) -> float:
    """Potencia que consume la estación base del UAV [W] (modelo EARTH):
    consumo fijo + delta_p veces la potencia radiada."""
    return p.bs_P0 + p.bs_delta_p * p.P_tx


def hover_step_energy(p: UAVParams, dt: float) -> float:
    """Energía [J] de un paso en vuelo estacionario (propulsión + comunicación)."""
    return (p.P_hover + communication_power(p)) * dt


def step_energy(xy_prev, xy_curr, dt: float, p: UAVParams):
    """Energía [J] de un paso de duración dt [s], a partir del desplazamiento
    horizontal real del dron. Devuelve (E_prop, E_comm)."""
    d = np.asarray(xy_curr, float)[:2] - np.asarray(xy_prev, float)[:2]
    V = float(np.linalg.norm(d)) / dt
    return propulsion_power(V, p) * dt, communication_power(p) * dt


if __name__ == "__main__":
    p = UAVParams()
    print(f"P0 = {p.P0:.2f} W | Pi = {p.Pi:.2f} W | v0 = {p.v0:.2f} m/s")
    print(f"Potencia en hover: {p.P_hover:.2f} W")
    Vs = np.linspace(0, 30, 301)
    Ps = np.array([propulsion_power(v, p) for v in Vs])
    print(f"Potencia mínima: {Ps.min():.2f} W a V = {Vs[Ps.argmin()]:.1f} m/s")
    print(f"Máximo alcance: V = {Vs[1:][(Ps[1:] / Vs[1:]).argmin()]:.1f} m/s")
