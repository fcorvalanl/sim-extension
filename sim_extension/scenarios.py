"""
1.2 Escenarios urbano y suburbano.

El canal lo calcula Sionna RT por trazado de rayos sobre la escena 3D, así
que el escenario se define principalmente por la escena y la configuración
del vuelo. Valores marcados PROVISORIO deben ajustarse y justificarse.
"""
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class Scenario:
    name: str
    scene_name: Optional[str]          # escena de Sionna RT
    altitude: float                    # altura fija de vuelo [m]
    area: Optional[tuple] = None       # (x_min, x_max, y_min, y_max) [m]; None = escena completa
    start_xy: tuple = (0.0, 0.0)       # posición inicial del dron [m]
    num_receivers: int = 10
    dt: float = 1.0                    # duración de un paso [s]
    max_steps: int = 300               # pasos por episodio (300 s de vuelo)
    v_max: float = 10.0                # rapidez máxima comandada [m/s] (validada en modo 6)
    tx_power_dbm: float = 30.0
    frequency_mhz: float = 3500.0
    bandwidth_hz: float = 20e6
    rx_positions: Optional[list] = None   # None = las que genere el simulador
    rx_goals: Optional[list] = None

    def to_dict(self):
        return asdict(self)


SCENARIOS = {
    # 100 m: menor altura sin colisiones en Múnich (scripts/find_altitude.py)
    "urban": Scenario(name="urban", scene_name="munich", altitude=100.0),
    # Sionna no incluye una escena suburbana: hay que construirla o conseguirla
    "suburban": Scenario(name="suburban", scene_name=None, altitude=100.0),
}


def get_scenario(name: str) -> Scenario:
    try:
        sc = SCENARIOS[name]
    except KeyError:
        raise ValueError(f"Escenario desconocido: {name}. "
                         f"Opciones: {list(SCENARIOS)}") from None
    if sc.scene_name is None:
        raise NotImplementedError(f"El escenario '{name}' aún no tiene escena definida.")
    return sc
