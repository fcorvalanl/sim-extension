"""
1.2 Escenarios.

Cada escenario reúne la escena 3D, el tipo de entorno y la movilidad de los
receptores. Todo lo demás (altura, área, número de receptores, duración del
episodio, potencia, frecuencia) es igual en todos, para que las diferencias
entre escenarios se deban solo al entorno y a la movilidad.

Movilidad:
  default          la del simulador (una meta lejana por episodio)
  random_waypoint  rutas por la red peatonal, con un destino nuevo al llegar
  evacuation       rutas por la red peatonal hacia la zona de seguridad más cercana
Las escenas propias se construyen con scripts/build_scene.py en data/scenes/<escena>/.

Escenas de la USACH (dos alternativas, ver la tesis):
  usach*          escena propia (build_scene.py), alturas documentadas y corregibles
  usach_autores*  escena de Environment-drones (Blosm), alineada con align_scene.py
En ambas, el área de servicio es el mismo cuadrado de 1 km centrado en la USACH;
su posición en coordenadas locales se lee de data/scenes/<escena>/metadata.json.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
DRONES = REPO.parent / "Environment-drones"     # simulador, junto a sim-extension


def scene_xml(name):
    """Ruta absoluta del XML de una escena construida con build_scene.py."""
    return str(REPO / "data" / "scenes" / name / "scene.xml")


def scene_dir(name):
    return str(REPO / "data" / "scenes" / name)


def _meta(name):
    p = REPO / "data" / "scenes" / name / "metadata.json"
    return json.loads(p.read_text()) if p.exists() else {}


def service_area(name, default=(-500.0, 500.0, -500.0, 500.0)):
    """Área de servicio en coordenadas locales de la escena (de metadata.json)."""
    return tuple(_meta(name).get("service_area_local", default))


def service_center(name, default=(0.0, 0.0)):
    return tuple(_meta(name).get("service_center_local", default))


@dataclass(frozen=True)
class Scenario:
    name: str
    scene_name: Optional[str]          # escena de Sionna incluida, o ruta a un XML propio
    altitude: float                    # altura fija de vuelo [m]
    environment: str = "urbano"        # urbano | suburbano (según su caracterización)
    mobility: str = "default"          # default | random_waypoint | evacuation
    scene_dir: Optional[str] = None    # carpeta con walk_network.json y safe_zones_local.json
    area: Optional[tuple] = None       # (x_min, x_max, y_min, y_max) [m]; None = escena completa
    start_xy: tuple = (0.0, 0.0)       # posición inicial del dron [m]
    num_receivers: int = 10
    dt: float = 1.0                    # duración de un paso [s]
    max_steps: int = 300               # pasos por episodio (300 s de vuelo)
    v_max: float = 10.0                # rapidez máxima comandada [m/s] (validada en modo 6)
    tx_power_dbm: float = 20.0
    frequency_mhz: float = 3500.0
    bandwidth_hz: float = 20e6
    rx_positions: Optional[list] = None   # None = las que genere el simulador o el wrapper
    rx_goals: Optional[list] = None

    def to_dict(self):
        return asdict(self)


AREA_1KM = (-500.0, 500.0, -500.0, 500.0)    # área de servicio común de los escenarios propios

SCENARIOS = {
    # Escenario experimental desde el 25-12-2026: zona de seguridad común por episodio (safe_zone.py).
    "simple_street_canyon": Scenario(name="simple_street_canyon", scene_name="simple_street_canyon",
                              altitude=100.0,
        mobility="safe_zone", scene_dir=scene_dir("simple_street_canyon")),
    
    # Escena de desarrollo y validación (Sionna). 100 m: menor altura sin colisiones.
    "urban": Scenario(name="urban", scene_name="munich", altitude=100.0),

    # Alternativa B: USACH y su entorno, escena propia. Construir con:
    #   python scripts/build_scene.py data/scenes/usach/config.json
    # La altura debe confirmarse con find_altitude.py una vez construida la escena.
    "usach": Scenario(name="usach", scene_name=scene_xml("usach"), altitude=100.0,
                      environment="urbano", mobility="random_waypoint",
                      scene_dir=scene_dir("usach"), area=service_area("usach"),
                      start_xy=service_center("usach")),
    "usach_evac": Scenario(name="usach_evac", scene_name=scene_xml("usach"), altitude=100.0,
                           environment="urbano", mobility="evacuation",
                           scene_dir=scene_dir("usach"), area=service_area("usach"),
                           start_xy=service_center("usach")),

    # Alternativa A: escena de los autores de Environment-drones (Blosm). Generar
    # la red peatonal y las zonas en sus coordenadas con:
    #   python scripts/build_scene.py data/scenes/usach_autores/config.json --network-only
    "usach_autores": Scenario(name="usach_autores",
                              scene_name=str(DRONES / "Mapas-Sionna" / "xx-aaa.xml"),
                              altitude=100.0, environment="urbano", mobility="random_waypoint",
                              scene_dir=scene_dir("usach_autores"),
                              area=service_area("usach_autores"),
                              start_xy=service_center("usach_autores")),
    "usach_autores_evac": Scenario(name="usach_autores_evac",
                                   scene_name=str(DRONES / "Mapas-Sionna" / "xx-aaa.xml"),
                                   altitude=100.0, environment="urbano", mobility="evacuation",
                                   scene_dir=scene_dir("usach_autores"),
                                   area=service_area("usach_autores"),
                                   start_xy=service_center("usach_autores")),

    # Suburbano en Santiago: escena por definir (caracterizar candidatas con scene_survey.py)
    "suburban": Scenario(name="suburban", scene_name=None, altitude=100.0,
                         environment="suburbano", mobility="random_waypoint", area=AREA_1KM),
    "suburban_evac": Scenario(name="suburban_evac", scene_name=None, altitude=100.0,
                              environment="suburbano", mobility="evacuation", area=AREA_1KM),
}


def is_ready(sc: Scenario) -> bool:
    """Un escenario está listo si su escena existe (y sus datos de movilidad, si los usa)."""
    if sc.mobility == "safe_zone":       # plantas de los edificios (scene_footprints.py)
        return sc.scene_name is not None and (Path(sc.scene_dir or "") / "footprints.json").exists()
    if sc.scene_name is None:
        return False
    if sc.scene_name.endswith(".xml") and not Path(sc.scene_name).exists():
        return False
    if sc.mobility != "default":
        d = Path(sc.scene_dir or "")
        if not (d / "walk_network.json").exists():
            return False
        if sc.mobility == "evacuation" and not (d / "safe_zones_local.json").exists():
            return False
    return True


def get_scenario(name: str) -> Scenario:
    try:
        sc = SCENARIOS[name]
    except KeyError:
        raise ValueError(f"Escenario desconocido: {name}. Opciones: {list(SCENARIOS)}") from None
    if not is_ready(sc):
        raise NotImplementedError(f"El escenario '{name}' aún no tiene su escena o sus datos "
                                  "de movilidad (ver scripts/build_scene.py).")
    return sc
