"""
1.1.2 Criterio de agregación de la eficiencia espectral entre receptores.

Cada receptor i tiene SE_i = log2(1 + SINR_i) [bps/Hz] (Shannon), calculada
desde la SINR efectiva que entrega Sionna (sinr_eff_db). Criterios:

  mean   promedio de SE_i. Eficiencia media por receptor.
  sum    suma de SE_i. Eficiencia total; crece con el número de receptores.
  min    mínimo de SE_i. Equidad max-min: premia al peor atendido.
  pf     equidad proporcional: exp(promedio de ln SE_i).

El criterio se fija en envs.py (SE_CRITERION) y se usa igual en todos los agentes.
"""
import numpy as np

EPS = 1e-9


def spectral_efficiency(sinr_linear, sinr_min_db=None):
    """SE por receptor [bps/Hz]. Con sinr_min_db, los receptores bajo el
    umbral se consideran sin servicio (SE = 0)."""
    sinr = np.atleast_1d(np.asarray(sinr_linear, float))
    se = np.log2(1 + np.maximum(sinr, 0.0))
    if sinr_min_db is not None:
        se = np.where(sinr >= 10 ** (sinr_min_db / 10), se, 0.0)
    return se


def spectral_efficiency_db(sinr_db, sinr_min_db=None):
    """SE por receptor [bps/Hz] a partir de la SINR en dB."""
    return spectral_efficiency(10 ** (np.asarray(sinr_db, float) / 10), sinr_min_db)


def agg_mean(se):
    return float(np.mean(se))


def agg_sum(se):
    return float(np.sum(se))


def agg_min(se):
    return float(np.min(se))


def agg_pf(se):
    return float(np.exp(np.mean(np.log(np.asarray(se) + EPS))))


AGGREGATORS = {"mean": agg_mean, "sum": agg_sum, "min": agg_min, "pf": agg_pf}


def aggregate(se, criterion: str = "mean") -> float:
    """Agrega la SE de los receptores según el criterio indicado."""
    se = np.atleast_1d(se)
    if se.size == 0:
        return 0.0
    try:
        return AGGREGATORS[criterion](se)
    except KeyError:
        raise ValueError(f"Criterio desconocido: {criterion}. "
                         f"Opciones: {list(AGGREGATORS)}") from None
