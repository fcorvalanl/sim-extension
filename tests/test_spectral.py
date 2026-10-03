"""1.1.4 Validación de la agregación de eficiencia espectral."""
import pytest

from sim_extension.spectral import aggregate, spectral_efficiency, spectral_efficiency_db

SE = spectral_efficiency([1.0, 3.0, 15.0])     # -> [1, 2, 4] bps/Hz


def test_se_per_receiver():
    assert SE == pytest.approx([1.0, 2.0, 4.0])


def test_se_from_db_matches_simulator_example():
    # Del simulador: sinr_eff_db = 15.963 dB -> se_shannon = 5.3389 bps/Hz
    assert spectral_efficiency_db([15.963048934936523])[0] == pytest.approx(5.3389, abs=1e-3)


def test_criteria():
    assert aggregate(SE, "mean") == pytest.approx(7 / 3)
    assert aggregate(SE, "sum") == pytest.approx(7.0)
    assert aggregate(SE, "min") == pytest.approx(1.0)
    assert aggregate(SE, "pf") == pytest.approx(2.0)   # media geométrica


def test_criteria_order():
    assert aggregate(SE, "min") <= aggregate(SE, "pf") <= aggregate(SE, "mean")


def test_threshold_removes_service():
    se = spectral_efficiency_db([0.0, 20.0], sinr_min_db=10.0)
    assert se[0] == 0.0 and se[1] > 0


def test_unknown_criterion():
    with pytest.raises(ValueError):
        aggregate(SE, "max")
