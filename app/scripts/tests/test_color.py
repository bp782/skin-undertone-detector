import numpy as np
from app import colorscience as cs


def test_lab_known_values():
    white = cs.xyz_to_lab(cs.linear_to_xyz(np.array([1.0, 1.0, 1.0])))
    assert abs(white[0] - 100) < 0.1 and abs(white[1]) < 0.1 and abs(white[2]) < 0.1


def test_paper_calibration_recovers_skin_under_cast():
    true_skin = np.array([0.55, 0.38, 0.30])       # linear RGB under neutral light
    paper = np.array([0.90, 0.90, 0.90])
    cast = np.array([1.25, 1.0, 0.70]) * 0.8       # warm tungsten-ish cast + underexposure
    g = cs.gains_from_reference(paper * cast, "paper")
    recovered = true_skin * cast * g
    assert np.allclose(recovered, true_skin, atol=1e-6)


def test_fitzpatrick_monotonic():
    assert cs.fitzpatrick_from_ita(60) == "I-II" and cs.fitzpatrick_from_ita(-40) == "VI"
