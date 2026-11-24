import numpy as np

from hrtgnn.models.news2 import news2

N = ["Resp", "O2Sat", "FiO2", "SBP", "HR", "Temp"]
NAN = np.nan


def score(**kw):
    row = [kw.get(k, NAN) for k in ("resp", "spo2", "fio2", "sbp", "hr", "temp")]
    return news2(np.array([row], np.float32), N)[0]


def test_bands_at_published_boundaries():
    assert score(resp=16, spo2=97, sbp=120, hr=70, temp=37.0) == 0
    assert [score(resp=v) for v in (8, 9, 11, 12, 20, 21, 24, 25)] == [3, 1, 1, 0, 0, 2, 2, 3]
    assert [score(spo2=v) for v in (91, 92, 93, 94, 95, 96)] == [3, 2, 2, 1, 1, 0]
    assert [score(sbp=v) for v in (90, 91, 100, 101, 110, 111, 219, 220)] == [3, 2, 2, 1, 1, 0, 0, 3]
    assert [score(hr=v) for v in (40, 41, 50, 51, 90, 91, 110, 111, 130, 131)] == [3, 1, 1, 0, 0, 1, 1, 2, 2, 3]
    assert [score(temp=v) for v in (35.0, 35.1, 36.0, 36.1, 38.0, 38.1, 39.0, 39.1)] == [3, 1, 1, 0, 0, 1, 1, 2]
    assert score(fio2=0.21) == 0 and score(fio2=0.4) == 2
    assert score(resp=26, spo2=90, fio2=0.5, sbp=85, hr=135, temp=39.5) == 3 + 3 + 2 + 3 + 3 + 2


def test_causal_carry_forward_and_missing_scores_zero():
    x = np.full((4, 6), NAN, np.float32)
    x[1, 4] = 135                      # HR observed at hour 1 only
    assert news2(x, N).tolist() == [0, 3, 3, 3]
    assert news2(x, N + ["GCS"][:0]).shape == (4,)


def test_gcs_component_when_available():
    x = np.array([[15.0], [14.0], [NAN]], np.float32)
    assert news2(x, ["GCS"]).tolist() == [0, 3, 3]
