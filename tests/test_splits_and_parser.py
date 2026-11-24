import numpy as np
import pytest

from hrtgnn.data import challenge2019 as c19
from hrtgnn.data import splits
from tests.fixtures.synth import write_psv_dir


def test_split_is_disjoint_stratified_and_deterministic():
    ids = np.array([f"p{i}" for i in range(1000)])
    pos = np.arange(1000) % 10 == 0
    s = splits.stratified_three_way(ids, pos, 0.2, 0.2, seed=7)
    assert s == splits.stratified_three_way(ids[::-1], pos[::-1], 0.2, 0.2, seed=7)   # input order does not matter
    assert sorted(sum(s.values(), [])) == sorted(ids.tolist())
    assert [len(s[k]) for k in ("train", "val", "test")] == [640, 160, 200]
    posset = set(ids[pos].tolist())
    assert [len(posset & set(s[k])) for k in ("train", "val", "test")] == [64, 16, 20]
    assert s != splits.stratified_three_way(ids, pos, 0.2, 0.2, seed=8)


def test_overlap_is_detected_and_file_is_write_once(tmp_path):
    with pytest.raises(AssertionError):
        splits.assert_disjoint({"train": ["a", "b"], "test": ["b"]})
    p = tmp_path / "split.json"
    splits.write_once(p, {"train": ["a"], "val": ["b"], "test": ["c"]}, {"seed": 1})
    with pytest.raises(FileExistsError):
        splits.write_once(p, {"train": ["a"], "val": ["b"], "test": ["c"]}, {"seed": 1})
    assert splits.read(p)["test"] == ["c"]


def test_parser_on_synthetic_files(tmp_path):
    root = write_psv_dir(tmp_path, n=12)
    stays, audit = c19.build(root, "training_setA", "test", workers=2)
    assert len(stays) == 12 and audit["n_septic"] == 3 and audit["n_iculos_not_contiguous"] == 0
    assert stays.var_names == c19.VARS and stays.X.shape[1] == 34
    i = 0
    y = stays.y[stays.rows(i)]
    assert stays.event_hour[i] == np.argmax(y) + 6        # official: t_sepsis = first labelled hour + 6
    assert np.isnan(stays.event_hour[1]) and stays.y[stays.rows(1)].sum() == 0
    assert stays.static[3].tolist() == [63.0, 1.0, -5.0]
    assert stays.stay_id[0] == "A_p000000"


def test_parser_rejects_bad_header(tmp_path):
    d = tmp_path / "training_setA"; d.mkdir()
    (d / "p000001.psv").write_text("HR|X\n1|2\n")
    with pytest.raises(ValueError):
        c19.parse_file(d / "p000001.psv")


def test_parser_sets_impossible_values_missing_and_keeps_start_hour(tmp_path):
    root = write_psv_dir(tmp_path, n=4)
    f = root / "training_setA" / "p000001.psv"
    lines = f.read_text().splitlines()
    for k in (1, 2):
        cells = lines[k].split("|")
        cells[c19.HEADER.index("FiO2")] = "4000" if k == 1 else "0.4"
        cells[c19.HEADER.index("Temp")] = "37"
        lines[k] = "|".join(cells)
    lines[1:] = [("|".join(c[:c19.HEADER.index("ICULOS")] + [str(i + 5)] + c[c19.HEADER.index("ICULOS") + 1:]))
                 for i, c in enumerate(l.split("|") for l in lines[1:])]
    f.write_text("\n".join(lines) + "\n")
    stays, audit = c19.build(root, "training_setA", "t", workers=1)
    x = stays.X[stays.rows(1)]
    j = c19.VARS.index("FiO2")
    assert np.isnan(x[0, j]) and x[1, j] == np.float32(0.4) and x[0, c19.VARS.index("Temp")] == 37
    assert stays.start_hour[1] == 4 and stays.start_hour[0] == 0
    assert audit["out_of_range_set_missing"]["FiO2"]["n"] >= 1
