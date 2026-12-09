"""Main manuscript figures (scripts/make_paper_figures.py) meet the PLOS Digital Health figure limits at their printed size."""
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from vargt.paths import REPO

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_paper_figures.py"
NEEDS = [REPO / "results/eval/S_AtoB/external-B.json", REPO / "results/eval/S_BtoA/external-A.json", REPO / "results/eval/S_AtoB/ablations.json",
         REPO / "results/eval/crossed_hospital.json",
         REPO / "results/tables/track_o_data_summary.json", REPO / "results/eval/S_AtoB/test.json", REPO / "results/eval/S_BtoA/test.json"]


@pytest.mark.skipif(not all(p.exists() for p in NEEDS), reason="evaluation files not present")
def test_main_figures_meet_plos_limits(tmp_path):
    spec = importlib.util.spec_from_file_location("make_paper_figures", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.main(tmp_path)
    tifs = [f for f in files if f.suffix == ".tif"]
    assert len(tifs) == 6
    for t in tifs:
        im = Image.open(t)
        dpi = im.info["dpi"][0]
        w_cm, h_cm = im.size[0] / dpi * 2.54, im.size[1] / dpi * 2.54
        assert im.mode == "RGB" and 300 <= dpi <= 600, t.name
        assert 6.68 <= w_cm <= 19.05 and h_cm <= 22.23, (t.name, w_cm, h_cm)
        assert t.stat().st_size <= 10 * 1024 * 1024, t.name
