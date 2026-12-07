"""The overview schematic renders and its TIFF meets the PLOS Digital Health figure limits."""
from PIL import Image

from vargt.schematic import draw_overview


def test_overview_tiff_meets_plos_limits(tmp_path):
    files = draw_overview(tmp_path / "overview_vargt")
    assert {f.suffix for f in files} == {".pdf", ".png", ".tif"}
    im = Image.open(tmp_path / "overview_vargt.tif")
    dpi = im.info["dpi"][0]
    width_cm, height_cm = im.size[0] / dpi * 2.54, im.size[1] / dpi * 2.54
    assert im.mode == "RGB" and 300 <= dpi <= 600
    assert 6.68 <= width_cm <= 19.05 and height_cm <= 22.23
    assert (tmp_path / "overview_vargt.tif").stat().st_size <= 10 * 1024 * 1024
