"""Shared persistent thumbnail cache (perf task 4.1)."""

from __future__ import annotations

import os
import time

from PySide6.QtGui import QColor, QImage, QPainter

from app.services.thumbnail_cache import ThumbnailCache, decode_thumbnail


def _jpeg(path, w, h, color="#3366cc", marker=None):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor(color))
    if marker:
        p = QPainter(img)
        x, y, mw, mh = marker
        p.fillRect(x, y, mw, mh, QColor("#ff0000"))
        p.end()
    assert img.save(str(path), "JPG", 95)
    return str(path)


def test_disk_hit_after_first_load_and_across_instances(tmp_path):
    src = _jpeg(tmp_path / "a.jpg", 400, 300)
    cache = ThumbnailCache(tmp_path / "c")
    img = cache.load(src, 64)
    assert img is not None and max(img.width(), img.height()) == 64
    assert cache.stats["decoded"] == 1
    assert cache.load(src, 64) is img  # memory hit
    fresh = ThumbnailCache(tmp_path / "c")  # "restart"
    assert fresh.load(src, 64) is not None
    assert fresh.stats == {"memory": 0, "disk": 1, "decoded": 0, "failed": 0}


def test_changed_file_invalidates(tmp_path):
    src = _jpeg(tmp_path / "a.jpg", 200, 200, "#00ff00")
    cache = ThumbnailCache(tmp_path / "c")
    cache.load(src, 32)
    time.sleep(0.05)
    _jpeg(tmp_path / "a.jpg", 200, 200, "#0000ff")
    os.utime(src, None)
    img = cache.load(src, 32)
    assert cache.stats["decoded"] == 2
    assert img.pixelColor(16, 16).blue() > 200


def test_missing_file_returns_none(tmp_path):
    cache = ThumbnailCache(tmp_path / "c")
    assert cache.load(str(tmp_path / "nope.jpg"), 32) is None


def test_exif_rotation_kept(tmp_path):
    # Landscape pixels with EXIF orientation 6 (rotate 90° CW) -> upright portrait.
    from PIL import Image

    path = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (400, 200), (10, 20, 200)).save(path, exif=exif.tobytes())
    img = decode_thumbnail(str(path), 100)
    assert img.height() == 100 and img.width() == 50


def test_large_jpeg_decoded_at_reduced_scale(tmp_path, monkeypatch):
    src = _jpeg(tmp_path / "big.jpg", 5472, 3648)  # ~20 MP
    from PySide6.QtGui import QImageReader

    seen = {}
    orig = QImageReader.setScaledSize

    def spy(self, size):
        seen["size"] = (size.width(), size.height())
        return orig(self, size)

    monkeypatch.setattr(QImageReader, "setScaledSize", spy)
    img = decode_thumbnail(src, 48)
    assert max(img.width(), img.height()) == 48
    assert seen["size"][0] < 200  # never decoded at full 5472 px


def test_bbox_crop(tmp_path):
    src = _jpeg(tmp_path / "m.jpg", 1000, 800, "#ffffff", marker=(600, 400, 200, 200))
    img = decode_thumbnail(src, 50, bbox=(600, 400, 200, 200))
    assert (img.width(), img.height()) == (50, 50)
    c = img.pixelColor(25, 25)
    assert c.red() > 200 and c.green() < 80


def test_prune_and_clear(tmp_path):
    cache = ThumbnailCache(tmp_path / "c")
    for i in range(6):
        cache.load(_jpeg(tmp_path / f"{i}.jpg", 300, 300, f"#{i}0{i}0{i}0"), 128)
    total = cache.disk_usage()
    assert total > 0
    cache.prune(total // 2)
    assert cache.disk_usage() <= total // 2
    assert cache.clear() > 0 and cache.disk_usage() == 0


def test_settings_clear_button_empties_cache(qtbot, tmp_path, monkeypatch):
    from app.services import thumbnail_cache as tc

    cache = tc.ThumbnailCache(tmp_path / "c")
    tc.set_thumbnail_cache(cache)
    cache.load(_jpeg(tmp_path / "x.jpg", 300, 200), 64)
    assert cache.disk_usage() > 0
    from app.config import AppConfig
    from app.ui.dialogs.settings_dialog import SettingsDialog

    cfg = AppConfig()
    cfg.storage.db_path = str(tmp_path / "s.db")
    dlg = SettingsDialog(cfg.storage.db_path, app_config=cfg)
    qtbot.addWidget(dlg)
    assert "MB" in dlg._thumb_cache_label.text()
    dlg._thumb_cache_btn.click()
    assert cache.disk_usage() == 0
    assert "0.0 MB" in dlg._thumb_cache_label.text()
