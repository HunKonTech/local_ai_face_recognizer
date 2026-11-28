"""Shared, persistent thumbnail cache (openspec improve-app-performance, D3).

``ThumbnailCache.load(path, size, bbox)`` returns a ``QImage`` at most
``size``×``size`` (aspect kept), optionally cropped to ``bbox`` (pixel box in
the upright, EXIF-rotated image):

1. memory LRU (no file-system access),
2. disk cache under the user data dir, keyed by path + mtime + file size +
   thumbnail size + crop (a changed file gets a new key automatically),
3. otherwise decoded from the source with ``QImageReader.setScaledSize`` so a
   20 MP JPEG is decoded at reduced scale by libjpeg instead of in full.

``QImage`` is thread-safe, so ``load`` runs in worker threads
(:class:`app.workers.thumbnail_worker.ThumbnailRunnable`); UI code never
calls it for uncached images. The disk cache is size-capped (LRU by mtime,
refreshed on every hit).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

log = logging.getLogger(__name__)

CACHE_VERSION = "v1"
DEFAULT_MAX_BYTES = 500 * 1024 * 1024
MEMORY_ITEMS = 2000
_PRUNE_EVERY = 200  # disk writes between size checks
_ENV_DIR = "FACELOCAL_THUMB_CACHE_DIR"

Bbox = Optional[Sequence[int]]


def default_cache_dir() -> Path:
    override = os.environ.get(_ENV_DIR)
    if override:
        return Path(override)
    from app.paths import user_data_dir

    return user_data_dir() / "thumb_cache"


class ThumbnailCache:
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        memory_items: int = MEMORY_ITEMS,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.max_bytes = int(max_bytes)
        self._memory: "OrderedDict[str, object]" = OrderedDict()
        self._memory_items = memory_items
        self._lock = threading.Lock()
        self._writes = 0
        self.stats = {"memory": 0, "disk": 0, "decoded": 0, "failed": 0}

    # ------------------------------------------------------------------
    # Keys
    # ------------------------------------------------------------------

    @staticmethod
    def make_key(path: str, size: int, bbox: Bbox = None) -> Optional[str]:
        """Cache key, or ``None`` when the source file does not exist."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        box = ",".join(str(int(v)) for v in bbox) if bbox else "-"
        raw = f"{CACHE_VERSION}|{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}|{int(size)}|{box}"
        return hashlib.sha1(raw.encode("utf-8", "surrogatepass")).hexdigest()

    def _disk_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.jpg"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, path: Optional[str], size: int, bbox: Bbox = None):  # noqa: ANN201
        """Thumbnail ``QImage`` or ``None`` (missing / unreadable source)."""
        if not path:
            return None
        key = self.make_key(path, size, bbox)
        if key is None:
            self.stats["failed"] += 1
            return None
        with self._lock:
            img = self._memory.get(key)
            if img is not None:
                self._memory.move_to_end(key)
                self.stats["memory"] += 1
                return img
        img = self._read_disk(key)
        if img is not None:
            self.stats["disk"] += 1
        else:
            img = decode_thumbnail(path, size, bbox)
            if img is None:
                self.stats["failed"] += 1
                return None
            self.stats["decoded"] += 1
            self._write_disk(key, img)
        self._remember(key, img)
        return img

    def clear(self) -> int:
        """Delete the whole disk cache and memory; returns bytes freed."""
        with self._lock:
            self._memory.clear()
        freed = 0
        for f in self._files():
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError:
                pass
        return freed

    def disk_usage(self) -> int:
        total = 0
        for f in self._files():
            try:
                total += f.stat().st_size
            except OSError:
                pass
        return total

    def prune(self, max_bytes: Optional[int] = None) -> int:
        """Evict least recently used files until under the cap; returns bytes freed."""
        cap = self.max_bytes if max_bytes is None else int(max_bytes)
        entries = []
        total = 0
        for f in self._files():
            try:
                st = f.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, f))
            total += st.st_size
        freed = 0
        if total <= cap:
            return 0
        for _mtime, size, f in sorted(entries):
            try:
                f.unlink()
            except OSError:
                continue
            freed += size
            total -= size
            if total <= cap:
                break
        log.info("Thumbnail cache pruned: %d bytes freed", freed)
        return freed

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _files(self):  # noqa: ANN202
        if not self.cache_dir.exists():
            return []
        return [p for p in self.cache_dir.glob("*/*.jpg") if p.is_file()]

    def _remember(self, key: str, img) -> None:  # noqa: ANN001
        with self._lock:
            self._memory[key] = img
            self._memory.move_to_end(key)
            while len(self._memory) > self._memory_items:
                self._memory.popitem(last=False)

    def _read_disk(self, key: str):  # noqa: ANN202
        from PySide6.QtGui import QImage

        f = self._disk_path(key)
        if not f.exists():
            return None
        img = QImage(str(f))
        if img.isNull():
            return None
        try:
            os.utime(f, None)  # LRU: a hit counts as recent use
        except OSError:
            pass
        return img

    def _write_disk(self, key: str, img) -> None:  # noqa: ANN001
        f = self._disk_path(key)
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
            if img.save(str(tmp), "JPG", 90):
                os.replace(tmp, f)
            else:
                tmp.unlink(missing_ok=True)
        except OSError as exc:
            log.debug("Thumbnail cache write failed: %s", exc)
            return
        self._writes += 1
        if self._writes % _PRUNE_EVERY == 0:
            self.prune()


def decode_thumbnail(path: str, size: int, bbox: Bbox = None):  # noqa: ANN201
    """Decode *path* at reduced scale (EXIF upright), crop *bbox*, fit *size*."""
    from PySide6.QtCore import QRect, QSize, Qt
    from PySide6.QtGui import QImage, QImageIOHandler, QImageReader

    reader = QImageReader(path)
    reader.setAutoTransform(True)
    raw = reader.size()  # stored (pre-rotation) size; may be invalid
    img: Optional[QImage] = None
    if raw.isValid() and raw.width() > 0 and raw.height() > 0:
        rotated = bool(reader.transformation() & QImageIOHandler.TransformationRotate90)
        upright_w, upright_h = (raw.height(), raw.width()) if rotated else (raw.width(), raw.height())
        if bbox:
            bw, bh = max(1, int(bbox[2])), max(1, int(bbox[3]))
            factor = min(1.0, max(size / bw, size / bh))
        else:
            factor = min(1.0, max(size / upright_w, size / upright_h))
        # Decode a little larger than needed; the final smooth scale is exact.
        factor = min(1.0, factor * 1.5)
        if factor < 1.0:
            reader.setScaledSize(QSize(max(1, round(raw.width() * factor)),
                                       max(1, round(raw.height() * factor))))
        img = reader.read()
        if img.isNull():
            img = None
        elif bbox:
            sx = img.width() / upright_w
            sy = img.height() / upright_h
            x, y, w, h = (int(v) for v in bbox[:4])
            rect = QRect(round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy)))
            img = img.copy(rect.intersected(img.rect()))
    if img is None:
        img = _fallback_decode(path, bbox)
        if img is None:
            return None
    if max(img.width(), img.height()) != size:  # fit exactly, like the old worker
        img = img.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return img.convertToFormat(QImage.Format_RGB32)


def upright_size(path: str) -> Optional[tuple[int, int]]:
    """Image size after EXIF rotation, read from the header only (no decode)."""
    from PySide6.QtGui import QImageIOHandler, QImageReader

    reader = QImageReader(path)
    reader.setAutoTransform(True)
    raw = reader.size()
    if not raw.isValid():
        return None
    if reader.transformation() & QImageIOHandler.TransformationRotate90:
        return raw.height(), raw.width()
    return raw.width(), raw.height()


def _fallback_decode(path: str, bbox: Bbox):  # noqa: ANN202
    """Formats QImageReader cannot read (e.g. HEIC/RAW): the app's own loader."""
    try:
        import cv2
        from PySide6.QtGui import QImage

        from app.utils.image_utils import load_image_bgr_normalized

        bgr = load_image_bgr_normalized(path)
        if bgr is None:
            return None
        if bbox:
            x, y, w, h = (int(v) for v in bbox[:4])
            bgr = bgr[max(0, y):max(0, y) + max(1, h), max(0, x):max(0, x) + max(1, w)]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hh, ww = rgb.shape[:2]
        return QImage(rgb.data, ww, hh, 3 * ww, QImage.Format_RGB888).copy()
    except Exception as exc:  # noqa: BLE001
        log.debug("Thumbnail fallback decode failed for %s: %s", path, exc)
        return None


_cache: Optional[ThumbnailCache] = None
_cache_lock = threading.Lock()


def get_thumbnail_cache() -> ThumbnailCache:
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = ThumbnailCache()
        return _cache


def set_thumbnail_cache(cache: Optional[ThumbnailCache]) -> None:
    """Replace the process-wide cache (tests, settings)."""
    global _cache
    with _cache_lock:
        _cache = cache
