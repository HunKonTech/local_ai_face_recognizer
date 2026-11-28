"""Background thumbnail generator using QRunnable + QThreadPool.

Usage
-----
    worker = ThumbnailRunnable(file_path, cache_key, size=160)
    worker.signals.ready.connect(my_slot)   # (cache_key, QImage)
    worker.signals.failed.connect(my_err)   # (cache_key,)
    QThreadPool.globalInstance().start(worker)

The worker emits a *QImage* (not QPixmap) because QImage is thread-safe
while QPixmap must only be created/used on the GUI thread.  Convert with
QPixmap.fromImage() in the receiving slot.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, QRunnable, Signal
from PySide6.QtGui import QImage

log = logging.getLogger(__name__)


class _ThumbnailSignals(QObject):
    """Signal carrier — must be a QObject, created before the runnable starts."""

    ready = Signal(str, QImage)   # cache_key, image
    failed = Signal(str)          # cache_key


class ThumbnailRunnable(QRunnable):
    """Thumbnail of *file_path* fitted to *size*×*size* (aspect kept), off the UI thread.

    Goes through the shared :class:`~app.services.thumbnail_cache.ThumbnailCache`
    (memory → disk → scaled decode), so a thumbnail is decoded once and reused
    across panels and restarts. ``bbox`` crops a pixel box of the upright image
    first (object thumbnails).
    """

    def __init__(
        self, file_path: str, cache_key: str, size: int = 160, bbox=None  # noqa: ANN001
    ) -> None:
        super().__init__()
        self.signals = _ThumbnailSignals()
        self._path = file_path
        self._key = cache_key
        self._size = size
        self._bbox = tuple(bbox) if bbox else None
        self.setAutoDelete(True)

    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._generate()
        except Exception as exc:
            log.warning("Thumbnail generation failed for %s: %s", self._path, exc)
            self.signals.failed.emit(self._key)

    def _generate(self) -> None:
        from app.services.thumbnail_cache import get_thumbnail_cache

        img = get_thumbnail_cache().load(self._path, self._size, self._bbox)
        if img is None or img.isNull():
            log.debug("Thumbnail: cannot load %s", self._path)
            self.signals.failed.emit(self._key)
            return
        self.signals.ready.emit(self._key, img)
