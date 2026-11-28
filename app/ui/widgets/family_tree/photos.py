"""Lazy photo loading for :class:`FamilyTreeView`."""

from __future__ import annotations

from typing import Optional

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem

from app.ui.widgets.family_tree.style import _ROLE_PID


class _PhotosMixin:
    """Loads box photos only when they scroll into (or near) the viewport."""

    def _schedule_photo_load(self) -> None:
        if self._pending_photos:
            self._photo_timer.start()

    # Below this many photos, load them all at once (small/medium trees);
    # above it, load only what is in/near the viewport so huge trees stay fast.
    EAGER_PHOTO_LIMIT = 250

    def _load_visible_photos(self, *, budget: int = 120, everything: bool = False) -> None:
        """Load pending photos — all of them when small, else viewport-near.

        ``everything`` (image export) takes every pending photo regardless of
        the viewport, still in ``budget``-sized steps.
        """
        if not self._pending_photos:
            return

        if everything:
            targets = list(self._pending_photos.keys())
        elif len(self._pending_photos) <= self.EAGER_PHOTO_LIMIT:
            targets = list(self._pending_photos.keys())
            budget = len(targets)  # no partial pass for small trees
        else:
            # Pad the viewport so photos are ready slightly before they scroll in.
            view_rect = self.viewport().rect().adjusted(-200, -200, 200, 200)
            scene_rect = self.mapToScene(view_rect).boundingRect()
            targets = [
                int(pid)
                for item in self._scene.items(scene_rect)
                if (pid := item.data(_ROLE_PID)) is not None
                and int(pid) in self._pending_photos
            ]

        loaded = 0
        for pid in targets:
            pending = self._pending_photos.pop(pid, None)
            if pending is None:
                continue
            group, pos, path = pending
            if everything:
                # Export needs every photo now: synchronous, but cache-backed.
                self._place_photo(group, pos, self._load_photo(path))
            else:
                self._request_photo(pid, group, pos, path)
            loaded += 1
            if loaded >= budget:
                if self._pending_photos:
                    self._photo_timer.start()  # finish remaining next tick
                break

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_photo_load()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._schedule_photo_load()

    def _place_photo(self, group, pos, pixmap: Optional[QPixmap]) -> None:  # noqa: ANN001
        if pixmap is None:
            return
        pix = QGraphicsPixmapItem(pixmap)
        # addToGroup first so setPos is in group-local coords, not scene coords.
        group.addToGroup(pix)
        pix.setPos(pos[0], pos[1] + (self.PHOTO - pixmap.height()) / 2)

    def _reset_photo_requests(self) -> None:
        """Called on every redraw: results for the old scene are dropped."""
        self._photo_generation = getattr(self, "_photo_generation", 0) + 1
        self._inflight_photos: dict[int, tuple] = {}

    def _request_photo(self, pid: int, group, pos, path: Optional[str]) -> None:  # noqa: ANN001
        """Decode the photo off the UI thread via the shared thumbnail cache."""
        if not path:
            return
        from PySide6.QtCore import QThreadPool

        from app.workers.thumbnail_worker import ThumbnailRunnable

        if not hasattr(self, "_inflight_photos"):
            self._reset_photo_requests()
        self._inflight_photos[pid] = (group, pos)
        worker = ThumbnailRunnable(
            path, f"ftphoto:{self._photo_generation}:{pid}", size=self.PHOTO
        )
        worker.signals.ready.connect(self._on_photo_ready)
        QThreadPool.globalInstance().start(worker)

    def _on_photo_ready(self, key: str, image) -> None:  # noqa: ANN001
        try:
            _tag, gen, pid = key.split(":")
            gen, pid = int(gen), int(pid)
        except ValueError:
            return
        if gen != getattr(self, "_photo_generation", None):
            return  # graph redrawn meanwhile; the group no longer exists
        target = self._inflight_photos.pop(pid, None)
        if target is not None:
            self._place_photo(target[0], target[1], QPixmap.fromImage(image))

    def photos_in_flight(self) -> int:
        return len(getattr(self, "_inflight_photos", {}))

    def _load_photo(self, path: Optional[str]) -> Optional[QPixmap]:
        """Synchronous, cache-backed load (image export only)."""
        if not path:
            return None
        from app.services.thumbnail_cache import get_thumbnail_cache

        img = get_thumbnail_cache().load(path, self.PHOTO)
        if img is None or img.isNull():
            return None
        return QPixmap.fromImage(img)
