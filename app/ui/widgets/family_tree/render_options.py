"""Display options shared by Face-Local and Tree Studio (add-genogram-style).

Qt-free. Tree Studio fills it from ``TreeViewState``; the Face-Local tree tab
from its app settings. The default reproduces the classic box chart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

STYLE_BOXES = "boxes"
STYLE_GENOGRAM = "genogram"
RENDER_STYLES = (STYLE_BOXES, STYLE_GENOGRAM)


def normalize_style(value) -> str:
    return value if value in RENDER_STYLES else STYLE_BOXES


@dataclass(frozen=True)
class TreeRenderOptions:
    style: str = STYLE_BOXES
    # None = the view's root carries the index marker.
    index_person_id: Optional[int] = None
    show_gender_identity: bool = False
    show_pets: bool = False

    @property
    def is_genogram(self) -> bool:
        return self.style == STYLE_GENOGRAM

    def index_for(self, visible: set[int], root_id: Optional[int]) -> Optional[int]:
        """The person carrying the index marker: chosen one if visible, else root."""
        if self.index_person_id is not None and self.index_person_id in visible:
            return self.index_person_id
        return root_id if root_id in visible else None
