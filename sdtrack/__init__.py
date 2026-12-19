"""Question-guided tracking with sparse amodal correction."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .live import observe, track

__all__ = ["observe", "track"]


def __getattr__(name):
    # The CPU replay imports sdtrack without OpenCV, PyTorch or a model SDK.
    if name in __all__:
        from . import live

        return getattr(live, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
