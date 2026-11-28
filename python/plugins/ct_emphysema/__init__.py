"""CT emphysema plugin (subtype classification + severity regression)."""

from plugins.ct_emphysema.model import PATTERN_NAMES, SEVERITY_MAX, EmphysemaModel

__all__ = ["EmphysemaModel", "PATTERN_NAMES", "SEVERITY_MAX"]
