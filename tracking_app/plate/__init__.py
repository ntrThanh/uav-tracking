"""License plate region detector contract and replaceable implementations."""
from .detectors import PlateDetector, available_backends, create_detector, register_backend
from .rules import SETTINGS_RULES

__all__ = ["PlateDetector", "SETTINGS_RULES", "available_backends", "create_detector", "register_backend"]
