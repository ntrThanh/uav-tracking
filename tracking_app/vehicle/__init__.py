"""Vehicle detector contract and replaceable implementations."""
from .detectors import VehicleDetector, available_backends, create_detector, register_backend
from .rules import SETTINGS_RULES

__all__ = ["SETTINGS_RULES", "VehicleDetector", "available_backends", "create_detector", "register_backend"]
