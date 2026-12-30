"""Models the user can choose: the bundled ones in ``models.json`` and the ONNX files added in the app."""
from .additions import add_detector, add_ocr
from .library import (
                      PLATE,
                      VEHICLE,
                      OcrModel,
                      configured_registry,
                      detector_choices,
                      detector_metadata,
                      ocr_files,
                      ocr_models,
                      registry,
                      tracker_labels,
                      vehicle_classes,
)

__all__ = ["PLATE", "VEHICLE", "OcrModel", "add_detector", "add_ocr", "configured_registry", "detector_choices",
           "detector_metadata", "ocr_files", "ocr_models", "registry", "tracker_labels", "vehicle_classes"]
