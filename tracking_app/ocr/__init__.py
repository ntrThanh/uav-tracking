"""Plate reading: the reader contract, replaceable readers, image preparation, plate formats and consensus."""
from .consensus import PlateConsensus, PlateSelection
from .plate_format import available_formats, get_format, register_format
from .preprocess import (
                         PlatePreprocessor,
                         PreprocessStage,
                         available_preprocessors,
                         create_preprocessor,
                         preprocessing_stages,
                         register_preprocessor,
)
from .readers import FormattedRead, PlateReader, PreprocessedReader, available_backends, create_reader, register_backend
from .rules import SETTINGS_RULES
from .text import normalize_plate, reading_order

__all__ = ["FormattedRead", "PlateConsensus", "PlatePreprocessor", "PlateReader", "PlateSelection",
           "PreprocessStage", "PreprocessedReader", "SETTINGS_RULES", "available_backends", "available_formats",
           "available_preprocessors", "create_preprocessor", "create_reader", "get_format", "normalize_plate",
           "preprocessing_stages", "reading_order", "register_backend", "register_format", "register_preprocessor"]
