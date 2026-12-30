"""Interface languages. The English text is the key, so code stays readable and a missing entry still shows.

A language is one JSON file, ``<code>.json``, with ``name``, ``text`` and ``errors``. English needs no file.
"""
from .translator import LANGUAGES, _, class_label, error_text, language, set_language, translations

__all__ = ["LANGUAGES", "_", "class_label", "error_text", "language", "set_language", "translations"]
