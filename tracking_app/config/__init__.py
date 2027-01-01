"""Settings the user can change, tuning values, and where files live. All values come from ``defaults/*.json``."""
from .paths import APP_DIR, CATALOG, OCR_MODELS, ROOT
from .settings import Settings, SettingsRules, choices, parse_settings
from .store import load_settings, save_settings
from .tuning import APP_VERSION, TUNING

__all__ = ["APP_DIR", "APP_VERSION", "CATALOG", "OCR_MODELS", "ROOT", "Settings", "SettingsRules", "TUNING", "choices",
           "load_settings", "parse_settings", "save_settings"]
