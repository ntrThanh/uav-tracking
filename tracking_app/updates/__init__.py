"""Find a newer release on GitHub, download it, and replace the packaged program with it."""
from .installation import Installation, UpdateError, current_installation
from .release import Release, ReleaseFeed
from .updater import Updater, UpdateState

__all__ = ["Installation", "Release", "ReleaseFeed", "UpdateError", "UpdateState", "Updater", "current_installation"]
