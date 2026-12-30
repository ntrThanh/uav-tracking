"""Run the models on another computer with a GPU. Tracking, counting and storage stay on this one."""
from .client import create_remote_pipeline

__all__ = ["create_remote_pipeline"]
