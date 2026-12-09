"""Shared base of the tools that ask the local vision-language model."""

from typing import TYPE_CHECKING

from nightlab.vlm.settings import VLM_MODELS

if TYPE_CHECKING:
    from nightlab.config import PipelineConfig


class VlmToolBase:
    """Declares what a model-driven tool needs: the `llama-server` program and the model pair,
    unless `[vlm] endpoint` points at a server that is already running.

    The engine opens a model session for runs whose configuration uses such a tool.
    """

    uses_vlm = True

    def requirements_for_config(self, config: "PipelineConfig") -> dict[str, tuple[str, ...]]:
        if config.vlm.get("endpoint"):
            return {}
        settings = config.vlm_settings()
        projector = VLM_MODELS.get(settings.model)
        models = (settings.model,) if projector is None else (settings.model, projector)
        return {"programs": ("llama-server",), "models": models}
