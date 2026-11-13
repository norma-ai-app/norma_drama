"""Bounded GFPGAN inference for one explicitly aligned 512px face.

Uses the installed Spandrel architecture, with GFPGAN's signed input/output
range. No detector, automatic download, background enhancement or face swap.
"""

import torch
import torch.nn.functional as functional

from .models import FACE_MODEL, choices, fingerprint, model_path


def validate_input(images, strength):
    if images.ndim != 4 or images.shape[0] != 1 or images.shape[3] not in (3, 4):
        raise ValueError("Use one aligned face image")
    if max(images.shape[1:3]) > 1024 or min(images.shape[1:3]) < 32:
        raise ValueError("Aligned face must be 32–1024 pixels per side")
    if not 0 <= strength <= 1 or not torch.isfinite(images).all():
        raise ValueError("Invalid image values or blend strength")


def restore_tensor(images, model, strength, device):
    validate_input(images, strength)
    base = (
        functional.interpolate(
            images[..., :3].movedim(-1, 1).float(),
            size=(512, 512),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        .clamp(0, 1)
        .to(device)
        .contiguous()
    )
    with torch.inference_mode():
        restored = model(base * 2 - 1, return_rgb=False, randomize_noise=False)[0]
        if restored.shape != base.shape or not torch.isfinite(restored).all():
            raise ValueError("Face model returned an invalid image")
        restored = ((restored + 1) / 2).clamp(0, 1)
        result = base.lerp(restored, strength).movedim(1, -1).cpu()
    return result


class NormaAlignedFaceRestore:
    @classmethod
    def IS_CHANGED(cls, **kwargs):  # noqa: N802
        return fingerprint("upscale_models", kwargs.get("model_name", FACE_MODEL))

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (
                    choices("upscale_models", FACE_MODEL, "gfpgan"),
                    {"default": FACE_MODEL},
                ),
                "strength": ("FLOAT", {"default": 0.7, "min": 0, "max": 1, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "restore"
    CATEGORY = "Norma/image"

    def restore(self, image, model_name, strength):
        validate_input(image, strength)
        import comfy.model_management as management
        import comfy.utils
        from spandrel import ModelLoader

        path = model_path("upscale_models", model_name)
        descriptor = ModelLoader().load_from_state_dict(
            comfy.utils.load_torch_file(path, safe_load=True)
        )
        if descriptor.architecture.id != "GFPGAN":
            raise ValueError("Expected GFPGAN architecture")
        device = management.get_torch_device()
        management.free_memory(2 * 1024**3, device)
        model = descriptor.model.float().eval()
        try:
            model.to(device)
            return (restore_tensor(image, model, strength, device),)
        finally:
            model.cpu()
