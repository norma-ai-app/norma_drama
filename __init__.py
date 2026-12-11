"""Optional aligned-face restoration and single-performer motion preparation."""

import torch

from .aligned_face import NormaAlignedFaceRestore
from .models import POSE_MODEL, SAM_MODEL, choices, fingerprint
from .motion_geometry import frame_indices

__version__ = "0.1.0"


class NormaDramaMotionPrepare:
    @classmethod
    def IS_CHANGED(cls, segment_person=False, pose_model=POSE_MODEL, sam_model=SAM_MODEL, **kwargs):
        models = [fingerprint("checkpoints", pose_model)]
        if segment_person:
            models.append(fingerprint("sams", sam_model))
        return tuple(models)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "segment_person": ("BOOLEAN", {"default": False}),
                "source_fps": ("FLOAT", {"default": 24, "min": 1, "max": 120}),
                "target_fps": ("FLOAT", {"default": 16, "min": 8, "max": 30}),
                "max_frames": ("INT", {"default": 77, "min": 5, "max": 241, "step": 4}),
                "person_padding": ("INT", {"default": 16, "min": 0, "max": 64}),
                "mask_expand": ("INT", {"default": 10, "min": 0, "max": 32}),
                "mask_block": ("INT", {"default": 32, "min": 8, "max": 64}),
            },
            "optional": {
                "pose_model": (
                    choices("checkpoints", POSE_MODEL, "sdpose"),
                    {"default": POSE_MODEL},
                ),
                "sam_model": (choices("sams", SAM_MODEL, "sam_vit_"), {"default": SAM_MODEL}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("pose", "face", "background", "person_mask")
    FUNCTION = "prepare"
    CATEGORY = "Norma/motion"

    def prepare(
        self,
        images,
        segment_person,
        source_fps,
        target_fps,
        max_frames,
        person_padding,
        mask_expand,
        mask_block,
        pose_model=POSE_MODEL,
        sam_model=SAM_MODEL,
    ):
        from .motion_backend import prepare_frames

        if (
            images.ndim != 4
            or not 1 <= images.shape[0] <= 241
            or max(images.shape[1:3]) > 832
            or min(images.shape[1:3]) < 1
            or images.shape[3] not in (3, 4)
            or not torch.isfinite(images).all()
        ):
            raise ValueError("Use 1–241 finite RGB/RGBA frames, at most 832 pixels per side")
        if (
            not (isinstance(person_padding, int) and not isinstance(person_padding, bool))
            or not 0 <= person_padding <= 64
            or not (isinstance(mask_expand, int) and not isinstance(mask_expand, bool))
            or not 0 <= mask_expand <= 32
            or not (isinstance(mask_block, int) and not isinstance(mask_block, bool))
            or not 8 <= mask_block <= 64
        ):
            raise ValueError("Invalid mask geometry")
        indices = torch.tensor(
            frame_indices(images.shape[0], source_fps, target_fps, max_frames), device=images.device
        )
        frames = images.index_select(0, indices)[..., :3].detach().float().clamp(0, 1)
        return prepare_frames(
            frames, segment_person, person_padding, mask_expand, mask_block, pose_model, sam_model
        )


NODE_CLASS_MAPPINGS = {
    "NormaDramaMotionPrepare": NormaDramaMotionPrepare,
    "NormaAlignedFaceRestore": NormaAlignedFaceRestore,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NormaDramaMotionPrepare": "Norma Single-Person Motion Preparation",
    "NormaAlignedFaceRestore": "Norma Aligned Face Restore (GFPGAN)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
