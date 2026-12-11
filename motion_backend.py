"""Native SDPose and optional SAM; weights stay in ComfyUI's model folders."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .models import model_path
from .motion_geometry import choose_person_mask, decode_openpose, head_ellipse, performer_box


def _pose_outputs(images, checkpoint):
    import nodes
    from comfy_extras.nodes_sdpose import SDPoseDrawKeypoints, SDPoseKeypointExtractor

    model_path("checkpoints", checkpoint)
    model, _, vae = nodes.CheckpointLoaderSimple().load_checkpoint(checkpoint)
    frames = SDPoseKeypointExtractor.execute(model, vae, images, batch_size=1).result[0]
    if len(frames) != images.shape[0]:
        raise ValueError("Pose preparation returned an incomplete frame sequence")
    geometry = []
    for frame in frames:
        if len(frame["people"]) != 1:
            raise ValueError("Single performer required")
        points, scores = decode_openpose(frame["people"][0])
        points, scores = np.asarray(points, dtype=np.float32), np.asarray(scores, dtype=np.float32)
        if int((scores[:17] >= 0.3).sum()) < 6:
            raise ValueError("Insufficient body keypoints")
        geometry.append((points, scores))
    draw = {"draw_feet": False, "stick_width": 4, "face_point_size": 3, "score_threshold": 0.3}
    pose = SDPoseDrawKeypoints.execute(
        frames, draw_body=True, draw_hands=True, draw_face=False, draw_head=True, **draw
    ).result[0]
    face = SDPoseDrawKeypoints.execute(
        frames, draw_body=False, draw_hands=False, draw_face=True, draw_head=False, **draw
    ).result[0]
    return pose.cpu(), face.cpu(), geometry


def _sam_predictor(filename, management):
    try:
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as error:
        raise RuntimeError(
            "Person segmentation needs the optional SAM dependency. "
            "Install requirements-sam.txt with ComfyUI's Python, then restart ComfyUI."
        ) from error

    import comfy.utils

    name = Path(filename).name
    variant = next(
        (key for key in ("vit_b", "vit_l", "vit_h") if name.startswith(f"sam_{key}_")), None
    )
    if variant is None:
        raise ValueError("Select an original SAM checkpoint named sam_vit_b/l/h_<hash>.pth")
    path = model_path("sams", filename)
    model = sam_model_registry[variant](checkpoint=None)
    state_dict = comfy.utils.load_torch_file(path, safe_load=True)
    model.load_state_dict(state_dict)
    try:
        device = management.get_torch_device()
        management.free_memory(management.module_size(model) + 1024**3, device)
        model.to(device)
        return SamPredictor(model)
    except BaseException:
        model.cpu()
        raise


def prepare_frames(images, segment, padding, expand, block, pose_model, sam_model):
    import comfy.model_management as management

    management.throw_exception_if_processing_interrupted()
    pose, face, geometry = _pose_outputs(images, pose_model)
    images = images.detach().cpu()
    predictor = None
    backgrounds, masks = [], []
    try:
        if segment:
            predictor = _sam_predictor(sam_model, management)
        with torch.inference_mode():
            for image, (points, scores) in zip(images, geometry, strict=True):
                management.throw_exception_if_processing_interrupted()
                height, width = image.shape[:2]
                mask = torch.zeros((height, width), dtype=torch.float32)
                if predictor is not None:
                    pixels = (image.numpy() * 255).clip(0, 255).astype(np.uint8)
                    predictor.set_image(pixels)
                    candidates, confidence, _ = predictor.predict(
                        box=np.asarray(performer_box(points, scores, width, height, padding)),
                        multimask_output=True,
                    )
                    selected, _ = choose_person_mask(
                        candidates, confidence, points, scores, width, height
                    )
                    binary = Image.fromarray(candidates[selected].astype(np.uint8) * 255)
                    head = head_ellipse(points, scores, width, height)
                    if head:
                        x, y = head["center"]
                        a, b = head["axes"]
                        ImageDraw.Draw(binary).ellipse((x - a, y - b, x + a, y + b), fill=255)
                    mask = torch.from_numpy(np.array(binary, dtype=np.float32) / 255)[None, None]
                    if expand:
                        mask = torch.nn.functional.max_pool2d(
                            mask, 2 * expand + 1, stride=1, padding=expand
                        )
                    small = torch.nn.functional.interpolate(
                        mask, size=(max(1, height // block), max(1, width // block)), mode="area"
                    )
                    mask = torch.nn.functional.interpolate(
                        (small > 0).float(), size=(height, width), mode="nearest"
                    )[0, 0]
                    if not 0 < mask.mean() < 1:
                        raise ValueError("Person mask is empty or covers the whole frame")
                masks.append(mask)
                backgrounds.append(image * (1 - mask[..., None]))
    finally:
        if predictor is not None:
            predictor.model.cpu()
    return pose, face, torch.stack(backgrounds), torch.stack(masks)
