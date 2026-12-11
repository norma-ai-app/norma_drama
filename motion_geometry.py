"""Single-performer geometry shared by motion preparation and CPU regression."""

import math


def frame_indices(frame_count, source_fps, target_fps, max_frames):
    """Resample without extending the source; Wan receives a 4n+1 frame count."""
    if (
        not (isinstance(frame_count, int) and not isinstance(frame_count, bool))
        or not 1 <= frame_count <= 241
        or isinstance(source_fps, bool)
        or not math.isfinite(source_fps)
        or not 1 <= source_fps <= 120
        or isinstance(target_fps, bool)
        or not math.isfinite(target_fps)
        or not 8 <= target_fps <= 30
        or not (isinstance(max_frames, int) and not isinstance(max_frames, bool))
        or not 5 <= max_frames <= 241
    ):
        raise ValueError("Invalid frame rate or frame budget")
    count = min(max_frames, int((frame_count - 1) / source_fps * target_fps) + 1)
    count = (count - 1) // 4 * 4 + 1
    return [min(frame_count - 1, round(index * source_fps / target_fps)) for index in range(count)]


def decode_openpose(person):
    """Undo native SDPose's neck insertion and OpenPose remapping."""
    mapped = []
    for name, count in (
        ("pose_keypoints_2d", 18),
        ("foot_keypoints_2d", 6),
        ("face_keypoints_2d", 68),
        ("hand_right_keypoints_2d", 21),
        ("hand_left_keypoints_2d", 21),
    ):
        flat = person.get(name, [])
        if len(flat) < count * 3 or len(flat) % 3:
            raise ValueError("Incomplete whole-body keypoint frame")
        mapped.extend(tuple(flat[index : index + 3]) for index in range(0, count * 3, 3))
    raw = mapped.copy()
    source = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    target = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    for original, remapped in zip(source, target, strict=True):
        raw[original] = mapped[remapped]
    del raw[17]
    return [item[:2] for item in raw], [item[2] for item in raw]


def visible_points(points, scores, width, height):
    return [
        (float(x), float(y))
        for (x, y), score in zip(points, scores, strict=True)
        if score >= 0.3
        and math.isfinite(x)
        and math.isfinite(y)
        and 0 <= x < width
        and 0 <= y < height
    ]


def performer_box(points, scores, width, height, padding):
    # A cropped dancer may have few confident body joints but a complete face.
    # Include face and hands; body-only bounds can exclude the head and hair.
    visible = visible_points(points, scores, width, height)
    if not visible:
        raise ValueError("No visible performer keypoints")
    low_x, low_y = map(min, zip(*visible, strict=True))
    high_x, high_y = map(max, zip(*visible, strict=True))
    margin_x = max(padding, (high_x - low_x) * 0.15)
    margin_y = max(padding, (high_y - low_y) * 0.15)
    return [
        max(0, low_x - margin_x),
        max(0, low_y - margin_y),
        min(width - 1, high_x + margin_x),
        min(height - 1, high_y + margin_y),
    ]


def choose_person_mask(masks, sam_scores, points, scores, width, height):
    if len(masks) != len(sam_scores) or not len(masks):
        raise ValueError("SAM returned no matching masks and confidence scores")
    groups = [
        visible_points(points[:23], scores[:23], width, height),
        visible_points(points[23:91], scores[23:91], width, height),
    ]
    ranked = []
    for index, (mask, score) in enumerate(zip(masks, sam_scores, strict=True)):
        if not math.isfinite(float(score)):
            continue
        area = int(mask.sum())
        if not 0 < area < width * height:
            continue
        coverage = [
            sum(bool(mask[int(y)][int(x)]) for x, y in group) / len(group)
            for group in groups
            if group
        ]
        # Prefer masks covering both face and body over a high-confidence torso.
        if coverage:
            ranked.append((min(coverage), sum(coverage), float(score), index, coverage))
    if not ranked:
        raise ValueError("SAM returned no usable person mask")
    best = max(ranked)
    return best[3], {"minimum_group_coverage": best[0], "group_coverage": best[4]}


def head_ellipse(points, scores, width, height):
    face = visible_points(points[23:91], scores[23:91], width, height)
    if len(face) < 6:
        return None
    left, top = map(min, zip(*face, strict=True))
    right, bottom = map(max, zip(*face, strict=True))
    w, h = right - left, bottom - top
    if min(w, h) < 8:
        return None
    # Face landmarks stop at the eyebrows and jaw; the replacement mask must
    # also remove source hair. SAM can miss dark hair against a dark scene.
    return {
        "center": [round((left + right) / 2), round((top + bottom) / 2 - h * 0.2)],
        "axes": [round(w * 0.8), round(h * 1.15)],
    }
