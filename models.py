"""Resolve user-installed weights through ComfyUI's model directories."""

from pathlib import Path, PurePosixPath

POSE_MODEL = "sdpose_wholebody_fp16.safetensors"
SAM_MODEL = "sam_vit_b_01ec64.pth"
FACE_MODEL = "GFPGANv1.4.pth"


def _folders(category):
    import folder_paths

    if category == "sams":
        folder_paths.add_model_folder_path("sams", str(Path(folder_paths.models_dir) / "sams"))
    return folder_paths


def choices(category, default, prefix):
    names = _folders(category).get_filename_list(category)
    matches = [name for name in names if Path(name).name.casefold().startswith(prefix.casefold())]
    return sorted(set([default, *matches]))


def model_path(category, name):
    if not isinstance(name, str) or not name:
        raise ValueError("Select a model filename")
    relative = PurePosixPath(name.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or ":" in name:
        raise ValueError("Use a filename relative to a ComfyUI model directory")
    try:
        path = _folders(category).get_full_path_or_raise(category, name)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"Install {name!r} in ComfyUI's {category} model directory") from error
    if not Path(path).is_file():
        raise ValueError(f"Model file is missing: {name!r} ({category})")
    return str(path)


def fingerprint(category, name):
    """Invalidate cached outputs when weights change, without rehashing GB files."""
    path = Path(model_path(category, name))
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
