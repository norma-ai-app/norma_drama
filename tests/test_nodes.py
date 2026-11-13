import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from tests.support import comfy_modules, package

aligned_face = package.aligned_face
models = package.models
motion_backend = import_module(package.__name__ + ".motion_backend")


class FaceTests(unittest.TestCase):
    def test_signed_range_and_blending(self):
        image = torch.full((1, 32, 32, 3), 0.2)
        model = Mock(side_effect=lambda x, **kw: (torch.zeros_like(x),))
        result = aligned_face.restore_tensor(image, model, 0.5, "cpu")
        self.assertEqual(tuple(result.shape), (1, 512, 512, 3))
        self.assertTrue(torch.allclose(result, torch.full_like(result, 0.35)))
        args, kwargs = model.call_args
        self.assertTrue(torch.allclose(args[0], torch.full_like(args[0], -0.6)))
        self.assertEqual(kwargs, {"return_rgb": False, "randomize_noise": False})

    def test_zero_strength_preserves_resized_input(self):
        image = torch.full((1, 32, 32, 4), 0.25)
        model = Mock(side_effect=lambda x, **kw: (torch.ones_like(x),))
        result = aligned_face.restore_tensor(image, model, 0, "cpu")
        self.assertTrue(torch.allclose(result, torch.full_like(result, 0.25)))

    def test_invalid_input_fails_before_model_execution(self):
        model = Mock()
        for image, strength in [
            (torch.zeros(2, 32, 32, 3), 1),
            (torch.zeros(1, 16, 16, 3), 1),
            (torch.full((1, 32, 32, 3), float("nan")), 1),
            (torch.zeros(1, 32, 32, 3), float("nan")),
        ]:
            with self.subTest(shape=image.shape, strength=strength):
                with self.assertRaises(ValueError):
                    aligned_face.restore_tensor(image, model, strength, "cpu")
        model.assert_not_called()

    def test_invalid_model_output_is_rejected(self):
        image = torch.zeros(1, 32, 32, 3)
        for output in (torch.zeros(1, 3, 1, 1), torch.full((1, 3, 512, 512), float("nan"))):
            with self.assertRaisesRegex(ValueError, "invalid image"):
                aligned_face.restore_tensor(image, Mock(return_value=(output,)), 1, "cpu")

    def test_node_rejects_invalid_input_before_loading_comfy_or_models(self):
        with patch.dict(sys.modules, {"comfy": None, "spandrel": None}):
            with self.assertRaisesRegex(ValueError, "aligned face"):
                package.NormaAlignedFaceRestore().restore(torch.zeros(2, 32, 32, 3), "x.pth", 1)

    def test_face_model_moves_back_to_cpu_after_inference_failure(self):
        model = Mock()
        model.float.return_value = model.eval.return_value = model
        model.side_effect = RuntimeError("inference failed")
        loader = Mock(
            return_value=SimpleNamespace(
                load_from_state_dict=Mock(
                    return_value=SimpleNamespace(
                        architecture=SimpleNamespace(id="GFPGAN"), model=model
                    )
                )
            )
        )
        with patch.dict(
            sys.modules, {**comfy_modules(), "spandrel": SimpleNamespace(ModelLoader=loader)}
        ):
            with patch.object(aligned_face, "model_path", return_value="model.pth"):
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    package.NormaAlignedFaceRestore().restore(torch.zeros(1, 32, 32, 3), "x.pth", 1)
        model.cpu.assert_called_once()


class ModelPathTests(unittest.TestCase):
    def test_relative_model_paths_and_replacement_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            path.write_bytes(b"first")
            folders = SimpleNamespace(get_full_path_or_raise=Mock(return_value=str(path)))
            with patch.dict(sys.modules, {"folder_paths": folders}):
                before = models.fingerprint("upscale_models", "nested/model.pth")
                path.write_bytes(b"replacement")
                after = models.fingerprint("upscale_models", "nested/model.pth")
                self.assertNotEqual(before, after)

    def test_absolute_and_parent_paths_are_rejected(self):
        for name in ("/private/model.pth", "../model.pth", "a/../../model.pth", r"C:\model.pth"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    models.model_path("upscale_models", name)

    def test_missing_weights_produce_an_actionable_error(self):
        folders = SimpleNamespace(get_full_path_or_raise=Mock(side_effect=FileNotFoundError))
        with patch.dict(sys.modules, {"folder_paths": folders}):
            with self.assertRaisesRegex(ValueError, "Install.*checkpoints"):
                models.model_path("checkpoints", "missing.safetensors")

    def test_missing_optional_sam_does_not_prevent_registration(self):
        self.assertEqual(
            set(package.NODE_CLASS_MAPPINGS), {"NormaDramaMotionPrepare", "NormaAlignedFaceRestore"}
        )
        with patch.dict(sys.modules, {"segment_anything": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-sam.txt"):
                motion_backend._sam_predictor("sam_vit_b_test.pth", Mock())


class MotionTests(unittest.TestCase):
    def test_old_required_inputs_and_output_order_are_preserved(self):
        folders = SimpleNamespace(
            models_dir="models",
            add_model_folder_path=Mock(),
            get_filename_list=Mock(return_value=[]),
        )
        with patch.dict(sys.modules, {"folder_paths": folders}):
            schema = package.NormaDramaMotionPrepare.INPUT_TYPES()
        self.assertEqual(
            set(schema["required"]),
            {
                "images",
                "segment_person",
                "source_fps",
                "target_fps",
                "max_frames",
                "person_padding",
                "mask_expand",
                "mask_block",
            },
        )
        self.assertEqual(
            package.NormaDramaMotionPrepare.RETURN_NAMES,
            ("pose", "face", "background", "person_mask"),
        )
        self.assertIn("pose_model", schema["optional"])

    def test_resampling_selects_original_frames_and_drops_alpha(self):
        images = torch.arange(10, dtype=torch.float32).reshape(10, 1, 1, 1).expand(10, 8, 8, 4) / 10
        with patch.object(motion_backend, "prepare_frames", return_value="outputs") as backend:
            result = package.NormaDramaMotionPrepare().prepare(
                images, False, 30, 15, 77, 16, 10, 32
            )
        self.assertEqual(result, "outputs")
        selected = backend.call_args.args[0]
        self.assertEqual(tuple(selected.shape), (5, 8, 8, 3))
        self.assertTrue(
            torch.allclose(selected[:, 0, 0, 0], torch.tensor([0.0, 0.2, 0.4, 0.6, 0.8]))
        )

    def test_nonfinite_motion_input_is_rejected(self):
        with self.assertRaises(ValueError):
            package.NormaDramaMotionPrepare().prepare(
                torch.full((1, 8, 8, 3), float("inf")), False, 24, 16, 77, 16, 10, 32
            )

    def test_without_segmentation_never_loads_sam_and_returns_original_background(self):
        images = torch.rand(2, 32, 32, 3)
        geometry = [([], [])] * 2
        modules = comfy_modules()
        with patch.dict(sys.modules, modules):
            with patch.object(
                motion_backend, "_pose_outputs", return_value=(images, images, geometry)
            ):
                with patch.object(motion_backend, "_sam_predictor") as load:
                    _, _, background, mask = motion_backend.prepare_frames(
                        images, False, 16, 10, 32, "pose", "sam"
                    )
        load.assert_not_called()
        self.assertTrue(torch.equal(background, images))
        self.assertEqual(float(mask.sum()), 0)

    def test_cancellation_releases_the_sam_model(self):
        images = torch.rand(1, 32, 32, 3)
        modules = comfy_modules()
        modules["comfy.model_management"].throw_exception_if_processing_interrupted.side_effect = [
            None,
            RuntimeError("cancelled"),
        ]
        predictor = Mock()
        with patch.dict(sys.modules, modules):
            with patch.object(
                motion_backend, "_pose_outputs", return_value=(images, images, [([], [])])
            ):
                with patch.object(motion_backend, "_sam_predictor", return_value=predictor):
                    with self.assertRaisesRegex(RuntimeError, "cancelled"):
                        motion_backend.prepare_frames(images, True, 16, 10, 32, "pose", "sam")
        predictor.model.cpu.assert_called_once()

    def test_person_mask_and_background_have_complementary_pixels(self):
        import numpy as np

        images = torch.ones(1, 64, 64, 3)
        points, scores = [(32, 32)] * 133, [0.9] * 133
        candidate = np.zeros((1, 64, 64), dtype=bool)
        candidate[:, 16:48, 16:48] = True
        predictor = Mock()
        predictor.predict.return_value = candidate, [0.8], None
        with patch.dict(sys.modules, comfy_modules()):
            with patch.object(
                motion_backend, "_pose_outputs", return_value=(images, images, [(points, scores)])
            ):
                with patch.object(motion_backend, "_sam_predictor", return_value=predictor):
                    _, _, background, mask = motion_backend.prepare_frames(
                        images, True, 0, 0, 8, "pose", "sam"
                    )
        self.assertEqual(tuple(mask.shape), (1, 64, 64))
        self.assertEqual(mask.dtype, torch.float32)
        self.assertTrue(torch.equal(background + mask[..., None], images))
        self.assertEqual(float(mask[0, 32, 32]), 1)
        self.assertEqual(float(mask[0, 0, 0]), 0)
        predictor.model.cpu.assert_called_once()

    def test_sam_construction_failure_releases_a_partly_loaded_model(self):
        model = Mock()
        model.to.side_effect = RuntimeError("out of memory")
        sam = SimpleNamespace(
            SamPredictor=Mock(), sam_model_registry={"vit_b": Mock(return_value=model)}
        )
        with patch.dict(sys.modules, {"segment_anything": sam}):
            with patch.object(motion_backend, "model_path", return_value="model.pth"):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    motion_backend._sam_predictor(
                        "sam_vit_b_01ec64.pth", comfy_modules()["comfy.model_management"]
                    )
        model.cpu.assert_called_once()
