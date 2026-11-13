import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("norma_drama_under_test", ROOT / "__init__.py")
package = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = package
SPEC.loader.exec_module(package)


def comfy_modules():
    comfy = ModuleType("comfy")
    management = ModuleType("comfy.model_management")
    management.get_torch_device = Mock(return_value="cpu")
    management.free_memory = Mock()
    management.module_size = Mock(return_value=1)
    management.throw_exception_if_processing_interrupted = Mock()
    utils = ModuleType("comfy.utils")
    utils.load_torch_file = Mock(return_value={})
    comfy.model_management = management
    comfy.utils = utils
    return {"comfy": comfy, "comfy.model_management": management, "comfy.utils": utils}
