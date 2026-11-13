# Norma Drama

Maintain two optional ComfyUI nodes and their model/tensor adapters. Workflow definitions,
business APIs, scheduling, deployment state and model weights belong elsewhere.

- Preserve existing node IDs and required parameter names; document behavior changes.
- Use ComfyUI model paths and native SDPose. No host Python, subprocess backend,
  automatic model downloads, startup pip installation or fixed container paths.
- Keep SAM optional and imported only for person segmentation.
- Use CPU tensors for local tests. Do not invoke local CUDA/MPS or build containers.
- Run `python -m unittest discover -s tests -v`, `ruff check .` and `ruff format --check .`.
- GitHub Actions must use self-hosted Linux x86_64 runners. Keep the public repository's
  checks manually dispatched; do not run untrusted pull requests on a self-hosted runner.
- Source publication and CPU checks do not establish GPU, workflow or production acceptance.
