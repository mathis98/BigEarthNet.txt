import json
import os

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError
from safetensors.torch import load_file


def load_from_hub(repo_id, revision=None, model_cls=None, **overrides):
    """Build MultiSpectralInternVL from its public base weights and load the
    fine-tuned parameters (LoRA + S1/S2 projections) from a Hub repo.

    repo_id: local folder, "<user>/<repo>", or "<user>/<repo>/<subfolder>" for repos
        that hold several models in subfolders (e.g. "hacktron3/InternVL_Star/VQA").
    overrides: extra constructor arguments, e.g. output_json_path="results.json".
    """
    if model_cls is None:
        from models.MultiSpectralInternVL import MultiSpectralInternVL as model_cls

    local = os.path.isdir(repo_id)
    parts = repo_id.split("/")
    repo, subfolder = "/".join(parts[:2]), "/".join(parts[2:]) or None

    def fetch(filename):
        # Local folder (e.g. from export_checkpoints.py) or Hub repo (+ subfolder).
        if local:
            return os.path.join(repo_id, filename)
        try:
            return hf_hub_download(
                repo, filename, subfolder=subfolder, revision=revision
            )
        except RepositoryNotFoundError as e:
            raise FileNotFoundError(
                f"{repo_id!r} is neither a local folder (cwd: {os.getcwd()}) "
                f"nor an accessible Hugging Face repo"
            ) from e

    with open(fetch("config.json")) as f:
        hparams = json.load(f)
    hparams.update(overrides)

    model = model_cls(**hparams)
    sd = load_file(fetch("model.safetensors"))

    # strict=False because frozen base weights are not in the file.
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys:
        raise KeyError(f"Unexpected keys in {repo_id}: {res.unexpected_keys[:5]}")
    not_loaded = {n for n, p in model.named_parameters() if p.requires_grad} - sd.keys()
    if not_loaded:
        raise KeyError(
            f"Trained parameters missing in {repo_id}: {sorted(not_loaded)[:5]}"
        )
    return model
