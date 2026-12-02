import base64
import copy
import os
import struct
import tempfile
import threading
from pathlib import Path

import runpod
import secrets
import torch

os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("ATTN_BACKEND", "xformers")

from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import postprocessing_utils

MODEL_ID = "microsoft/TRELLIS-text-xlarge"
MAX_GLB_BYTES = 8 * 1024 * 1024
pipeline = None
pipeline_lock = threading.Lock()


def get_pipeline():
    global pipeline
    if pipeline is None:
        with pipeline_lock:
            if pipeline is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("TRELLIS requires an NVIDIA GPU")
                Path(os.environ.get("HF_HOME", "/workspace/huggingface")).mkdir(parents=True, exist_ok=True)
                loaded = TrellisTextTo3DPipeline.from_pretrained(MODEL_ID)
                loaded.cuda()
                pipeline = loaded
    return pipeline


def handler(job):
    job_input = job.get("input", {})
    prompt = job_input.get("prompt")
    seed = job_input.get("seed", -1)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
        raise ValueError("prompt must contain 1-1000 characters")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < -1 or seed > 2_147_483_647:
        raise ValueError("seed must be -1 or a positive 32-bit integer")

    effective_seed = secrets.randbelow(2_147_483_647) if seed == -1 else seed
    with torch.no_grad():
        outputs = get_pipeline().run(prompt.strip(), seed=effective_seed, formats=["mesh", "gaussian"])

    def exportable_copy(value):
        result = copy.copy(value)
        for name, attribute in vars(value).items():
            if isinstance(attribute, torch.Tensor):
                setattr(result, name, attribute.clone())
        return result

    appearance = exportable_copy(outputs["gaussian"][0])
    mesh = exportable_copy(outputs["mesh"][0])
    with torch.enable_grad():
        glb = postprocessing_utils.to_glb(
            appearance,
            mesh,
            simplify=0.98,
            texture_size=512,
        )
    with tempfile.TemporaryDirectory(prefix="kerniq-trellis-") as directory:
        output_path = Path(directory) / "asset.glb"
        glb.export(str(output_path))
        data = output_path.read_bytes()

    if len(data) > MAX_GLB_BYTES:
        raise RuntimeError("Generated GLB exceeds the 8 MiB output limit")
    if len(data) < 20 or data[:4] != b"glTF" or struct.unpack_from("<I", data, 4)[0] != 2:
        raise RuntimeError("Generated output is not a valid GLB 2.0 file")
    if struct.unpack_from("<I", data, 8)[0] != len(data):
        raise RuntimeError("Generated GLB length is invalid")

    return {
        "result": f"data:model/gltf-binary;base64,{base64.b64encode(data).decode('ascii')}",
        "seed": effective_seed,
    }


runpod.serverless.start({"handler": handler})
