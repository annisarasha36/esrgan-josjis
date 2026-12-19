# ============================================================
# ESRGAN JOSJIS - INFERENCE ENGINE
# ============================================================

import io
import json
import time
import hashlib
import importlib.util

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPORT_DIR = PROJECT_ROOT / "exports" / "exp_001"

METADATA_PATH = EXPORT_DIR / "model_metadata.json"

METHODS = [
    "Bicubic",
    "RRDBNet-L1",
    "ESRGAN-Best",
    "ESRGAN-Final"
]

SCALE = 4

MAX_LR_PIXELS =262144

MAX_LR_SIDE = 512

MAX_HR_PIXELS = MAX_LR_PIXELS * SCALE**2

torch.set_num_threads(2)

torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cudnn.allow_tf32 = False

torch.backends.cudnn.benchmark = False

torch.backends.cudnn.deterministic = True


# ============================================================
# METADATA AND INTEGRITY CHECK
# ============================================================

def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_metadata():

    with open(METADATA_PATH, encoding="utf-8") as file:

        metadata = json.load(file)

    if metadata["scale"] != SCALE:

        raise ValueError(
            "Unexpected model scale."
        )

    return metadata


METADATA = load_metadata()


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(method, device):

    if method not in METADATA["models"]:

        raise ValueError("Unknown model.")

    architecture_path = (
        EXPORT_DIR / METADATA["architecture_file"]
    )

    if file_sha256(architecture_path) != (
        METADATA["architecture_sha256"]
    ):

        raise RuntimeError(
            "Architecture integrity check failed."
        )

    specification = importlib.util.spec_from_file_location(
        "deployment_rrdbnet",
        architecture_path
    )

    module = importlib.util.module_from_spec(
        specification
    )

    specification.loader.exec_module(module)

    model_info = METADATA["models"][method]

    weights_path = (
        EXPORT_DIR / model_info["filename"]
    )

    if file_sha256(weights_path) != (
        model_info["file_sha256"]
    ):

        raise RuntimeError(
            "Model weight integrity check failed."
        )

    model = module.RRDBNet(
        **METADATA["architecture_config"]
    )

    weights = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        weights,
        strict=True
    )

    model = model.to(device)

    model.eval()

    model.requires_grad_(False)

    return model


# ============================================================
# IMAGE UTILITIES
# ============================================================

def decode_image(
    image_bytes,
    max_pixels=MAX_LR_PIXELS,
    max_side=MAX_LR_SIDE
):

    with Image.open(io.BytesIO(image_bytes)) as image:

        width, height = image.size

        if (
            width * height > max_pixels
            or max(width, height) > max_side
        ):

            raise ValueError(
                f"Image {width} × {height} exceeds "
                "the demo size limit."
            )

        return ImageOps.exif_transpose(
            image
        ).convert("RGB")


def image_to_tensor(image):

    array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
    )


def tensor_to_image(tensor):

    array = (
        tensor.detach()
        .float()
        .cpu()
        .clamp(0, 1)
        .squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    array = np.rint(
        array * 255.0
    ).astype(np.uint8)

    return Image.fromarray(array)


def image_to_png(image):

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


def synchronize(device):

    if str(device).startswith("cuda"):

        torch.cuda.synchronize(device)


# ============================================================
# TILED INFERENCE
# ============================================================

@torch.inference_mode()
def tiled_inference(
    model,
    lr,
    device,
    tile_size=128,
    halo=128
):

    _, _, height, width = lr.shape

    output = torch.empty(
        (1, 3, height * SCALE, width * SCALE),
        dtype=torch.float32,
        device="cpu"
    )

    for y in range(0, height, tile_size):

        for x in range(0, width, tile_size):

            y_end = min(y + tile_size, height)

            x_end = min(x + tile_size, width)

            py0 = max(0, y - halo)

            px0 = max(0, x - halo)

            py1 = min(height, y_end + halo)

            px1 = min(width, x_end + halo)

            tile = lr[
                :, :, py0:py1, px0:px1
            ].to(device)

            sr_tile = model(tile)

            cy0 = (y - py0) * SCALE

            cx0 = (x - px0) * SCALE

            cy1 = cy0 + (y_end - y) * SCALE

            cx1 = cx0 + (x_end - x) * SCALE

            output[
                :,
                :,
                y * SCALE:y_end * SCALE,
                x * SCALE:x_end * SCALE
            ] = sr_tile[
                :, :, cy0:cy1, cx0:cx1
            ].float().cpu()

            del tile, sr_tile

    return output


# ============================================================
# SUPER-RESOLUTION
# ============================================================

@torch.inference_mode()
def run_super_resolution(
    lr,
    method,
    device,
    model=None
):

    synchronize(device)

    start_time = time.perf_counter()

    inference_mode = "Full image"

    if method == "Bicubic":

        sr = F.interpolate(
            lr.to(device),
            scale_factor=SCALE,
            mode="bicubic",
            align_corners=False
        ).float().cpu()

    else:

        if model is None:
            raise ValueError(
                "Generator model is required."
            )

        input_pixels = lr.shape[-2] * lr.shape[-1]

        if str(device) == "cpu" and input_pixels > 65536:

            inference_mode = "Tiled inference"

            sr = tiled_inference(
                model,
                lr,
                device,
                tile_size=128,
                halo=128
            )

        else:

            try:

                sr = model(
                    lr.to(device)
                ).float().cpu()

            except torch.cuda.OutOfMemoryError:

                if not str(device).startswith("cuda"):
                    raise

                torch.cuda.empty_cache()

                inference_mode = "Tiled inference"

                sr = tiled_inference(
                    model,
                    lr,
                    device
                )

    expected_shape = (
        1,
        3,
        lr.shape[-2] * SCALE,
        lr.shape[-1] * SCALE
    )

    if tuple(sr.shape) != expected_shape:

        raise RuntimeError(
            "Invalid super-resolution output shape."
        )

    if not torch.isfinite(sr).all().item():

        raise RuntimeError(
            "Non-finite model output."
        )

    sr = sr.clamp(0, 1)

    synchronize(device)

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    return sr, elapsed_seconds, inference_mode


# ============================================================
# OPTIONAL GROUND TRUTH EVALUATION
# ============================================================

@torch.inference_mode()
def evaluate_image(
    sr,
    hr,
    lpips_model,
    device
):

    if sr.shape != hr.shape:

        raise ValueError(
            "SR and HR dimensions must match."
        )

    # Border crop = 4, consistent with test evaluation
    border = 4

    sr_crop = sr[
        :, :, border:-border, border:-border
    ].clamp(0, 1)

    hr_crop = hr[
        :, :, border:-border, border:-border
    ].clamp(0, 1)

    sr_array = (
        sr_crop.squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    hr_array = (
        hr_crop.squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    if np.array_equal(sr_array, hr_array):

        psnr = float("inf")

    else:

        psnr = peak_signal_noise_ratio(
            hr_array,
            sr_array,
            data_range=1.0
        )

    ssim = structural_similarity(
        hr_array,
        sr_array,
        channel_axis=-1,
        data_range=1.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False
    )

    lpips_score = lpips_model(
        sr_crop.to(device) * 2 - 1,
        hr_crop.to(device) * 2 - 1
    ).mean().item()

    return {
        "PSNR (dB)": float(psnr),
        "SSIM": float(ssim),
        "LPIPS": float(lpips_score)
    }