"""
Diffusion-based face-identity forgery backends. Wraps three SOTA methods:

  • IP-Adapter-FaceID (h94/IP-Adapter-FaceID, sd1.5)
  • InstantID         (InstantX/InstantID, sdxl)
  • PuLID             (guozinan/PuLID, sdxl)

Models are loaded lazily on first use to avoid paying the SD load cost unless
an operator is actually called. All weights come from the user's
third_party_models/ directory — there is no HuggingFace hub access at runtime
EXCEPT for the base SD model, which is auto-downloaded once and then cached.

Usage via toolbox.diffusion operators; the paper categorises these as
`style-based synthesis` (§Data Generation Pipeline).
"""
import os
import threading
from typing import Optional

import numpy as np
import torch
from PIL import Image


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TPM = os.path.join(ROOT, "third_party_models")

# ---- preferred base models (auto-download via diffusers on first use) ----
SD15_BASE = os.environ.get("A4FF_SD15_BASE", "runwayml/stable-diffusion-v1-5")
SDXL_BASE = os.environ.get("A4FF_SDXL_BASE", "stabilityai/stable-diffusion-xl-base-1.0")
FLUX_BASE = os.environ.get("A4FF_FLUX_BASE", "black-forest-labs/FLUX.1-schnell")

# PuLID-FLUX weights are bundled under pulid/
PULID_FLUX_CKPT = os.path.join(TPM, "pulid", "pulid_flux_v0.9.1.safetensors")

IPADAPTER_FACEID_CKPT = os.path.join(
    TPM, "ip_adapter_faceid", "ip-adapter-faceid-plusv2_sd15.bin"
)
INSTANTID_CKPT = os.path.join(TPM, "instantid")
PULID_CKPT = os.path.join(TPM, "pulid", "pulid_v1.1.safetensors")

_LOCK = threading.Lock()
_CACHE: dict = {}


# -------------------------------------------------------------------------
def _detect_face_embedding(image: Image.Image, device: str = "cuda"):
    """Return (face_image_aligned, 512d_embedding) via insightface."""
    from .insightface_backend import _lazy_init
    fa, _ = _lazy_init(device=device)
    arr = np.array(image.convert("RGB"))[..., ::-1].copy()
    faces = fa.get(arr)
    if not faces:
        return None, None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face, face.normed_embedding


# -------------------------------------------------------------------------
def _get_ipadapter_faceid(device="cuda"):
    with _LOCK:
        if "ipa_faceid" in _CACHE:
            return _CACHE["ipa_faceid"]
        from diffusers import StableDiffusionPipeline, DDIMScheduler
        pipe = StableDiffusionPipeline.from_pretrained(
            SD15_BASE, torch_dtype=torch.float16, safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)

        # Load IP-Adapter-FaceID weights
        pipe.load_ip_adapter(
            os.path.dirname(IPADAPTER_FACEID_CKPT),
            subfolder=".",
            weight_name=os.path.basename(IPADAPTER_FACEID_CKPT),
            image_encoder_folder=None,     # FaceID variant uses identity embedding, not CLIP
        )
        _CACHE["ipa_faceid"] = pipe
        return pipe


def ipadapter_faceid_swap(
    src: Image.Image,
    donor: Optional[Image.Image] = None,
    prompt: str = "photo of a person, realistic, 4k, cinematic",
    negative_prompt: str = "cartoon, lowres, blurry, deformed",
    num_steps: int = 20,
    scale: float = 0.7,
    device: str = "cuda",
    seed: int = 0,
) -> Image.Image:
    """
    Generate a new face whose IDENTITY is taken from `donor` (or `src` if
    `donor` is None) and whose content is SD-generated under `prompt`.
    Returns a PIL RGB image at 512×512.
    """
    try:
        pipe = _get_ipadapter_faceid(device=device)
        ref = donor if donor is not None else src
        _, emb = _detect_face_embedding(ref, device=device)
        if emb is None:
            return src
        emb_t = torch.from_numpy(emb).unsqueeze(0).to(device, dtype=torch.float16)

        pipe.set_ip_adapter_scale(scale)
        out = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            ip_adapter_image_embeds=[emb_t],
            num_inference_steps=num_steps,
            guidance_scale=5.0,
            generator=torch.Generator(device).manual_seed(seed),
        ).images[0]
        return out
    except Exception as e:
        print(f"[diffusion.ipa_faceid] fallback: {e}")
        return src


# -------------------------------------------------------------------------
def _get_instantid(device="cuda"):
    with _LOCK:
        if "instantid" in _CACHE:
            return _CACHE["instantid"]
        # InstantID needs StableDiffusionXLInstantIDPipeline which is a
        # community pipeline; load via diffusers' custom_pipeline hook. If
        # that fails the operator falls back to ipa_faceid.
        from diffusers import StableDiffusionXLPipeline, ControlNetModel, DDIMScheduler
        try:
            from diffusers.pipelines import DiffusionPipeline
            controlnet = ControlNetModel.from_pretrained(
                os.path.join(INSTANTID_CKPT, "ControlNetModel"),
                torch_dtype=torch.float16,
            )
            pipe = DiffusionPipeline.from_pretrained(
                SDXL_BASE,
                controlnet=controlnet,
                custom_pipeline="diffusers/example_community/ip_adapter_face_id",
                torch_dtype=torch.float16,
            )
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.load_ip_adapter_instantid(os.path.join(INSTANTID_CKPT, "ip-adapter.bin"))
            pipe.to(device)
            pipe.set_progress_bar_config(disable=True)
            _CACHE["instantid"] = pipe
            return pipe
        except Exception as e:
            print(f"[diffusion.instantid] load failed: {e}")
            _CACHE["instantid"] = None
            return None


def instantid_swap(
    src: Image.Image,
    donor: Optional[Image.Image] = None,
    prompt: str = "film still, professional portrait photography, cinematic",
    negative_prompt: str = "cartoon, lowres, blurry, deformed",
    num_steps: int = 30,
    scale: float = 0.8,
    controlnet_scale: float = 0.8,
    device: str = "cuda",
    seed: int = 0,
) -> Image.Image:
    pipe = _get_instantid(device=device)
    if pipe is None:
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)
    try:
        ref = donor if donor is not None else src
        face, emb = _detect_face_embedding(ref, device=device)
        if face is None:
            return src
        emb_t = torch.from_numpy(emb).unsqueeze(0).to(device, dtype=torch.float16)

        # 5-point landmarks → InstantID kps image
        from PIL import ImageDraw
        kps = Image.new("RGB", ref.size, (0, 0, 0))
        d = ImageDraw.Draw(kps)
        for pt, color in zip(face.kps, [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]):
            x, y = int(pt[0]), int(pt[1])
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color)

        out = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_embeds=emb_t,
            image=kps,
            ip_adapter_scale=scale,
            controlnet_conditioning_scale=controlnet_scale,
            num_inference_steps=num_steps,
            generator=torch.Generator(device).manual_seed(seed),
        ).images[0]
        return out
    except Exception as e:
        print(f"[diffusion.instantid] fallback: {e}")
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)


# -------------------------------------------------------------------------
def _get_pulid(device="cuda"):
    """PuLID requires a custom pipeline (https://github.com/ToTheBeginning/PuLID);
    weights alone are not enough. We therefore attempt a diffusers-based
    minimal integration via the pulid-diffusers port if installed, else
    fall back to IP-Adapter-FaceID."""
    with _LOCK:
        if "pulid" in _CACHE:
            return _CACHE["pulid"]
        try:
            # PuLID is not yet in upstream diffusers. We probe for the
            # community `pulid_diffusers` bridge package; if absent the
            # operator transparently falls back.
            import pulid_diffusers  # type: ignore  # noqa: F401
            from pulid_diffusers import PuLIDPipeline
            pipe = PuLIDPipeline.from_pretrained(
                SDXL_BASE,
                pulid_ckpt=PULID_CKPT,
                torch_dtype=torch.float16,
            ).to(device)
            pipe.set_progress_bar_config(disable=True)
            _CACHE["pulid"] = pipe
            return pipe
        except Exception as e:
            print(f"[diffusion.pulid] pulid_diffusers not installed: {e}")
            _CACHE["pulid"] = None
            return None


def pulid_swap(
    src: Image.Image,
    donor: Optional[Image.Image] = None,
    prompt: str = "a photo of a person, natural lighting, high detail",
    num_steps: int = 30,
    scale: float = 0.8,
    device: str = "cuda",
    seed: int = 0,
) -> Image.Image:
    pipe = _get_pulid(device=device)
    if pipe is None:
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)
    try:
        ref = donor if donor is not None else src
        out = pipe(
            prompt=prompt,
            id_image=ref,
            id_scale=scale,
            num_inference_steps=num_steps,
            generator=torch.Generator(device).manual_seed(seed),
        ).images[0]
        return out
    except Exception as e:
        print(f"[diffusion.pulid] fallback: {e}")
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)


# -------------------------------------------------------------------------
# Flux (paper §Action: "Style-Based Synthesis ... e.g. Flux Pro")
#
# We use the PuLID-FLUX bridge if installed (pulid_flux from github), else
# gracefully fall back to vanilla FLUX text-to-image with a prompt that
# mentions the identity in natural language. When neither is available we
# fall back to IP-Adapter-FaceID. This guarantees the pipeline never blocks.
# -------------------------------------------------------------------------
def _get_flux(device="cuda"):
    with _LOCK:
        if "flux" in _CACHE:
            return _CACHE["flux"]
        # Try pulid-flux first (preserves identity via flux)
        try:
            from pulid.pipeline_flux import PuLIDPipeline  # github: ToTheBeginning/PuLID
            pipe = PuLIDPipeline(
                FLUX_BASE,
                pulid_ckpt=PULID_FLUX_CKPT,
                device=device,
                dtype=torch.bfloat16,
            )
            _CACHE["flux"] = ("pulid_flux", pipe)
            return _CACHE["flux"]
        except Exception:
            pass
        # Vanilla FLUX text-to-image (no identity conditioning; paper allows
        # style-only regeneration as a forgery type).
        try:
            from diffusers import FluxPipeline
            pipe = FluxPipeline.from_pretrained(FLUX_BASE, torch_dtype=torch.bfloat16)
            pipe.to(device)
            pipe.set_progress_bar_config(disable=True)
            _CACHE["flux"] = ("vanilla_flux", pipe)
            return _CACHE["flux"]
        except Exception as e:
            print(f"[diffusion.flux] FLUX not available: {e}")
            _CACHE["flux"] = (None, None)
            return _CACHE["flux"]


def flux_swap(
    src: Image.Image,
    donor: Optional[Image.Image] = None,
    prompt: str = "a photo-realistic portrait of a person, Hasselblad style, 4k",
    num_steps: int = 4,     # FLUX-schnell converges in 4 steps
    scale: float = 0.8,
    device: str = "cuda",
    seed: int = 0,
) -> Image.Image:
    kind, pipe = _get_flux(device=device)
    if pipe is None:
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)
    try:
        ref = donor if donor is not None else src
        if kind == "pulid_flux":
            out = pipe.generate(
                prompt=prompt, id_image=ref,
                id_weight=scale, num_steps=num_steps,
                seed=seed,
            )
            return out if isinstance(out, Image.Image) else out.images[0]
        # vanilla flux
        out = pipe(
            prompt=prompt,
            num_inference_steps=num_steps,
            guidance_scale=0.0,
            generator=torch.Generator(device).manual_seed(seed),
        ).images[0]
        return out
    except Exception as e:
        print(f"[diffusion.flux] fallback: {e}")
        return ipadapter_faceid_swap(src, donor, prompt=prompt, device=device, seed=seed)
