"""
Unified OpenAI-compatible chat client with exponential-backoff retry and
token accounting. Shared by every module (creator, social, judge, reflector)
so there is exactly one place where LLM calls happen.
"""
import base64
import io
import os
import threading
import time
from typing import Dict, List, Optional, Union

from PIL import Image


class LLMClient:
    """
    Thin wrapper around the OpenAI python SDK. Accepts `base_url` so any
    OpenAI-compatible endpoint (vLLM server, Azure, etc.) works.

    Supports multimodal calls if the underlying model (gpt-4o family or a
    served LLaVA) understands the OpenAI `image_url` content-part schema.
    """

    def __init__(self, args):
        self.args = args
        self.model = args.llm_model
        self.timeout = args.llm_timeout
        self.max_retries = args.llm_max_retries
        self.base_url = args.llm_base_url

        # Lazy import so modules that never touch the LLM can still import the
        # package without openai installed.
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export your OpenAI-compatible key "
                "(OpenAI, vLLM, Together, Azure, …) before running the pipeline."
            )
        kwargs = {"api_key": api_key, "timeout": self.timeout}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)

        self.total_k_tokens = 0.0
        self._tok_lock = threading.Lock()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def image_to_data_url(image: Union[str, Image.Image]) -> str:
        if isinstance(image, str):
            with open(image, "rb") as f:
                raw = f.read()
            ext = os.path.splitext(image)[1].lstrip(".").lower() or "png"
        else:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            raw = buf.getvalue()
            ext = "png"
        b64 = base64.b64encode(raw).decode()
        return f"data:image/{ext};base64,{b64}"

    def build_image_message(
        self, prompt: str, images: Optional[List[Union[str, Image.Image]]] = None
    ) -> List[Dict]:
        content: List[Dict] = [{"type": "text", "text": prompt}]
        for img in images or []:
            content.append(
                {"type": "image_url", "image_url": {"url": self.image_to_data_url(img)}}
            )
        return content

    # ------------------------------------------------------------------
    # core call
    # ------------------------------------------------------------------
    def chat(
        self,
        system: Optional[str],
        user: Union[str, List[Dict]],
        temperature: float = 0.3,
        max_tokens: int = 1000,
    ) -> str:
        messages: List[Dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        wait = 1
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    with self._tok_lock:
                        self.total_k_tokens += usage.total_tokens / 1000.0
                return resp.choices[0].message.content or ""
            except Exception as e:  # broad: network / rate-limit / timeout
                if attempt == self.max_retries - 1:
                    raise
                print(f"[LLMClient] attempt {attempt + 1} failed: {e}; sleeping {wait}s")
                time.sleep(wait)
                wait = min(wait * 2, 16)
        return ""

    def chat_multimodal(
        self,
        system: Optional[str],
        prompt: str,
        images: Optional[List[Union[str, Image.Image]]] = None,
        temperature: float = 0.3,
        max_tokens: int = 1000,
    ) -> str:
        user_content = self.build_image_message(prompt, images)
        return self.chat(system, user_content, temperature=temperature, max_tokens=max_tokens)
