"""
Forgery operator base class.

Every operator in the toolbox is a callable `Operator(image, **params) -> image`
together with metadata (category, cost, param schema). Operators are
deterministic given their params so the memory+reflection loop can reason
about which params to prefer/avoid.

Real implementations (DeepFaceLab / SimSwap / StarGAN / etc.) are heavy. This
module therefore exposes two tiers:

  * a fast "simulated" mode that applies a lightweight perturbation (blur,
    warp, face-region overlay) AND records the claimed op so Phase 2 can
    reason about it. This lets the full pipeline run without GPU-hungry
    forgery tools.
  * an "external" mode where a subclass can plug in a real model and override
    `_apply`. The rest of the pipeline (ARS, memory, social sim) is unchanged.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

from PIL import Image


@dataclass
class OpMeta:
    name: str
    category: str                 # identity | attribute | style
    description: str
    params_schema: Dict[str, Any] = field(default_factory=dict)
    cost: float = 1.0             # relative compute cost (affects sampling)


class Operator(ABC):
    meta: OpMeta

    def __call__(self, image: Image.Image, **params) -> Image.Image:
        return self._apply(image, **params)

    @abstractmethod
    def _apply(self, image: Image.Image, **params) -> Image.Image:
        ...

    def to_desc(self) -> str:
        return f"{self.meta.name} ({self.meta.category}): {self.meta.description}"
