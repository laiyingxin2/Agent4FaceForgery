#!/usr/bin/env bash
# Offline smoke test: exercises toolbox + ARS + memory WITHOUT any LLM or
# network call. Run before kicking off a long Phase-1 job.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"

"$PY" - <<'PY'
import os, sys
ROOT = os.path.abspath('.')
for p in (ROOT, os.path.dirname(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from PIL import Image
import numpy as np, random

try:
    from toolbox import OPERATORS
    from simulation.ars import AdaptiveRejectionSampler
    from simulation.memory import AgentMemory
except ImportError:
    from Agent4FaceForgery.toolbox import OPERATORS
    from Agent4FaceForgery.simulation.ars import AdaptiveRejectionSampler
    from Agent4FaceForgery.simulation.memory import AgentMemory

# 1) toolbox
img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype('uint8'))
for name, op in list(OPERATORS.items())[:4]:
    assert op(img).size == img.size, name
print('[ok] toolbox')

# 2) ARS
ars = AdaptiveRejectionSampler(lam=0.5, n_warmup=5, tau_warmup=0.2, quantile=0.4)
random.seed(0)
for _ in range(40):
    ars.decide(random.random(), random.random())
assert ars.stats()['accepted'] > 0
print('[ok] ARS', ars.stats())

# 3) Memory (no reflection trigger)
class FakeLLM:
    def chat(self, *a, **kw): return ''
m = AgentMemory(llm_client=FakeLLM(), reflection_threshold=100)
m.add_factual('hello', {})
assert 'hello' in m.format_for_prompt('query')
print('[ok] memory')

print('SMOKE OK')
PY
