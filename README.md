# Agent4FaceForgery: Multi-Agent LLM Framework for Realistic Face Forgery Detection(CVPR 2026)

Official implementation of the paper **Agent4FaceForgery: Multi-Agent LLM Framework for Realistic Face Forgery Detection**.

---

## 🌟 Overview

Face forgery detection faces a critical challenge: a persistent gap between offline benchmarks and real-world efficacy. We attribute this to the **ecological invalidity** of current training data, which fails to capture the diverse human intents, iterative processes of forgery creation, and complex social media interactions.

**Agent4FaceForgery** introduces a multi-agent framework to bridge this gap:

* **Realistic Forgery Simulation**: Agents act as human creators with unique profiles and memories, iteratively refining forgeries to achieve high realism.
* **Social Context Modeling**: A simulated environment where roles like Critic, Auditor, and Watcher interact with images to generate nuanced labels based on **text-image consistency** ($\delta$), moving beyond simple binary classification ($y$).
* **Quality Control**: An **Adaptive Rejection Sampling (ARS)** mechanism ensures the synthesized dataset is both high-quality and adversarial.

---

## 🚀 News

* **[2026/03]**: Repository initialization. **Code, simulated trajectories, and model weights are coming soon!** Stay tuned for the official release.

---

## 📊 Key Highlights

* **Human-Centric Design**: Captures human forgery genes through quantifiable traits like frequency, diversity, and conformity.
* **Adversarial Social Trajectories**: Uses a specialized **Gemini Auditor** role to generate intentionally deceptive claims, creating challenging negative samples for multimodal detectors.
* **Plug-and-Play Value**: Training detectors (CLIP, LLaVA, Xception) on our simulation-driven data yields significant generalization gains.

| Dataset | Metric | Baseline (FF++) | **A4FF Augmented** | Improvement |
| --- | --- | --- | --- | --- |
| **Celeb-DF** | AUC (%) | 83.2 | **92.2** | **+9.0** |
| **WildDeepfake** | AUC (%) | 69.9 | **86.5** | **+16.6** |
| **DFDC-P** | AUC (%) | 71.3 | **88.1** | **+16.8** |

---

## 📂 Framework Release Plan

* [ ] **Agent Cognitive Core**: Implementation of Profile, Memory, and Action modules.
* [ ] **Forgery Toolbox**: Probabilistic selection logic for FaceSwap, StarGAN, and Flux Pro.
* [ ] **ARS Logic**: Code for the data-driven adaptive quality gate.
* [ ] **A4FF-25K Dataset**: Release of 25,000 realistic multimodal image-text pairs with consistency labels.

---

## 📝 Citation

If you find our framework or upcoming data useful for your research, please cite:

```bibtex
@article{lai2025agent4faceforgery,
  title={Agent4FaceForgery: Multi-Agent LLM Framework for Realistic Face Forgery Detection},
  author={Lai, Yingxin and Yu, Zitong and Wang, Jun and Shen, Linlin and Xu, Yong and Cao, Xiaochun},
  journal={arXiv preprint arXiv:2509.12546},
  year={2025}
}

```

 
