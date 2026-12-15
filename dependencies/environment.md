# Environment snapshot

| Item | Value |
|---|---|
| OS used for the recorded runs | Windows 10 (10.0.22621) |
| Python | 3.11.7 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB |
| NVIDIA driver | 576.52 |
| CUDA runtime | 12.1 |
| PyTorch (LLM environment) | 2.3.1+cu121 |
| Transformers | 4.41.2 |
| PEFT | 0.11.1 |
| Accelerate | 0.30.1 |
| NumPy | 1.26.4 |
| safetensors | 0.4.3 |
| Pythia base model | `EleutherAI/pythia-410m`, revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` |
| f2 instance | Ehrlich, `random_seed=50494`, dim 32, 32 states, 4 motifs of length 4, quantization 4, noise 0, negate true |

The two environments were kept separate:

- `.venv_llm410`: PyTorch/Transformers/PEFT for Pythia generation and ES;
- `.venv`: the existing f2 environment with Holo/Botorch for oracle scoring.

No full cluster environment (Slurm, vLLM, Triton, Linux-only packages) is
required for this submission's recorded diagnostics.
