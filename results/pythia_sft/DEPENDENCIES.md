# Dependency notes for the LoRA SFT diagnostic

The diagnostic used the isolated `.venv_llm410` environment. It did not install
the full cluster environment (Slurm, vLLM, Triton, or Linux-only packages).

| Component | Version / value |
|---|---|
| OS | Windows 10 (10.0.22621) |
| Python | 3.11.7 |
| PyTorch | 2.3.1+cu121 |
| CUDA runtime | 12.1 |
| Transformers | 4.41.2 |
| PEFT | 0.11.1 |
| Accelerate | 0.30.1 |
| NumPy | 1.26.4 |
| safetensors | 0.4.3 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB |
| NVIDIA driver | 576.52 |
| Base model | `EleutherAI/pythia-410m`, revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` |

The only package added for this diagnostic was PEFT (`peft==0.11.1`). The install
log is `../sft_peft_install.log`. Model weights and virtual environments are not
included in the review ZIP.
