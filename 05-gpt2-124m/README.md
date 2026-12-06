# 05 · GPT-2 (124M) reproduction

**Status: in progress.** `model.py` trains GPT-2 124M from random initialisation on Tiny Shakespeare and has the first speed optimisations (TF32, bf16 autocast, `torch.compile`); the speed measurements are below. `prepare_fineweb.py`, `train_gpt2.py` and `hellaswag.py` are still scaffolds, and the FineWeb-Edu training run has not been done yet.

Goal: implement GPT-2 small from scratch in PyTorch, verify it against the OpenAI weights, train it on the FineWeb-Edu 10B-token sample and evaluate it on HellaSwag, following Karpathy's [Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU) and [build-nanogpt](https://github.com/karpathy/build-nanogpt).

| File | Purpose |
|---|---|
| `model.py` | GPT-2 model, weight loading from Hugging Face, optimizer setup |
| `prepare_fineweb.py` | download and tokenize FineWeb-Edu into `uint16` shards of 100M tokens |
| `train_gpt2.py` | training loop: gradient accumulation, bf16, `torch.compile`, DDP via `torchrun` |
| `hellaswag.py` | completion-style HellaSwag evaluation (10,042 validation examples) |

## Speed measurements

Short runs of `model.py`: 50 steps of AdamW (lr 3e-4) on Tiny Shakespeare (338,025 GPT-2 tokens), sequence length T = 1024. Time per step and throughput are averaged over the steps after the first one, which includes start-up (and compilation, with `torch.compile`).

| GPU | Precision / changes | Batch (B × T) | Time per step | Throughput | First step | Loss after 50 steps |
|---|---|---|---|---|---|---|
| Tesla T4 16 GB (Kaggle) | fp32 | 2 × 1024 | ~620 ms | ~3,300 tok/s | ~1.0 s | |
| Tesla T4 16 GB (Kaggle) | fp32 | 4 × 1024 | ~1,260 ms | ~3,250 tok/s | ~1.5 s | 6.30 |
| A100 SXM4 40 GB (vast.ai) | TF32 matmuls + bf16 autocast | 16 × 1024 | ~351 ms | ~46,700 tok/s | 0.91 s | 6.11 |
| A100 SXM4 40 GB (vast.ai) | + `torch.compile` | 16 × 1024 | ~163 ms | ~100,000 tok/s | 33.9 s | 6.13 |

- `torch.compile` alone made each step about 2.15x faster (351 → 163 ms). The 34-second first step is the one-off compilation.
- The loss curves with and without `torch.compile` are almost the same (10.91 → 6.11 vs 10.94 → 6.13), so compiling does not change what the model learns.
- On the T4, throughput stays at about 3,300 tok/s whatever the batch size: the GPU is already fully busy at B = 2. Peak memory at B = 4 was 9.74 GB.
- Rough model FLOPs utilisation of the compiled A100 run: 6 × 124M parameters × 100k tok/s ≈ 75 TFLOPS, about 24% of the A100's 312 TFLOPS bf16 peak (this ignores attention FLOPs).

## Results

| Metric | My model | Reference |
|---|---|---|
| Validation loss (FineWeb-Edu) | TBD | TBD |
| HellaSwag acc_norm | TBD | OpenAI GPT-2 124M: TBD (measure with `hellaswag.py`) |
| Tokens trained | TBD | |
| Hardware | TBD | |
| Wall-clock time | TBD | |
| Throughput (tokens/s), MFU | TBD | |
