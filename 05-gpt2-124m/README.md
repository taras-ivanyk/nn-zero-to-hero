# 05 · GPT-2 (124M) reproduction

**Status: in progress.** `model.py` trains GPT-2 124M from random initialisation on Tiny Shakespeare and has the first speed optimisations (TF32, bf16 autocast, `torch.compile`, FlashAttention via `F.scaled_dot_product_attention`, vocabulary padded to 50,304, fused AdamW) and the GPT-3 optimizer settings (AdamW betas 0.9/0.95, gradient clipping at 1.0, learning rate warmup and cosine decay, weight decay 0.1 on 2D parameters only); the speed measurements are below. `prepare_fineweb.py`, `train_gpt2.py` and `hellaswag.py` are still scaffolds, and the FineWeb-Edu training run has not been done yet.

Goal: implement GPT-2 small from scratch in PyTorch, verify it against the OpenAI weights, train it on the FineWeb-Edu 10B-token sample and evaluate it on HellaSwag, following Karpathy's [Let's reproduce GPT-2 (124M)](https://youtu.be/l8pRSuU81PU) and [build-nanogpt](https://github.com/karpathy/build-nanogpt).

| File | Purpose |
|---|---|
| `model.py` | GPT-2 model, weight loading from Hugging Face, optimizer setup |
| `prepare_fineweb.py` | download and tokenize FineWeb-Edu into `uint16` shards of 100M tokens |
| `train_gpt2.py` | training loop: gradient accumulation, bf16, `torch.compile`, DDP via `torchrun` |
| `hellaswag.py` | completion-style HellaSwag evaluation (10,042 validation examples) |

## Speed measurements

Short runs of `model.py`: 50 steps of AdamW (constant lr 3e-4, except in the rows from the lr schedule on) on Tiny Shakespeare (338,025 GPT-2 tokens), sequence length T = 1024. Time per step and throughput are averaged over the steps after the first one, which includes start-up (and compilation, with `torch.compile`).

| GPU | Precision / changes | Batch (B × T) | Time per step | Throughput | First step | Loss after 50 steps |
|---|---|---|---|---|---|---|
| Tesla T4 16 GB (Kaggle) | fp32 | 2 × 1024 | ~620 ms | ~3,300 tok/s | ~1.0 s | |
| Tesla T4 16 GB (Kaggle) | fp32 | 4 × 1024 | ~1,260 ms | ~3,250 tok/s | ~1.5 s | 6.30 |
| A100 SXM4 40 GB (vast.ai) | TF32 matmuls + bf16 autocast | 16 × 1024 | ~351 ms | ~46,700 tok/s | 0.91 s | 6.11 |
| A100 SXM4 40 GB (vast.ai) | + `torch.compile` | 16 × 1024 | ~163 ms | ~100,000 tok/s | 33.9 s | 6.13 |
| A100 SXM4 40 GB (vast.ai) | + `F.scaled_dot_product_attention` (FlashAttention) | 16 × 1024 | ~123 ms | ~133,500 tok/s | 31.1 s | 6.18 |
| A100 SXM4 40 GB (vast.ai) | + vocab padded 50257 → 50304 | 16 × 1024 | ~118 ms | ~138,800 tok/s | 2.4 s* | 6.15 |
| A100 SXM4 40 GB (vast.ai)† | + AdamW betas (0.9, 0.95), grad clipping at 1.0 | 16 × 1024 | ~106 ms | ~154,000 tok/s | 12.6 s | 5.96 |
| A100 SXM4 40 GB (vast.ai)† | + lr schedule: linear warmup, then cosine decay | 16 × 1024 | ~106 ms | ~154,000 tok/s | 1.4 s* | 6.03 |
| A100 SXM4 40 GB (vast.ai)‡ | same code as the row above, re-run as a baseline | 16 × 1024 | ~99.5 ms | ~164,600 tok/s | 11.3 s | 5.98 |
| A100 SXM4 40 GB (vast.ai)‡ | + weight decay groups, fused AdamW | 16 × 1024 | ~95.3 ms | ~171,900 tok/s | 1.4 s* | 5.97 |

\* `torch.compile` reused its on-disk cache from the earlier runs, so these first steps do not include a full compilation.

† Both rows were measured on a different rented machine from the rows above, so the lower step time is not a speedup from these changes. These settings are about training stability, not speed.

‡ Measured on a third rented machine (GPU power limit 300 W, PyTorch 2.14.1 with CUDA 13.2). Compare these two rows only with each other.

- `torch.compile` alone made each step about 2.15x faster (351 → 163 ms). The 34-second first step is the one-off compilation.
- Replacing the explicit attention (matmul, mask, softmax, matmul) with `F.scaled_dot_product_attention(..., is_causal=True)` made each step about 1.33x faster again (163 → 123 ms). The fused kernel never materialises the T × T attention matrix in GPU memory. Loss after 50 steps is in the same range (6.18 vs 6.13), so the change does not affect what the model learns.
- Padding the vocabulary from 50,257 to 50,304 (= 128 × 393, divisible by every power of two up to 128) made each step about 4% faster (123 → 118 ms), even though the model computes logits for 47 extra tokens. CUDA kernels work in power-of-two tiles, so an odd dimension like 50,257 forces a slow extra pass over the leftover part. The extra tokens never appear in the data, so the model learns to push their probabilities towards zero.
- The gradient norm before clipping fell from 11.4 at step 0 to between 0.65 and 1.21 from step 17 on. Clipping at 1.0 was active on each of the first 17 steps and on 11 of the remaining 33, so it mostly limits the large early updates.
- The learning rate schedule warms up linearly to 6e-4 over 10 steps, then follows a cosine down to 6e-5 at step 50. Final loss was 6.03, against 5.96 with the constant 3e-4. These are single runs without a fixed seed, so that gap does not show which is better. The gradient norm spiked to 12.6 at step 23; with clipping at 1.0 the loss kept falling afterwards.
- Fused AdamW updates all parameters in one fused GPU kernel instead of a series of separate operations. Together with the weight decay groups it made each step about 4% faster on the same machine (99.5 → 95.3 ms); a second run gave the same 95.3 ms.
- Weight decay of 0.1 applies only to the 50 parameter tensors with two or more dimensions (embeddings and linear weights, 124,354,560 parameters). The 98 one-dimensional tensors (biases and LayerNorm, 121,344 parameters) are not decayed.
- The loss curves with and without `torch.compile` are almost the same (10.91 → 6.11 vs 10.94 → 6.13), so compiling does not change what the model learns.
- On the T4, throughput stays at about 3,300 tok/s whatever the batch size: the GPU is already fully busy at B = 2. Peak memory at B = 4 was 9.74 GB.
- Rough model FLOPs utilisation (6 × 124M parameters × throughput, ignoring attention FLOPs, against the A100's 312 TFLOPS bf16 peak): ≈ 75 TFLOPS (24%) with `torch.compile`, ≈ 99 TFLOPS (32%) with FlashAttention, ≈ 103 TFLOPS (33%) with the padded vocabulary.

## Results

| Metric | My model | Reference |
|---|---|---|
| Validation loss (FineWeb-Edu) | TBD | TBD |
| HellaSwag acc_norm | TBD | OpenAI GPT-2 124M: TBD (measure with `hellaswag.py`) |
| Tokens trained | TBD | |
| Hardware | TBD | |
| Wall-clock time | TBD | |
| Throughput (tokens/s), MFU | TBD | |
