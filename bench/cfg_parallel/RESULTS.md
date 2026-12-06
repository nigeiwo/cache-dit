# Full-checkpoint CFG measurements on 2026-12-04

Upstream base: `6ea929285c7ad5fed53ac4345b794e4daf1b77a3`. Measured source: `755635fbd456d172654ab6b6608185d52a23f1d1`.

See [the December 6 GPU smoke report](GPU_SMOKE_20261206.md) for the focused
validation after rebasing onto upstream `ba3576d`. The table below covers
the December 4 full-checkpoint matrix.

The main matrix completed **24 jobs and 48 cache variants**, with 96 latent/pixel comparisons. Each family has three paired prompts and seeds, one warmup and two measured repeats per cache setting. The table uses the mean of the slowest rank per request on RTX 5090 GPUs, with Torch 2.11.0+cu128, Diffusers 0.41.0, Transformers 5.20.2 and Accelerate 1.15.0.

Z-Image and Wan compare one GPU with two CFG GPUs. Qwen-Image and Edit compare TP2 on two GPUs with CFG2 × TP2 on four GPUs. Z uses 1024×1024 at 28 steps, Qwen 1024×1024 at 50 steps, Edit 512×512 at 50 steps, and Wan 832×480 at 30 steps with 17 frames. The Qwen, Edit and Wan runs precompute their native text/VL conditions outside the timer. Wan uses a directly loaded FP32 tiled VAE. All runs use BF16 transformer weights and native attention.

| Model | Case | Ref off s | Ref on s | CFG off s | CFG on s | CFG gain | Total gain | CFG off SSIM | CFG on SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z-Image | text_to_image_geometry | 22.096 | 10.013 | 8.952 | 4.223 | 2.468× | 5.232× | 0.9731 | 0.8562 |
| Z-Image | text_to_image_reflection | 22.140 | 10.013 | 8.967 | 4.204 | 2.469× | 5.267× | 0.9000 | 0.7320 |
| Z-Image | text_to_image_typography | 22.133 | 10.009 | 8.948 | 4.220 | 2.474× | 5.244× | 0.5626 | 0.4779 |
| Qwen-Image | text_to_image_geometry | 81.565 | 28.632 | 41.694 | 15.022 | 1.956× | 5.430× | 1.0000 | 0.9716 |
| Qwen-Image | text_to_image_reflection | 79.399 | 29.163 | 41.998 | 15.224 | 1.891× | 5.215× | 1.0000 | 0.9636 |
| Qwen-Image | text_to_image_typography | 79.724 | 29.351 | 42.064 | 15.219 | 1.895× | 5.238× | 1.0000 | 0.8048 |
| Qwen-Image-Edit | image_edit_add_flag | 81.958 | 32.248 | 43.926 | 16.839 | 1.866× | 4.867× | 1.0000 | 0.9607 |
| Qwen-Image-Edit | image_edit_background_planet | 81.825 | 30.955 | 43.149 | 15.708 | 1.896× | 5.209× | 1.0000 | 0.8670 |
| Qwen-Image-Edit | image_edit_visor_color | 81.866 | 30.265 | 43.033 | 15.915 | 1.902× | 5.144× | 1.0000 | 0.9486 |
| Wan I2V | image_to_video_dolly | 12.048 | 6.662 | 7.745 | 5.015 | 1.555× | 2.402× | 1.0000 | 0.9607 |
| Wan I2V | image_to_video_pan | 12.065 | 6.678 | 7.764 | 5.021 | 1.554× | 2.403× | 1.0000 | 0.9480 |
| Wan I2V | image_to_video_wave | 12.068 | 6.689 | 7.822 | 4.999 | 1.543× | 2.414× | 1.0000 | 0.9576 |

CFG gain is reference off divided by CFG off. Total gain is reference off divided by CFG on at cache threshold 0.24. SSIM compares saved float pixels against the uncached reference, with frame mean for Wan. GPU count changes across these latency comparisons.

- Z-Image: 0/3 uncached and 0/3 cached cases match reference latent and float pixel hashes in both measured repeats.
- Qwen-Image: 3/3 uncached and 3/3 cached cases match reference latent and float pixel hashes in both measured repeats.
- Qwen-Image-Edit: 3/3 uncached and 3/3 cached cases match reference latent and float pixel hashes in both measured repeats.
- Wan I2V: 3/3 uncached and 3/3 cached cases match reference latent and float pixel hashes in both measured repeats.

Compared with the November run, 48/48 variants reproduce the saved
latent and float pixel hashes in both measured repeats.

The Z-Image reference batches both conditions. The split batch can select a different BF16 numerical path. Cache reuse also changes pixel results, with the measured SSIM shown per case.

[Measurement JSON](results_20261204.json) includes the repeat output hashes, peak memory and corresponding November measurements. Use [reproduce_main.sh](reproduce_main.sh) and the [benchmark setup](README.md) to rerun the matrix.
