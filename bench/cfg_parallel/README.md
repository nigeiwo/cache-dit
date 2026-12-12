# Full-model CFG benchmarks

[December rerun results](RESULTS.md) cover all four full checkpoints.
The [December 9 upstream refresh](GPU_SMOKE_20261209.md) records the smaller
regression run, paired full-image checks and an upstream auto-probe test caveat.

This directory measures real Diffusers checkpoints with the original pipeline,
scheduler and VAE decode. It supports Z-Image, Qwen-Image, Qwen-Image-Edit and
Wan image-to-video. Tiny randomly initialized correctness tests live under
`tests/parallelism`; their results are separate from full-model measurements.

Reserve the required GPUs through your scheduler before running a benchmark.
Use `CUDA_VISIBLE_DEVICES` to select them and record other workloads if the GPUs
are shared. This benchmark does not manage or suspend other processes.

## Setup and checkpoint contracts

Run from the repository root after installing Cache-DiT and model dependencies:

```bash
python -m pip install -e '.[parallelism]' accelerate numpy pillow sentencepiece protobuf ftfy
BENCH=bench/cfg_parallel/bench_cfg_models.py
```

For playable Wan MP4 exports, also install `imageio imageio-ffmpeg`. Raw float
frames and first/last PNGs are saved even if the optional MP4 encoder is missing;
the report then records the export error explicitly.

Install a compatible CUDA build of PyTorch first; use 2.10 or newer for this
recipe. CFG combined with SP enforces this minimum for nested DeviceMesh groups.
The branch's CI matrix uses Diffusers 0.40/0.41 and
Transformers 5.20.2; Qwen requires the newer `encoder_hidden_states_mask`
transformer contract, and the CFG adapter rejects the older `txt_seq_lens` contract.
Pin your actual Torch, Diffusers, Transformers and Accelerate versions across
paired runs; the report records them.

Use complete Diffusers checkpoint directories, including model index, scheduler,
tokenizers and all required model components. Checkpoint examples are:

| `--family` | Example checkpoint | Pipeline selected by this runner |
| --- | --- | --- |
| `zimage` | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) | `ZImagePipeline` |
| `qwen` | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | `QwenImagePipeline` |
| `qwen-edit` | [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) | `QwenImageEditPipeline` |
| `wan-i2v` | [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | `WanImageToVideoPipeline` |

Z-Image-Turbo is not an interchangeable CFG benchmark: both guidance branches
must actually execute. Edit and I2V require a real `--image` file. The runner
selects `WanImageToVideoPipeline` explicitly, including for the joint TI2V 5B
checkpoint; an automatically selected text-to-video pipeline would measure a
different task. For 5B, the checkpoint's `expand_timesteps` configuration must
remain enabled. The runner records it and rejects a mismatch with the local
`model_index.json`. `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` is another I2V example,
with different components and memory requirements; compare it only with itself.

Downloads are disabled by default. Supply a local directory, or explicitly use
`--allow-download` with a model ID and a pinned `--revision`. The benchmark logs
checkpoint configuration/index hashes and weight file sizes. It does not hash
every byte of a large checkpoint.

Check arguments without loading Torch, CUDA or model weights:

```bash
python "$BENCH" --family qwen --model /models/Qwen-Image \
  --mode cfg2tp2 --preencode --output-dir results/qwen/demo/cfg2tp2 --dry-run
```

## Comparable runs

Keep checkpoint/revision, prompt, negative prompt, conditioning image, seed,
dtype, dimensions, steps, guidance, frame count, attention backend, VAE options,
embedding scope and offload policy identical across each reference/candidate
pair. Run modes sequentially on reserved hardware. The reported wall-clock
latency uses the slowest participating rank; record the GPU count alongside it.

`--vae-dtype inherit` loads the VAE at `--dtype`, including BF16 when it is the
default. To retain a checkpoint's FP32 VAE values, use `--vae-dtype fp32` on both
sides. An explicit VAE dtype loads that component directly from its checkpoint
subfolder before pipeline construction; it does not load BF16 and cast back to
FP32. This override requires a standard Diffusers VAE class in
`model_index.json`. Offload changes placement, without changing this dtype.

| Mode | Processes / GPUs | Work within one request |
| --- | --- | --- |
| `baseline` | 1 | Original pipeline |
| `cfg2` | 2 | Two guidance branches |
| `tp2`, `sp2` | 2 | One model replica using TP or Ulysses |
| `cfg2tp2`, `cfg2sp2` | 4 | Two branches, each with two model-parallel ranks |
| `tp4`, `sp4` | 4 | One model replica using four ranks |

`WORLD_SIZE` must exactly match the selected mode. SP uses the model's registered
Ulysses planner; unsupported model/input combinations should not be reported as
validated results. Full CPU/model offload requires each full component to fit
when onloaded. `--offload block` streams transformer blocks with native Diffusers
group offload and streams other components with Accelerate. It changes the
latency scope and must match between paired runs.

For Z-Image, compare one GPU with two guidance GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 python "$BENCH" --family zimage --model /models/Z-Image \
  --mode baseline --cache both --seeds 42 --warmup 1 --repeat 3 \
  --output-dir results/zimage/demo/baseline
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$BENCH" \
  --family zimage --model /models/Z-Image --mode cfg2 --cache both \
  --seeds 42 --warmup 1 --repeat 3 --reference-dir results/zimage/demo/baseline \
  --output-dir results/zimage/demo/cfg2
```

Qwen's full BF16 transformer may exceed one GPU. A TP2 reference can be compared
with CFG2 x TP2 while keeping the TP degree fixed. The runner loads on CPU and
installs TP before moving the sharded result to its GPU:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$BENCH" \
  --family qwen --model /models/Qwen-Image --mode tp2 --preencode --cache both \
  --seeds 42 --warmup 1 --repeat 3 --output-dir results/qwen/demo/tp2
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 "$BENCH" \
  --family qwen --model /models/Qwen-Image --mode cfg2tp2 --preencode --cache both \
  --seeds 42 --warmup 1 --repeat 3 --reference-dir results/qwen/demo/tp2 \
  --output-dir results/qwen/demo/cfg2tp2
```

Use the same pair of commands for Edit with `--family qwen-edit`, its own model
and output directories, and the same `--image input.png` in both runs. For
example, the two-GPU reference command is:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$BENCH" \
  --family qwen-edit --model /models/Qwen-Image-Edit --image input.png \
  --mode tp2 --preencode --cache both --seeds 42 --warmup 1 --repeat 3 \
  --output-dir results/qwen-edit/demo/tp2
```

Wan must retain native image conditioning and decoded video output:

```bash
CUDA_VISIBLE_DEVICES=0 python "$BENCH" --family wan-i2v \
  --model /models/Wan2.2-TI2V-5B-Diffusers --image input.png \
  --mode baseline --preencode --height 480 --width 832 --frames 17 --steps 20 \
  --vae-dtype fp32 --cache both --output-dir results/wan-i2v/demo/baseline
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 "$BENCH" \
  --family wan-i2v --model /models/Wan2.2-TI2V-5B-Diffusers --image input.png \
  --mode cfg2 --preencode --height 480 --width 832 --frames 17 --steps 20 \
  --vae-dtype fp32 --cache both --reference-dir results/wan-i2v/demo/baseline \
  --output-dir results/wan-i2v/demo/cfg2
```

These are reproducible command examples, not measured performance or quality
claims. Choose resolution, steps and frame count deliberately and retain those
values in the report. `benchmark_cases.json` provides several prompt/seed pairs
per task; its presence does not mean those experiments have run.

## Use the supplied cases

The runner does not read `benchmark_cases.json` automatically: `--case-id` only
labels a run. Pass each case's `prompt`, `negative_prompt` and single `seed`, and
resolve its conditioning image relative to the manifest directory. Manifest
family names `qwen_image`, `qwen_edit` and `wan_i2v` correspond to CLI names
`qwen`, `qwen-edit` and `wan-i2v`. The image hash in the manifest must match the
input file. Use a separate output directory for every family/case/mode.

For example, this prints a matched pair of Edit commands using the supplied
case and image. It does not start model inference. Run the printed commands
sequentially after setting the checkpoint path and reserving the GPUs:

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path
import shlex

manifest_path = Path("bench/cfg_parallel/benchmark_cases.json")
dataset = json.loads(manifest_path.read_text())
case = next(c for c in dataset["cases"] if c["case_id"] == "image_edit_visor_color")
image_spec = dataset["reference_images"][case["reference_image"]]
image = (manifest_path.parent / image_spec["path"]).resolve()
assert hashlib.sha256(image.read_bytes()).hexdigest() == case["reference_image_sha256"]
root = Path("results/qwen-edit") / case["case_id"]
for mode, count in (("tp2", 2), ("cfg2tp2", 4)):
    command = [
        "torchrun", "--standalone", f"--nproc-per-node={count}",
        "bench/cfg_parallel/bench_cfg_models.py", "--family", "qwen-edit",
        "--model", "/models/Qwen-Image-Edit", "--case-id", case["case_id"],
        "--image", str(image), "--prompt", case["prompt"],
        "--negative-prompt", case["negative_prompt"], "--seeds", str(case["seed"]),
        "--mode", mode, "--preencode", "--cache", "both", "--warmup", "1",
        "--repeat", "3", "--output-dir", str(root / mode),
    ]
    if mode != "tp2":
        command += ["--reference-dir", str(root / "tp2")]
    devices = ",".join(str(index) for index in range(count))
    print(f"CUDA_VISIBLE_DEVICES={devices} " + shlex.join(command))
PY
```

The image asset retains its upstream terms. The manifest records its repository
path and provenance. It is an explicit test input, without a new license claim.

## Timing and captured outputs

The default timing covers a decoded-output pipeline call, including text
encoding, image/VAE conditioning, denoising, final VAE decode, postprocessing and
configured CPU transfers. It excludes loading, warmup, report collectives,
hashing, comparisons and output writes. Ranks use a barrier before each call,
CUDA synchronization around the wall-clock interval, and a barrier afterwards.

`--preencode` runs the actual positive/negative text encoder before installing
parallelism, saves embeddings, and removes the text encoder. Edit still encodes
the reference image through its native VL prompt path during precomputation;
its image/VAE latent conditioning remains inside the measured call. Wan's image
encoder and VAE conditioning also remain inside the measured call. `--embeddings`
accepts an existing trusted embedding dictionary instead. Neither option is a
measurement of text-encoding latency; both are recorded in the case fingerprint.
Embedding transfer/precomputation is outside the timer. Use the same scope on
both sides of every comparison.

`Recorder` measures actual saved transformer forwards. CFG exchange and replay
are outside that DiT interval; outer offload hooks may also be outside it. CUDA
event duration includes work queued between events, including collectives and
offload within that callable. It is not a kernel-only FLOP measurement.

The numerical latent capture point is the **native VAE decode input**, after
unpacking, inverse normalization, and any final I2V conditioning blend. The last
scheduler output is retained separately for instrumentation and is not silently
substituted for this decode input. Saved arrays and the declared scope must
match before latent metrics can be compared. Reports also retain decoded pixel
arrays, hashes, per-rank memory, actual cache-context statistics, source hashes
and dependency versions. Warmup runs are excluded from latency means/medians.

## Numerical fidelity and approximate caching

`--cache both` reloads a fresh pipeline for uncached and cached phases. A cached
phase without observed cache hits is explicitly distinguishable from useful
cache reuse. Compare uncached CFG against uncached native/TP output to test
parallel execution, then evaluate approximate-cache output separately. Cached
CFG versus cached native output is another useful comparison; it does not
replace the uncached reference.

For pipelines that batch both guidance branches natively, such as Z-Image, the
native call uses a batch of two while CFG2 runs two batches of one. BF16 rounding
and attention kernels can depend on those tensor shapes, so uncached execution
can also produce numerical and image differences. First compare uncached
CFG/TP/SP against the uncached original pipeline. To investigate a difference,
use a separate native sequential positive/negative-branch diagnostic with the
same weights, latents, scheduler and guidance formula to isolate distributed
execution from the batch-shape change. The original batched pipeline remains
the primary image reference: matching the sequential diagnostic does not prove
lossless equivalence to its batched output. These diagnostics are separate from
approximate-cache quality measurements.

The aggregator requires matching runtime fingerprints, seeds and latent scopes:

```bash
python bench/cfg_parallel/aggregate_cfg_benchmarks.py --results-dir results \
  --output-dir evaluation --reference-mode qwen=tp2 --reference-mode qwen-edit=tp2 \
  --candidate-mode qwen=cfg2tp2 --candidate-mode qwen-edit=cfg2tp2 \
  --candidate-mode zimage=cfg2 --candidate-mode wan-i2v=cfg2 --require-cache both
python bench/cfg_parallel/metrics_cfg_outputs.py \
  --manifest evaluation/comparisons.json --output evaluation/metrics.json
```

For a full supplied-case matrix, add
`--expected-cases bench/cfg_parallel/benchmark_cases.json` to the aggregator.
It then rejects missing planned cases, seeds, modes or cache phases instead of
silently treating the discovered subset as complete. The demonstration commands
above cover only individual cases and will not satisfy the full matrix check.

The metric tool measures paired numerical fidelity without resizing outputs.
It reports latent error statistics and decoded-image or per-frame
PSNR/SSIM when available. SSIM requires scikit-image; `--ssim required` makes
absence an error. No LPIPS, CLIP or ImageReward model is downloaded. These metrics
do not establish prompt adherence, perceptual quality, temporal consistency or
correctness of the chosen reference. A completed benchmark or computed metric
is evidence, not an automatic acceptance decision.

CPU-only recorder and CLI regressions need no model packages:

```bash
python -m unittest discover -s bench/cfg_parallel -p test_bench_cfg_models.py -v
```

All four public tool test files can be run together with NumPy, Pillow and pytest.
The cosine regressions additionally use Torch on CPU and skip when it is absent:

```bash
python -m pytest bench/cfg_parallel/test_bench_cfg_models.py \
  bench/cfg_parallel/test_aggregate_cfg_benchmarks.py \
  bench/cfg_parallel/test_metrics_cfg_outputs.py \
  bench/cfg_parallel/test_compare_latent_cosine.py -q
```

## Latest upstream refresh

[December 12, 2026 paired image/video smoke tests](GPU_SMOKE_20261212.md) record the refresh onto upstream `d4912cab`, four full checkpoints, seven CUDA tests, and cache-lifecycle regressions. Short smoke timings are separate from the historical full benchmark in [RESULTS.md](RESULTS.md). The report preserves both the Z-Image BF16 parity limitation and warning-capture assertions that fail identically on pristine upstream and feature code.
