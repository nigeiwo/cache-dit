"""Generate a small Z-Image baseline/SVD-Cache corpus and measure fidelity."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import ZImagePipeline
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import cache_dit
from cache_dit import DBCacheConfig, SVDCacheCalibratorConfig


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model-path", type=Path, required=True)
  parser.add_argument("--prompt-file", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--num-prompts", type=int, default=20)
  parser.add_argument("--height", type=int, default=512)
  parser.add_argument("--width", type=int, default=512)
  parser.add_argument("--steps", type=int, default=50)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--rank", type=int)
  parser.add_argument("--beta", type=float, default=0.9)
  parser.add_argument("--energy-threshold", type=float, default=0.85)
  parser.add_argument("--fn-blocks", type=int, default=1)
  parser.add_argument("--bn-blocks", type=int, default=0)
  parser.add_argument("--warmup-steps", type=int, default=8)
  parser.add_argument("--max-continuous-cached-steps", type=int, default=3)
  parser.add_argument("--residual-diff-threshold", type=float, default=0.12)
  parser.add_argument(
    "--resume",
    action="store_true",
    help="reuse existing images and only generate missing samples",
  )
  return parser.parse_args()


def load_prompts(path: Path, count: int) -> list[str]:
  prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
  if len(prompts) < count:
    raise ValueError(f"requested {count} prompts, but only found {len(prompts)}")
  return prompts[:count]


def generate(pipe: ZImagePipeline, prompt: str, args: argparse.Namespace) -> Image.Image:
  return pipe(
    prompt=prompt,
    negative_prompt="",
    height=args.height,
    width=args.width,
    num_inference_steps=args.steps,
    guidance_scale=4.0,
    cfg_normalization=False,
    generator=torch.Generator("cpu").manual_seed(args.seed),
  ).images[0]


def timed_generate(pipe: ZImagePipeline, prompt: str,
                   args: argparse.Namespace) -> tuple[Image.Image, float]:
  torch.cuda.synchronize()
  start = time.perf_counter()
  image = generate(pipe, prompt, args)
  torch.cuda.synchronize()
  return image, time.perf_counter() - start


def image_metrics(reference: Image.Image, candidate: Image.Image) -> tuple[float, float]:
  ref = np.asarray(reference.convert("RGB"), dtype=np.uint8)
  out = np.asarray(candidate.convert("RGB"), dtype=np.uint8)
  psnr = peak_signal_noise_ratio(ref, out, data_range=255)
  ssim = structural_similarity(ref, out, channel_axis=2, data_range=255)
  return float(psnr), float(ssim)


def aggregate(values: list[float]) -> dict[str, float]:
  if not values:
    return {"mean": None, "std": None, "min": None, "max": None}
  return {
    "mean": statistics.fmean(values),
    "std": statistics.pstdev(values),
    "min": min(values),
    "max": max(values),
  }


@torch.no_grad()
def main() -> None:
  args = parse_args()
  prompts = load_prompts(args.prompt_file, args.num_prompts)
  baseline_dir = args.output_dir / "baseline"
  svd_dir = args.output_dir / "svd_cache"
  baseline_dir.mkdir(parents=True, exist_ok=True)
  svd_dir.mkdir(parents=True, exist_ok=True)

  pipe = ZImagePipeline.from_pretrained(
    str(args.model_path),
    torch_dtype=torch.bfloat16,
    local_files_only=True,
  )
  pipe.enable_model_cpu_offload()
  pipe.set_progress_bar_config(disable=True)

  baseline_times = [None] * len(prompts)
  for index, prompt in enumerate(prompts):
    output_path = baseline_dir / f"img_{index:02d}.png"
    if args.resume and output_path.exists():
      print(f"baseline {index + 1:02d}/{len(prompts)}: reuse existing", flush=True)
      continue
    image, elapsed = timed_generate(pipe, prompt, args)
    image.save(output_path)
    baseline_times[index] = elapsed
    print(f"baseline {index + 1:02d}/{len(prompts)}: {elapsed:.2f}s", flush=True)

  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      Fn_compute_blocks=args.fn_blocks,
      Bn_compute_blocks=args.bn_blocks,
      residual_diff_threshold=args.residual_diff_threshold,
      max_warmup_steps=args.warmup_steps,
      max_continuous_cached_steps=args.max_continuous_cached_steps,
      num_inference_steps=args.steps,
    ),
    calibrator_config=SVDCacheCalibratorConfig(
      enable_calibrator=True,
      enable_encoder_calibrator=False,
      calibrator_cache_type="hidden_states",
      beta=args.beta,
      energy_threshold=args.energy_threshold,
      rank=args.rank,
    ),
  )

  missing_indices = [
    index for index in range(len(prompts))
    if not (svd_dir / f"img_{index:02d}.png").exists()
  ]
  if args.resume and missing_indices and (svd_dir / "img_00.png").exists():
    # The calibrator state is in memory only. Replaying the first prompt fits
    # the basis before a missing sample is generated, without overwriting the
    # already completed images.
    print("resume calibration: replaying cached prompt 01", flush=True)
    generate(pipe, prompts[0], args)

  svd_times = [None] * len(prompts)
  cached_steps_by_index = [None] * len(prompts)
  rows = []
  total_cached_steps = 0
  for index, prompt in enumerate(prompts):
    output_path = svd_dir / f"img_{index:02d}.png"
    if args.resume and output_path.exists():
      print(f"svd-cache {index + 1:02d}/{len(prompts)}: reuse existing", flush=True)
      continue
    image, elapsed = timed_generate(pipe, prompt, args)
    image.save(output_path)
    svd_times[index] = elapsed
    baseline = Image.open(baseline_dir / f"img_{index:02d}.png")
    psnr, ssim = image_metrics(baseline, image)
    prompt_stats = cache_dit.summary(pipe, logging=False)[-1]
    cached_steps = prompt_stats.accumulated_cached_steps
    cached_steps_by_index[index] = cached_steps
    total_cached_steps += cached_steps
    print(
      f"svd-cache {index + 1:02d}/{len(prompts)}: {elapsed:.2f}s, "
      f"PSNR={psnr:.3f}dB, SSIM={ssim:.6f}",
      flush=True,
    )

  for index, prompt in enumerate(prompts):
    baseline_path = baseline_dir / f"img_{index:02d}.png"
    cache_path = svd_dir / f"img_{index:02d}.png"
    if not baseline_path.exists() or not cache_path.exists():
      raise FileNotFoundError(
        f"missing benchmark output for prompt {index}: "
        f"{baseline_path} or {cache_path}"
      )
    with Image.open(baseline_path) as baseline, Image.open(cache_path) as candidate:
      psnr, ssim = image_metrics(baseline, candidate)
    baseline_seconds = baseline_times[index]
    svd_seconds = svd_times[index]
    rows.append({
      "index": index,
      "prompt": prompt,
      "baseline_seconds": baseline_seconds,
      "svd_cache_seconds": svd_seconds,
      "speedup": (
        baseline_seconds / svd_seconds
        if baseline_seconds is not None and svd_seconds is not None else None
      ),
      "cached_steps": cached_steps_by_index[index],
      "psnr_db": psnr,
      "ssim": ssim,
    })

  with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  psnr_values = [row["psnr_db"] for row in rows]
  ssim_values = [row["ssim"] for row in rows]
  speedups = [row["speedup"] for row in rows]
  # Exclude the first sample from timing aggregates when there is a separate
  # warm-up sample, while keeping one-prompt smoke runs valid. Resumed runs
  # only aggregate timings from samples generated in this invocation.
  def benchmark_values(values: list[float | None]) -> list[float]:
    available = [value for value in values if value is not None]
    return available[1:] if len(available) > 1 else available

  baseline_benchmark_times = benchmark_values(baseline_times)
  svd_benchmark_times = benchmark_values(svd_times)
  benchmark_speedups = benchmark_values(speedups)
  fitted_subspaces = []
  context_manager = getattr(pipe.transformer, "_context_manager", None)
  context = getattr(context_manager, "current_context", None)
  calibrator = getattr(context, "calibrator", None)
  if isinstance(calibrator, cache_dit.SVDCacheCalibrator):
    for name, state in sorted(calibrator.states.items()):
      fitted_subspaces.append({
        "name": name,
        "feature_shape": list(state.shape) if state.shape is not None else None,
        "rank": state.rank,
        "energy_ratio": state.energy_ratio,
      })
  summary = {
    "model": str(args.model_path),
    "num_prompts": len(prompts),
    "height": args.height,
    "width": args.width,
    "steps": args.steps,
    "seed": args.seed,
    "resumed": args.resume,
    "timing_samples": {
      "baseline": len(baseline_benchmark_times),
      "svd_cache": len(svd_benchmark_times),
      "speedup": len(benchmark_speedups),
    },
    "svd_cache": {
      "rank": args.rank,
      "beta": args.beta,
      "energy_threshold": args.energy_threshold,
      "fn_blocks": args.fn_blocks,
      "bn_blocks": args.bn_blocks,
      "warmup_steps": args.warmup_steps,
      "max_continuous_cached_steps": args.max_continuous_cached_steps,
      "residual_diff_threshold": args.residual_diff_threshold,
    },
    "baseline_seconds": aggregate(baseline_benchmark_times),
    "svd_cache_seconds": aggregate(svd_benchmark_times),
    "speedup": aggregate(benchmark_speedups),
    "psnr_db": aggregate(psnr_values),
    "ssim": aggregate(ssim_values),
    "accumulated_cached_steps": total_cached_steps,
    "fitted_subspaces": fitted_subspaces,
  }
  (args.output_dir / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=True),
    encoding="utf-8",
  )
  print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
  main()
