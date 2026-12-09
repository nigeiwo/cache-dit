# CFG Parallelism: model adapters and orthogonal TP / SP

CFG parallelism places the positive and negative condition branches on separate
process groups. Model weights are replicated across CFG branches; TP can shard
weights **inside** each branch, and SP/CP can shard its sequence. The original
Diffusers pipeline retains guidance, normalization, scheduler, callbacks where
supported, and output semantics.

## Supported pipeline contracts

Qwen requires the current mask-based transformer contract. Legacy transformers
with a `txt_seq_lens` forward parameter are rejected before hooks or meshes are
installed, because they need separate positive and negative RoPE metadata.
Combining CFG with CP requires PyTorch 2.10 or newer for nested DeviceMesh
subgroups; this check does not change the dependencies of other Cache-DiT modes.

| Pipeline class | Native CFG calls | Adapter |
| --- | --- | --- |
| `ZImagePipeline` | One batch, positive then negative | Split / gather batch |
| `StableDiffusion3Pipeline` | One batch, negative then positive | Split / gather batch |
| `CogVideoXPipeline` | One batch, negative then positive | Split / gather batch |
| `QwenImagePipeline` | `cond` then `uncond` | Capture conditions / parallel compute / replay |
| `QwenImageEditPipeline` | `cond` then `uncond` | Same, including reference latents |
| `QwenImageEditPlusPipeline` | `cond` then `uncond` | Same, including reference latents |
| `WanPipeline` | `cond` then `uncond` | Same, including high/low-noise transformers |
| `WanImageToVideoPipeline` | `cond` then `uncond` | Same, including image conditioning |

Names are explicit contracts, not prefix-based heuristics. ControlNet, layered,
modular, and other pipeline variants do not become supported just because they
use a similarly named transformer. TP/CP combinations additionally require a
registered planner for the actual transformer. See the validation record for
which combinations were exercised with real tiny models versus contract fixtures.

The adapter has **two** CFG branches (`cfg_size=2`). This does not introduce DP,
PP, EP, Ray-managed workers, parallel text encoders, or parallel VAEs. Keep eager
execution: compilation and CUDA Graph capture have not been integrated.

Use a registered or explicit block adapter. The deferred `auto=True` block probe
is rejected before CFG groups or hooks are installed: both mechanisms replace
the pipeline call wrapper, and their combined lifecycle has not been integrated.
The upstream `tp_overlap` option is retained, but CFG with TP overlap has not been
validated by the CFG regression suite; the tested TP cases use ordinary eager TP.

## Why sequential CFG needs an adapter

Batched pipelines already call their transformer with `2B` inputs. Each CFG
rank takes one half; gathering predictions restores the exact original order.
Rank 0 therefore means positive for Z-Image and negative for SD3/CogVideoX.

Restoring the batch order does not guarantee bitwise equality to the original
batched forward. Splitting `2B` into two `B` calls changes dense/attention kernel
shapes and, for variable-length inputs, padding and mask layouts. Low-precision
rounding differences can accumulate over denoising steps even without caching.
Compare the uncached parallel output with the original batched pipeline, and
use native sequential branch calls as an additional diagnostic to separate
batch-decomposition differences from distributed execution errors. Matching
that diagnostic alone does not establish equivalence to the batched reference.

Qwen and Wan call the transformer twice. Their adapters wrap `encode_prompt`
and capture both conditions before denoising. On the original first `cond` call:

1. CFG rank 0 executes the positive condition.
2. CFG rank 1 substitutes the captured negative embedding and, for Qwen, its mask.
3. Both execute concurrently inside their own TP/CP group.
4. A CFG all-gather gives every participant both predictions.
5. The first call returns the positive prediction. The original subsequent
   `uncond` call validates the model, step, latent, timestep and negative inputs,
   then returns the already gathered negative prediction without another DiT forward.

There are no placeholder predictions and no replacement denoising loop. Native
`cache_context` names are mapped to the actual branch being executed. Guidance
off executes one ordinary local forward on every branch group and creates no replay.
The adapter currently rejects `callback_on_step_end` for sequential pipelines,
since such a callback can replace captured conditions between steps. Batched
pipelines retain callbacks under the identical-request contract.

## Topology

The root DeviceMesh is `(cfg, ring, ulysses, tp)`. Launch exactly:

```text
WORLD_SIZE = cfg_size * ring_size * ulysses_size * tp_size
```

An absent degree is one. CFG groups connect equal model-parallel coordinates;
model-parallel groups contain only one condition branch. For CFG2 x TP2:

| Group purpose | Global ranks |
| --- | --- |
| Positive / original first half model group | `[0,1]` |
| Negative / original second half model group | `[2,3]` |
| CFG exchange at TP coordinate 0 | `[0,2]` |
| CFG exchange at TP coordinate 1 | `[1,3]` |

For a negative-first batched pipeline the branch names swap; the groups do not.
`LOCAL_RANK` selects the local device. WORLD must not contain extra unconfigured
DP ranks. The config owns the mesh process groups; a CFG handle borrows them and
owns a separate full-replica control group for request/error synchronization.

SP is exposed through Cache-DiT's existing `ulysses_size` / `ring_size` CP fields.
Use `ulysses_anything=True` when the sequence lengths cannot be divided evenly.
That mode still requires each sharded sequence to contain at least one token per
rank. Native Qwen positive and negative text lengths may differ.

Qwen TP keeps `inner_dim / heads` unchanged after head sharding. Its SP plan
shards text masks at every block, and pure Ulysses gathers local key-padding
masks in the same rank-major order as K/V. Qwen masks with Ring/USP are rejected:
the existing Ring path does not rotate those masks with K/V. Do not infer masked
Ring support from pure Ulysses results. Other Ring configurations still require
an attention backend supporting Ring's LSE interface.

## Python usage

Initialize distributed execution before enabling acceleration. Both CFG branches
must submit the same pipeline request, model weights, input tensors, scheduler
configuration and random-state contract.

```python
import os
import torch
import torch.distributed as dist
import cache_dit
from diffusers import QwenImagePipeline

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")
pipe = QwenImagePipeline.from_pretrained(
    "/path/to/Qwen-Image", torch_dtype=torch.bfloat16, local_files_only=True,
).to(f"cuda:{local_rank}")
parallel = cache_dit.ParallelismConfig(cfg_size=2, tp_size=2)
try:
    cache_dit.enable_cache(pipe, parallelism_config=parallel, attention_backend="native")
    with torch.inference_mode():
        result = pipe(
            prompt="A cat on a quiet beach", negative_prompt="",
            true_cfg_scale=4.0, num_inference_steps=20,
            generator=torch.Generator(device=f"cuda:{local_rank}").manual_seed(42),
        )
    if dist.get_rank() == 0:
        result.images[0].save("result.png")
finally:
    cache_dit.disable_cache(pipe)
    dist.destroy_process_group()
```

Launch that example with `torchrun --standalone --nproc-per-node=4 example.py`.
For pure CFG use two processes and omit `tp_size`. For CFG2 x SP2 use four
processes and replace the config with:

```python
parallel = cache_dit.ParallelismConfig(
    cfg_size=2, ulysses_size=2, ulysses_anything=True,
)
```

To enable approximate caching as well, explicitly pass a `DBCacheConfig` to
`enable_cache`. Omitting it enables parallelism without block-cache approximation.

## CLI and YAML

Launch generate with `torchrun` and `--cfg-parallel-size 2`. Pass model-parallel
degrees explicitly in `--parallel-config`. The process count is CFG × Ring ×
Ulysses × TP. For an existing Z-Image checkpoint:

```bash
torchrun --standalone --nproc-per-node=4 -m cache_dit.generate /path/to/Z-Image \
  --cfg-parallel-size 2 --parallel-config 'tp=2' \
  --sampling-config 'seed=42,height=512,width=512,steps=12'
```

For Python callers, `load_parallelism_config()` accepts this configuration:

```yaml
parallelism_config:
  cfg_size: 2
  tp_size: 2
  attention_backend: native
```

Install the resulting configuration on the pipeline with `enable_cache()`.
CFG currently uses the standard eager Ulysses path and DBCache. Use regular TP
weight distribution for CFG × TP.

## Cache isolation and lifecycle

Each rank executes only one branch per timestep, so local cache configuration
uses `enable_separate_cfg=False`. The user's configuration object is copied,
not modified. This flag does **not** disable classifier-free guidance.

Cache decisions must agree among all TP/CP ranks inside one branch, but may
differ across CFG branches. Residual statistics use an explicit branch group
and sums, weighted by actual selected elements; they never average unrelated
positive and negative conditions over WORLD. Shape changes collectively force
recomputation. CFG truncation recreates branch-specific residual/calibrator
state while preserving the absolute step counter and forcing the boundary step.

Initial target/reference latent structures and each scheduler `prev_sample`
are broadcast over the entire replica. This also synchronizes MP siblings,
not just the two corresponding CFG ranks. Final equality alone is therefore
not evidence of pre-broadcast numerical parity: tests compare native branch
predictions and scheduler inputs/outputs before that broadcast.

`disable_cache` removes CFG and cache wrappers and restores native methods.
It **does not undo TP parameter sharding or remove the retained CP topology**.
Re-enable a mixed pipeline using its original `ParallelismConfig` object, with
the same degrees and the same WORLD lifetime; reload the pipeline for another
topology. Fatal CUDA/process failures require restarting the workers.

Extra constraints: no concurrent/recursive calls on one pipeline; no scheduler
or transformer replacement while installed; no tensor-valued attention kwargs,
IP-Adapter, or SD3 skip-layer guidance. Model-specific callbacks must not change
one rank's inputs or collective order independently.

## Validation and benchmark

Real tiny, randomly initialized Qwen/Wan/CogVideoX models require no downloaded
weights. Their tests compare each branch prediction, guidance result and
scheduler output *before* synchronization, check actual cache hits and step
counts, and verify disable/re-enable. Mixed tests use four distinct GPU devices,
not four ranks sharing two GPUs. Eight-rank CPU tests cover the complete
CFG2 x CP2 x TP2 mesh without claiming an eight-GPU numerical test.

```bash
cd tests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=../src python -m pytest \
  parallelism/test_cfg_parallel.py parallelism/test_cfg_parallel_models.py \
  parallelism/test_cfg_parallel_hybrid.py -q
```

Use `CACHE_DIT_TEST_CUDA=1` for two-device tests,
`CACHE_DIT_TEST_HYBRID_CUDA=1` for four-device numerical tests, and
`CACHE_DIT_TEST_CFG_TOPOLOGY8=1` for eight CPU processes.

`examples/parallelism/bench_cfg_parallel.py` records full-pipeline Z-Image
latency, peak memory, source digest and decoded-output hashes. It accepts
`--cfg-parallel-size`, `--tp-size`, `--ulysses-size` and `--ring-size`. Caching
changes numerical behavior; a speed comparison must report both quality and
configuration, and shared-GPU measurements are not an exclusive-hardware claim.

Benchmark reports should record exact revisions, dependency versions, hardware and command lines.
The [full-checkpoint benchmark tools](https://github.com/vipshop/cache-dit/tree/main/bench/cfg_parallel) save
native VAE decode inputs and raw pixels/frames, verify paired case fingerprints,
and report latency, cache hits and image/video differences separately.

## Source entry points

- [Explicit model contracts](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/cfg_adapters.py)
- [Branch execution and replay](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/cfg_parallel.py)
- [Orthogonal topology](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/config.py)
- [Installation order](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/cache_interface.py)
- [Branch-local cache statistics](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/cache_contexts/cache_manager.py)
- [Qwen TP/SP compatibility](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/qwen_image.py)
