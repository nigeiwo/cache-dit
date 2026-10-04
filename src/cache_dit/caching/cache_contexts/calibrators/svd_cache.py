"""Subspace-aware SVD-Cache feature forecaster.

The implementation follows Chen et al., *Forecast the Principal, Stabilize the
Residual* (CVPR 2026): a fixed right-singular basis is used to split each
feature matrix into a low-rank principal component and a residual component.
Only the principal component is forecast with an EMA; the residual is reused
from the most recent fully-computed step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from .base import CalibratorBase


@dataclass
class SVDCacheState:
  """State for one named feature stream."""

  basis: Optional[torch.Tensor] = None
  singular_values: Optional[torch.Tensor] = None
  ema_low_rank: Optional[torch.Tensor] = None
  residual: Optional[torch.Tensor] = None
  shape: Optional[torch.Size] = None
  feature_dim: Optional[int] = None
  output_dtype: Optional[torch.dtype] = None
  rank: int = 0
  energy_ratio: Optional[float] = None
  last_step: int = -1

  def reset(self, clear_basis: bool = True):
    """Reset temporal state, optionally discarding the offline basis."""
    if clear_basis:
      self.basis = None
      self.singular_values = None
      self.feature_dim = None
      self.rank = 0
      self.energy_ratio = None
    self.ema_low_rank = None
    self.residual = None
    self.shape = None
    self.output_dtype = None
    self.last_step = -1


class SVDCacheCalibrator(CalibratorBase):
  """Forecast feature tensors with a fixed SVD basis and EMA."""

  def __init__(self, beta: float = 0.9, energy_threshold: float = 0.9,
               rank: Optional[int] = None, eps: float = 1e-6, **kwargs):
    if not 0.0 <= beta < 1.0:
      raise ValueError(f"beta must be in [0, 1), got {beta}")
    if not 0.0 < energy_threshold <= 1.0:
      raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
    if rank is not None and rank < 1:
      raise ValueError(f"rank must be positive when supplied, got {rank}")
    if eps <= 0:
      raise ValueError(f"eps must be positive, got {eps}")
    self.beta = float(beta)
    self.energy_threshold = float(energy_threshold)
    self.requested_rank = int(rank) if rank is not None else None
    self.eps = float(eps)
    self.states: Dict[str, SVDCacheState] = {}
    self.current_step = -1
    self.reset_cache()

  def reset_cache(self):
    """Clear temporal state while retaining any offline reference bases."""
    for state in self.states.values():
      # The paper's reference right-singular basis is computed once and reused
      # across prompts and inference sessions.  Only the per-session EMA and
      # residual anchors should be cleared here.
      state.reset(clear_basis=False)
    self.current_step = -1

  def mark_step_begin(self, *args, **kwargs):
    self.current_step += 1

  def maybe_init_state(self, name: str = "default") -> SVDCacheState:
    if name not in self.states:
      self.states[name] = SVDCacheState()
    return self.states[name]

  @staticmethod
  def _as_matrix(value: torch.Tensor):
    if not isinstance(value, torch.Tensor):
      raise TypeError(f"SVD-Cache expects a torch.Tensor, got {type(value)!r}")
    if value.ndim == 0:
      raise ValueError("SVD-Cache cannot decompose a scalar tensor")
    if value.numel() == 0:
      raise ValueError("SVD-Cache requires a non-empty feature matrix")
    if value.ndim == 1:
      return value.reshape(1, -1), value.shape
    if value.shape[-1] == 0:
      raise ValueError("SVD-Cache requires a non-empty feature matrix")
    return value.reshape(-1, value.shape[-1]), value.shape

  def _select_rank(self, singular_values: torch.Tensor) -> int:
    available = int(singular_values.numel())
    if self.requested_rank is not None:
      return max(1, min(self.requested_rank, available))
    energy = singular_values.square()
    total = energy.sum()
    if not torch.isfinite(total) or total <= 0:
      return 1
    cumulative = torch.cumsum(energy / total, dim=0)
    return max(1, min(available, int(torch.searchsorted(cumulative, self.energy_threshold).item()) + 1))

  @torch.no_grad()
  def fit_basis(self, reference: torch.Tensor, name: str = "default") -> int:
    """Fit and store a reference right-singular basis for one stream."""
    matrix, shape = self._as_matrix(reference)
    state = self.maybe_init_state(name)
    work = matrix.detach()
    svd_dtype = torch.float32 if work.dtype in (torch.float16, torch.bfloat16) else work.dtype
    if not work.dtype.is_floating_point:
      work = work.float()
      svd_dtype = torch.float32
    work = work.to(dtype=svd_dtype)
    max_rank = min(work.shape)
    total_energy = work.square().sum()
    if self.requested_rank is not None and self.requested_rank < max_rank:
      # A full SVD materializes U, which is prohibitively large for real DiT
      # feature matrices. Fixed-rank operation only needs the leading right
      # singular vectors, so use PyTorch's randomized low-rank SVD instead.
      q = min(max_rank, self.requested_rank + 8)
      fork_devices = [work.device] if work.is_cuda else []
      with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(0)
        _, singular_values, basis = torch.svd_lowrank(work, q=q, niter=2)
      order = torch.argsort(singular_values, descending=True)
      singular_values = singular_values[order]
      basis = basis[:, order]
      rank = self.requested_rank
      state.basis = basis[:, :rank].contiguous()
    else:
      # Select the smallest rank that reaches the requested share of the
      # original matrix's Frobenius energy. Growing a randomized SVD avoids
      # materializing the enormous U matrix produced by a full DiT-feature
      # decomposition while preserving Eq. (5)'s denominator.
      q = min(max_rank, 64)
      while True:
        fork_devices = [work.device] if work.is_cuda else []
        with torch.random.fork_rng(devices=fork_devices):
          torch.manual_seed(0)
          _, singular_values, basis = torch.svd_lowrank(work, q=q, niter=2)
        order = torch.argsort(singular_values, descending=True)
        singular_values = singular_values[order]
        basis = basis[:, order]
        cumulative_energy = torch.cumsum(singular_values.square(), dim=0) / total_energy
        reached = torch.nonzero(cumulative_energy >= self.energy_threshold)
        if reached.numel() or q == max_rank:
          rank = (int(reached[0].item()) + 1) if reached.numel() else q
          state.basis = basis[:, :rank].contiguous()
          break
        q = min(max_rank, q * 2)
    state.singular_values = singular_values[:rank].contiguous()
    state.shape = shape
    state.feature_dim = matrix.shape[-1]
    state.output_dtype = reference.dtype
    state.rank = rank
    if total_energy > 0:
      state.energy_ratio = float(
        (singular_values[:rank].square().sum() / total_energy).item())
    else:
      state.energy_ratio = 1.0
    state.ema_low_rank = None
    state.residual = None
    state.last_step = -1
    return rank

  @torch.no_grad()
  def set_basis(self, basis: torch.Tensor, singular_values: torch.Tensor, name: str = "default"):
    """Install an offline basis produced by :meth:`fit_basis`."""
    if basis.ndim != 2 or singular_values.ndim != 1:
      raise ValueError("basis must be [D, K] and singular_values must be [K]")
    if basis.shape[1] != singular_values.shape[0]:
      raise ValueError("basis and singular_values rank dimensions do not match")
    if basis.shape[1] == 0 or basis.shape[0] == 0:
      raise ValueError("basis must have non-zero dimensions")
    state = self.maybe_init_state(name)
    state.basis = basis.detach().contiguous()
    state.singular_values = singular_values.detach().to(dtype=basis.dtype).contiguous()
    state.feature_dim = int(basis.shape[0])
    state.output_dtype = None
    state.rank = int(basis.shape[1])
    state.energy_ratio = None
    state.shape = None
    state.ema_low_rank = None
    state.residual = None
    state.last_step = -1

  @torch.no_grad()
  def update(self, value: torch.Tensor, name: str = "default"):
    """Consume a fully computed feature and update EMA/residual state."""
    matrix, shape = self._as_matrix(value)
    state = self.maybe_init_state(name)
    if state.basis is None:
      self.fit_basis(value, name=name)
      state = self.states[name]
    if state.feature_dim != matrix.shape[-1]:
      state.reset(clear_basis=True)
      self.fit_basis(value, name=name)
      state = self.states[name]
    compute_dtype = (torch.float32 if (matrix.dtype in (torch.float16, torch.bfloat16)
                                       or not matrix.dtype.is_floating_point) else matrix.dtype)
    current = matrix.detach().to(dtype=compute_dtype)
    basis = state.basis.to(device=current.device, dtype=compute_dtype)
    singular_values = state.singular_values.to(device=current.device, dtype=compute_dtype)
    # Eq. (8)-(9) from the paper.  For an orthonormal SVD basis the singular
    # values cancel algebraically, but keeping the explicit reconstruction
    # makes offline ``set_basis`` inputs behave exactly like the paper's form.
    safe_singular_values = torch.where(
      singular_values.abs() > self.eps,
      singular_values,
      torch.ones_like(singular_values),
    )
    left = (current @ basis) / safe_singular_values
    low_rank = (left * singular_values) @ basis.transpose(0, 1)
    residual = current - low_rank
    if state.ema_low_rank is None or state.ema_low_rank.shape != low_rank.shape:
      ema_low_rank = low_rank
    else:
      ema_low_rank = self.beta * state.ema_low_rank.to(current.device) + (1.0 - self.beta) * low_rank
    state.ema_low_rank = ema_low_rank.detach()
    state.residual = residual.detach()
    state.shape = shape
    state.output_dtype = value.dtype
    state.last_step = self.current_step

  @torch.no_grad()
  def approximate(self, name: str = "default") -> torch.Tensor:
    """Return EMA-predicted principal features plus the reused residual."""
    state = self.states.get(name)
    if state is None or state.ema_low_rank is None or state.residual is None or state.shape is None:
      raise RuntimeError(f"SVD-Cache has no computed state for stream '{name}'")
    output = (state.ema_low_rank + state.residual).reshape(state.shape)
    if state.output_dtype is not None and output.dtype != state.output_dtype:
      output = output.to(dtype=state.output_dtype)
    return output

  def step(self, value: torch.Tensor, name: str = "default", compute: bool = True) -> torch.Tensor:
    """Consume a compute step or return the cached approximation."""
    self.mark_step_begin()
    if compute:
      self.update(value, name=name)
      return value
    return self.approximate(name=name)

  def __repr__(self):
    return (f"SVDCacheCalibrator(beta={self.beta}, energy_threshold={self.energy_threshold}, "
            f"rank={self.requested_rank})")
