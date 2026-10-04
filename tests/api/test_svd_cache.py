import torch

import cache_dit
from cache_dit import SVDCacheCalibrator, SVDCacheCalibratorConfig
from cache_dit.caching.cache_contexts import CachedContextManager, DBCacheConfig
from cache_dit.caching.cache_contexts.calibrators import Calibrator
from cache_dit.caching.load_configs import load_cache_options_from_dict


def test_svd_cache_projection_and_residual_reuse():
  torch.manual_seed(0)
  # The first column carries almost all energy, so tau=0.9 selects rank 1.
  reference = torch.randn(12, 4)
  reference[:, 1:] *= 0.02
  calibrator = SVDCacheCalibrator(beta=0.9, energy_threshold=0.9)
  assert calibrator.step(reference, compute=True).data_ptr() == reference.data_ptr()
  state = calibrator.states["default"]
  assert state.rank == 1

  current = reference + 0.1 * torch.randn_like(reference)
  calibrator.step(current, compute=True)
  approximate = calibrator.step(torch.zeros_like(current), compute=False)
  assert approximate.shape == current.shape
  assert approximate.dtype == current.dtype
  # At a cache step the volatile residual is exactly the latest residual; only
  # the principal component is subject to EMA smoothing.
  expected = state.ema_low_rank + state.residual
  torch.testing.assert_close(approximate.float(), expected.float(), atol=1e-5, rtol=1e-5)


def test_svd_cache_offline_basis_and_factory():
  torch.manual_seed(1)
  reference = torch.randn(8, 5)
  source = SVDCacheCalibrator(rank=2)
  source.fit_basis(reference)
  basis = source.states["default"].basis
  singular_values = source.states["default"].singular_values

  target = SVDCacheCalibrator(beta=0.8, rank=2)
  target.set_basis(basis, singular_values)
  value = torch.randn(2, 4, 5)
  target.update(value)
  assert target.approximate().shape == value.shape

  config = SVDCacheCalibratorConfig(rank=2, beta=0.8)
  assert isinstance(Calibrator(config), SVDCacheCalibrator)
  assert config.calibrator_cache_type == "hidden_states"


def test_svd_cache_reset_preserves_offline_basis():
  torch.manual_seed(2)
  reference = torch.randn(6, 3)
  calibrator = SVDCacheCalibrator(rank=2)
  calibrator.fit_basis(reference)
  basis_before = calibrator.states["default"].basis.clone()
  calibrator.update(reference)

  calibrator.reset_cache()
  state = calibrator.states["default"]
  torch.testing.assert_close(state.basis, basis_before)
  assert state.ema_low_rank is None
  assert state.residual is None

  # A new session can immediately reuse the offline basis on its first update.
  value = torch.randn_like(reference)
  calibrator.update(value)
  assert calibrator.approximate().shape == value.shape


def test_svd_cache_loader_reset_and_case_insensitive_factory():
  options = load_cache_options_from_dict(
    {
      "enable_svd_cache": True,
      "svd_cache_rank": 3,
      "svd_cache_beta": 0.75,
    },
    reset=True,
  )
  config = options["calibrator_config"]
  assert isinstance(config, SVDCacheCalibratorConfig)
  assert config.rank == 3
  assert config.beta == 0.75
  assert isinstance(Calibrator(SVDCacheCalibratorConfig(calibrator_type="SVDCACHE")),
                    SVDCacheCalibrator)


def test_svd_cache_fixed_rank_uses_lowrank_svd(monkeypatch):
  reference = torch.randn(64, 32)
  original_svd = torch.linalg.svd
  svd_shapes = []

  def record_svd(matrix, *args, **kwargs):
    svd_shapes.append(tuple(matrix.shape))
    return original_svd(matrix, *args, **kwargs)

  monkeypatch.setattr(torch.linalg, "svd", record_svd)
  calibrator = SVDCacheCalibrator(rank=4)
  assert calibrator.fit_basis(reference) == 4
  state = calibrator.states["default"]
  assert state.basis.shape == (32, 4)
  assert state.singular_values.shape == (4, )
  assert (64, 32) not in svd_shapes
  assert all(min(shape) <= 12 for shape in svd_shapes)


def test_svd_cache_auto_rank_uses_total_matrix_energy():
  torch.manual_seed(3)
  reference = torch.randn(96, 40)
  reference[:, 3:] *= 0.01
  calibrator = SVDCacheCalibrator(energy_threshold=0.85)

  rank = calibrator.fit_basis(reference)

  state = calibrator.states["default"]
  assert rank == 3
  assert state.energy_ratio is not None
  assert state.energy_ratio >= 0.85
  assert state.basis.shape == (40, 3)


def test_svd_cache_basis_survives_context_refresh():
  config = SVDCacheCalibratorConfig(enable_encoder_calibrator=False, rank=2)
  cache_config = DBCacheConfig(num_inference_steps=4)
  manager = CachedContextManager()
  source = manager.new_context(
    name="layers",
    cache_config=cache_config,
    calibrator_config=config,
  )
  source.calibrator.fit_basis(torch.randn(16, 8), name="layers_Bn_hidden_states")
  expected_basis = source.calibrator.states["layers_Bn_hidden_states"].basis

  refreshed = manager.reset_context(
    source,
    cache_config=cache_config,
    calibrator_config=config,
  )

  restored = refreshed.calibrator.states["layers_Bn_hidden_states"]
  torch.testing.assert_close(restored.basis, expected_basis)
  assert restored.ema_low_rank is None
  assert restored.residual is None
