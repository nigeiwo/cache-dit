"""Dependency contracts must fail before CFG hooks or process groups are created."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


class _LegacyQwen(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states=None,
              txt_seq_lens=None,
              return_dict=False):
    return (hidden_states, )


class _MaskQwen(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states=None,
              encoder_hidden_states_mask=None,
              return_dict=False):
    return (hidden_states, )


class QwenImagePipeline:

  def __init__(self, model):
    self.transformer = model
    self.scheduler = SimpleNamespace(step=lambda *args, **kwargs: None)

  def prepare_latents(self):
    return torch.zeros(1)

  def encode_prompt(self):
    return torch.zeros(1, 1, 1), None


def test_legacy_qwen_contract_rejected_before_mutation():
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  pipe = QwenImagePipeline(_LegacyQwen())
  forward = pipe.transformer.forward
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2), \
       patch("torch.distributed.new_group") as new_group:
    with pytest.raises(ValueError, match="legacy txt_seq_lens"):
      validate_cfg_parallel_pipeline(pipe)
    new_group.assert_not_called()
  assert pipe.transformer.forward == forward
  assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")


def test_mask_based_qwen_contract_accepts_supported_entrypoint():
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2), \
       patch("torch.distributed.new_group") as new_group:
    validate_cfg_parallel_pipeline(QwenImagePipeline(_MaskQwen()))
    new_group.assert_not_called()


def test_nested_cfg_cp_mesh_requires_supported_torch_before_mutation():
  from cache_dit import ParallelismConfig
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  config = ParallelismConfig(cfg_size=2, ulysses_size=2)
  pipe = QwenImagePipeline(_MaskQwen())
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=4), \
       patch("torch.__version__", "2.9.1"), \
       patch("torch.distributed.new_group") as new_group:
    with pytest.raises(RuntimeError, match="PyTorch >= 2.10"):
      validate_cfg_parallel_pipeline(pipe, config)
    new_group.assert_not_called()
  assert config._mesh is None
