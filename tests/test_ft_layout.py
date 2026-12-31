import copy

import pytest
import torch

import model as M
from model.config import LossParams, ModelConfig, NNUEConfig
from model.nnue import NNUE
from model.utils.factor_layout import _exported, state_dict_ft_hier_factors

FEATURES = "Full_Threats+PP_3Wide+K32H3^"


def _cfg(hier: bool, members: int = 1) -> NNUEConfig:
    return NNUEConfig(
        features=FEATURES,
        model_config=ModelConfig(
            L1=64,
            L2=16,
            ft_hier_factors=hier,
            ls_ensemble=members,
            ls_keys="piececount:queen:pawnhalf:manyoffi",
            ls_factors="piececount+queen:pawnhalf:manyoffi",
        ),
        loss_params=LossParams(),
    )


def _random_nnue(hier: bool, members: int = 1) -> NNUE:
    torch.manual_seed(0)
    m = NNUE(_cfg(hier, members))
    with torch.no_grad():
        for p in m.model.parameters():
            p.uniform_(-0.2, 0.2)
    return m


@pytest.mark.parametrize("src_hier", [True, False])
@pytest.mark.parametrize("members", [1, 3])
def test_convert_ft_layout_keeps_exported_weights(src_hier, members):
    m = _random_nnue(src_hier, members)
    ref = _exported(m.model)
    stats = M.convert_ft_layout(m, _cfg(not src_hier))

    assert M.model_ft_hier_factors(m.model) == (not src_hier)
    assert stats["export_max_err"] < 1e-5
    assert stats["dropped"] if src_hier else stats["added"]
    for a, b in zip(ref, _exported(m.model)):
        assert torch.allclose(a, b, atol=1e-5)


def test_serialize_takes_checkpoint_ft_layout():
    # A hierarchical checkpoint loaded with flat options (nettest PR #700 step 4).
    m = _random_nnue(True)
    checkpoint = {"state_dict": m.state_dict()}
    assert state_dict_ft_hier_factors(checkpoint["state_dict"])

    cfg = _cfg(False)
    with pytest.raises(RuntimeError, match="virtual_from_weight"):
        NNUE(config=copy.deepcopy(cfg)).load_state_dict(checkpoint["state_dict"])

    M.use_checkpoint_stack_table(cfg, checkpoint)
    M.use_checkpoint_ft_layout(cfg, checkpoint)
    assert cfg.model_config.ft_hier_factors
    loaded = NNUE(config=cfg)
    loaded.load_state_dict(checkpoint["state_dict"])
    for a, b in zip(_exported(m.model), _exported(loaded.model)):
        assert torch.equal(a, b)


def test_flat_checkpoint_unchanged():
    m = _random_nnue(False)
    checkpoint = {"state_dict": m.state_dict()}
    cfg = _cfg(False)
    M.use_checkpoint_ft_layout(cfg, checkpoint)
    assert not cfg.model_config.ft_hier_factors
