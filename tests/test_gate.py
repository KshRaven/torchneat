"""Gate: defaults pass everything, constraints hold, and a population evolves with it."""

import numpy as np
import pytest
import torch

import torchneat.nn as nn
from torchneat import Config, NeatModule, Population
from torchneat.backends import seeding


def make_population(module, genomes=8):
    config = Config("gate", "tests")
    config.general.seed = 1
    config.genome.init_type = "normal"
    config.genome.weight_init_std = 1.0
    config.genome.weight_min_value = -np.inf
    config.genome.weight_max_value = np.inf
    config.genome.param_epsilon = 1e-12
    config.reproduction.min_species_size = 3
    config.reproduction.purge = 0
    config.species.compatibility_threshold = np.inf
    return Population(genomes, module, config, verbose=False)


@pytest.mark.parametrize("kwargs", [
    dict(static=True),
    dict(static=False),
    dict(static=False, dynamic_mode="linear"),
    dict(static=False, dynamic_mode="linear", rank=3),
    dict(static=False, groups=4, input_stat="abs", pool="mean"),
])
def test_fresh_population_passes_everything(kwargs):
    seeding.set_seed(1)
    gate = nn.Gate(16, dtype=torch.float64, **kwargs)
    make_population(gate)
    x = torch.randn(8, 5, 16, dtype=torch.float64)
    out, mask = gate(x, return_mask=True)
    assert torch.equal(out, x)
    assert bool(mask.all())
    assert bool(gate.static_mask().all())


def test_blocked_groups_are_zero_and_min_open_holds():
    gate = nn.Gate(8, static=True, groups=4, min_open=1, dtype=torch.float64)
    gate.gate_bias.data = -100 * torch.ones(2, 4, dtype=torch.float64)
    gate.gate_bias.data[1, 2] = -50
    x = torch.ones(2, 3, 8, dtype=torch.float64)
    out, mask = gate(x, return_mask=True)
    assert out.shape == x.shape
    assert out.count_nonzero(-1).eq(2).all()
    assert mask.sum(-1).eq(2).all()
    assert gate.static_mask().sum(-1).eq(1).all()


def test_max_open_limits_passing_groups():
    gate = nn.Gate(8, static=True, max_open=3, dtype=torch.float64)
    gate.gate_bias.data = torch.randn(4, 8, dtype=torch.float64) + 10
    assert gate.static_mask().sum(-1).eq(3).all()


def test_other_dim_matches_last_dim():
    gate = nn.Gate(6, static=False, dim=1, dtype=torch.float64)
    gate.gate_bias.data = torch.randn(3, 6, dtype=torch.float64) * 4
    x = torch.randn(3, 6, 5, dtype=torch.float64)
    last = nn.Gate(6, static=False, dim=-1, dtype=torch.float64)
    last.gate_bias.data = gate.gate_bias.data.clone()
    last.gate_gain.data = gate.gate_gain.data.clone()
    assert torch.equal(gate(x), last(x.transpose(1, 2)).transpose(1, 2))


def test_channel_gate_is_shared_over_trailing_dims():
    gate = nn.Gate(6, dim=2, pool="mean", pool_dims="trailing", dtype=torch.float64)
    gate.gate_bias.data = torch.randn(3, 6, dtype=torch.float64) * 4
    x = torch.randn(3, 4, 6, 5, 5, dtype=torch.float64)
    out, mask = gate(x, return_mask=True)
    assert out.shape == x.shape and mask.shape == x.shape
    assert bool((mask == mask[..., :1, :1]).all())


def test_genome_axis_cannot_be_gated():
    with pytest.raises(ValueError):
        nn.Gate(4, dim=0)


def test_ste_forward_is_hard_and_input_gradients_flow():
    gate = nn.Gate(4, static=True, mode="ste", dtype=torch.float64)
    gate.gate_bias.data = torch.tensor([[-100.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    x = torch.ones(1, 2, 4, dtype=torch.float64, requires_grad=True)
    out = gate(x)
    assert torch.equal(out, gate(x.detach()))
    out.sum().backward()
    assert x.grad.sum() == 6


def test_population_evolves_with_gate():
    seeding.set_seed(1)
    gate = nn.Gate(8, static=False, dtype=torch.float64)

    class Holder(NeatModule):
        def __init__(self):
            super().__init__()
            self.gate = gate

    holder = Holder()
    population = make_population(holder, 12)

    def evaluate(pop, **_):
        for index, genome in enumerate(pop.genomes.values()):
            genome.fitness = float(index)

    population.run(evaluate, generations=3, verbose=False)
    assert gate.gate_bias.shape[0] == 12
    assert gate(torch.randn(12, 2, 8, dtype=torch.float64)).shape == (12, 2, 8)


@pytest.mark.parametrize("levels,expected", [(2, {0.0, 1.0}), (3, {0.0, 0.5, 1.0}), (5, {0.0, 0.25, 0.5, 0.75, 1.0})])
def test_levels_give_fixed_gains(levels, expected):
    gate = nn.Gate(64, static=True, levels=levels, margin=0.0, min_open=0, dtype=torch.float64)
    gate.gate_bias.data = torch.randn_like(gate.gate_bias.data) * 100
    assert set(gate.static_gain().unique().tolist()) <= expected


def test_normalize_ignores_weight_scale():
    seeding.set_seed(0)
    gate = nn.Gate(16, static=True, normalize=True, bound=4.0, init_open=0.7, dtype=torch.float64)
    weights = torch.randn(4, 16, dtype=torch.float64)
    gate.gate_bias.data = weights
    before = gate.static_logits().clone()
    gate.gate_bias.data = weights * 1000
    assert torch.allclose(before, gate.static_logits())


def test_learned_noise():
    seeding.set_seed(1)
    gate = nn.Gate(16, noise=1.0, noise_learn=True, dtype=torch.float64)
    make_population(gate)
    scale = gate.noise_scale()
    assert scale.shape == (8, 16)
    assert bool(((scale >= 0) & (scale <= 1)).all())
    assert gate(torch.randn(8, 5, 16, dtype=torch.float64)).shape == (8, 5, 16)
