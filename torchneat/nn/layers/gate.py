"""Evolvable gate: every feature (or feature group) is passed, blocked or attenuated to one of a fixed number of levels."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Iterable, Union

import torch
from torch import Tensor

from ..module import NeatModule
from ..parameter import NeatParameter

_MODES = ("hard", "soft", "ste")
_DYNAMIC_MODES = ("elementwise", "linear")
_STATS = ("value", "abs", "square")
_POOLS = (None, "mean", "max")
_POOL_DIMS = ("all", "trailing")
GATE_OPTIONS = {          # keyword options of `Gate` and their defaults
    "dynamic_mode": "elementwise",
    "rank": None,
    "input_stat": "value",
    "input_norm": True,
    "pool": None,
    "pool_dims": "all",
    "margin": 6.0,
    "weight_scale": 1.0,
    "dynamic_range": 1.0,
    "min_open": 1,
    "max_open": None,
    "temperature": 1.0,
    "fill_value": 0.0,
    "rescale": False,
    "eps": 1e-8,
    "track": False,
    "init_open": None,
    "init_std": 0.25,
    "noise": 0.0,
    "bound": None,
    "dynamic_scale": 1.0,
    "normalize": False,
    "noise_learn": False,
    "noise_levels": 4,
}


def bits_for(levels: int) -> int:
    """Raw scores needed per value for ``levels`` levels: ceil(log2(levels))."""
    if levels < 2:
        raise ValueError(f"levels must be >= 2, got {levels}")
    return int(levels - 1).bit_length()


class Gate(NeatModule):
    """Passes feature groups of a tensor with a gain in ``[0, 1]`` and sets blocked parts to ``fill_value`` (zero).

    Every group owns ``bits = ceil(log2(levels))`` evolvable scores. Each becomes a bit (``logit > 0``), the bits are
    read as a binary number (first = most significant) and binned into ``levels`` evenly spaced gains, exactly like
    ``BinaryStepper``: ``levels=2`` is a plain open / closed gate, ``levels=100`` needs 7 scores per group. Resolution
    grows with the number of saturated scores instead of their precision, so it survives NEAT weight explosions::

        logit[bit] = margin + score(gate_bias[bit]) + dynamic_range * tanh(dynamic_scale * f(input)[bit])

    ``score(w) = weight_scale * w`` (``bound * tanh(weight_scale * w / bound)`` when ``bound`` is set). With
    ``normalize`` the weights are divided by their current population RMS first, so the gate behaves the same whatever
    ``weight_init_std`` / mutation power schedule is used and however large the weights grow; ``weight_scale`` is then
    the logit change per population standard deviation.

    ``gate_bias`` is the evolvable score; ``f`` only exists when ``static=False``.

    ``features``, ``static``, ``dim``, ``groups``, ``mode`` and ``levels`` are the main arguments; the others are
    keyword ``options`` with the defaults of ``GATE_OPTIONS``.

    Args:
        features: size of the gated dimension.
        static: ``True`` decides from the weights only; ``False`` also reads the input.
        dim: dimension to gate. Dimension 0 is the genome axis and cannot be gated.
        groups: number of independent decisions (``features`` must divide evenly); ``None``: one per feature.
        dynamic_mode: ``"elementwise"`` (one gain per group) or ``"linear"`` (all groups mix; ``rank`` makes it low rank).
        input_stat: ``"value"`` | ``"abs"`` | ``"square"`` statistic of the input the dynamic term reads.
        input_norm: RMS-normalise the input before the dynamic term reads it.
        pool, pool_dims: pool the statistic over the dims between genomes and features (``"mean"`` | ``"max"``).
        margin: logit offset; positive keeps groups open for small scores (overridden by ``init_open``).
        weight_scale: logit change per unit weight (per population RMS when ``normalize``).
        dynamic_range: bound of the input-dependent logit.
        min_open, max_open: groups that always pass / most groups that pass (ranked by their score).
        mode: ``"hard"`` | ``"soft"`` (sigmoid, differentiable) | ``"ste"`` (hard forward, soft backward).
        temperature: sigmoid temperature of ``soft`` and ``ste``.
        fill_value: value of blocked parts. rescale: scale passed features by groups / open groups.
        eps: numerical epsilon of the input normalisation.
        track: record usage during forward calls (read and cleared with :meth:`pop_tally`).
        levels: number of gain levels per group (2: open / closed).
        normalize: divide every evolvable weight by its current population RMS (scale-free scores).
        init_open: expected share of open bits in a fresh population; sets ``margin`` and overrides it.
        init_std: std of the initial weights, used by ``init_open`` when ``normalize`` is off.
        noise: largest standard deviation of Gaussian noise added to the logits in training mode (not in ``eval()``).
            A hard threshold gives evolution nothing to select on until a weight crosses zero; noise makes the pass
            decision a probability that moves smoothly with the weight. Set it to 0 to switch noise off, or change it
            during the run (e.g. from a scheduler) to anneal exploration.
        noise_learn: give every group evolvable noise weights: its noise std is ``noise * level`` where the level comes
            from ``noise_levels`` binary-coded levels, so genomes start exploring and can evolve towards no noise.
        noise_levels: number of noise levels per group when ``noise_learn`` is on.
        bound: limit of the weight score (``margin +- bound``); needs ``margin < bound`` so groups can still close.
        dynamic_scale: factor on the input-dependent term before its tanh.
    """

    def __init__(
        self, features: int, static: bool = False, dim: int = -1, groups: int | None = None,
        mode: str = "hard", levels: int = 2,
        device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32, **options,
    ):
        unknown = set(options) - set(GATE_OPTIONS)
        if unknown:
            raise TypeError(f"Unknown Gate options: {sorted(unknown)}")
        opt = {**GATE_OPTIONS, **options}
        # TODO: Use manage or manage_params or dict.get(str, default). In order of availability
        # TODO: Embrace somehwat pretty-print formatting, alligned tab spacing and identation code formatting
        dynamic_mode = opt["dynamic_mode"]
        rank = opt["rank"]
        input_stat = opt["input_stat"]
        input_norm = opt["input_norm"]
        pool = opt["pool"]
        pool_dims = opt["pool_dims"]
        margin = opt["margin"]
        weight_scale = opt["weight_scale"]
        dynamic_range = opt["dynamic_range"]
        min_open = opt["min_open"]
        max_open = opt["max_open"]
        temperature = opt["temperature"]
        fill_value = opt["fill_value"]
        rescale = opt["rescale"]
        eps = opt["eps"]
        track = opt["track"]
        init_open = opt["init_open"]
        init_std = opt["init_std"]
        noise = opt["noise"]
        bound = opt["bound"]
        dynamic_scale = opt["dynamic_scale"]
        normalize = opt["normalize"]
        noise_learn = opt["noise_learn"]
        noise_levels = opt["noise_levels"]
        groups = features if groups is None else groups
        max_open = groups if max_open is None else max_open
        if features < 1 or groups < 1 or features % groups != 0:
            raise ValueError(f"'groups' ({groups}) must divide 'features' ({features})")
        if not 0 <= min_open <= max_open <= groups or max_open < 1:
            raise ValueError(f"Expected 0 <= min_open <= max_open <= groups, got {min_open}, {max_open}, {groups}")
        if mode not in _MODES:
            raise ValueError(f"'mode' must be one of {_MODES}, got '{mode}'")
        if dynamic_mode not in _DYNAMIC_MODES:
            raise ValueError(f"'dynamic_mode' must be one of {_DYNAMIC_MODES}, got '{dynamic_mode}'")
        if input_stat not in _STATS:
            raise ValueError(f"'input_stat' must be one of {_STATS}, got '{input_stat}'")
        if pool not in _POOLS:
            raise ValueError(f"'pool' must be one of {_POOLS}, got '{pool}'")
        if pool_dims not in _POOL_DIMS:
            raise ValueError(f"'pool_dims' must be one of {_POOL_DIMS}, got '{pool_dims}'")
        if rank is not None and rank < 1:
            raise ValueError(f"'rank' must be positive, got {rank}")
        if temperature <= 0:
            raise ValueError(f"'temperature' must be positive, got {temperature}")
        if dim == 0:
            raise ValueError("Dimension 0 is the genome axis and cannot be gated")
        if noise < 0:
            raise ValueError(f"'noise' must be non-negative, got {noise}")
        bits, noise_bits = bits_for(levels), bits_for(noise_levels)
        if init_open is not None:
            if not 0.0 < init_open < 1.0:
                raise ValueError(f"'init_open' must be in (0, 1), got {init_open}")
            q = NormalDist().inv_cdf(init_open)
            if normalize:
                margin = bound * math.tanh(weight_scale * q / bound) if bound else weight_scale * q
            else:
                margin = float(weight_scale) * float(init_std) * q
        if bound is not None and (bound <= 0 or margin >= bound):
            raise ValueError(f"'bound' must be positive and above 'margin' ({margin:.3g}) so groups can close, got {bound}")

        super().__init__(
            features=features, static=static, dim=dim, groups=groups, mode=mode, levels=levels,
            dynamic_mode=None if static else dynamic_mode, rank=rank if not static else None,
            min_open=min_open, max_open=max_open, normalize=normalize,
        )
        self.features = features
        self.static = static
        self.dim = dim
        self.groups = groups
        self.group_size = features // groups
        self.dynamic_mode = dynamic_mode
        self.rank = rank
        self.input_stat = input_stat
        self.input_norm = input_norm
        self.pool = pool
        self.pool_dims = pool_dims
        self.margin = float(margin)
        self.weight_scale = float(weight_scale)
        self.dynamic_range = float(dynamic_range)
        self.min_open = min_open
        self.max_open = max_open
        self.mode = mode
        self.temperature = float(temperature)
        self.fill_value = float(fill_value)
        self.rescale = rescale
        self.eps = eps
        self.track = track
        self.init_open = init_open
        self.init_std = float(init_std)
        self.noise = float(noise)
        self.bound = None if bound is None else float(bound)
        self.dynamic_scale = float(dynamic_scale)
        self.levels = levels
        self.bits = bits
        self.normalize = normalize
        self.noise_learn = noise_learn
        self.noise_levels = noise_levels
        self.noise_bits = noise_bits
        self._tally: Tensor | None = None
        self._count: Tensor | None = None
        self._kept: Tensor | None = None
        self._dyn: Tensor | None = None

        def shape(n: int) -> tuple[int, ...]:
            return (groups, n) if n > 1 else (groups,)

        self.gate_bias: NeatParameter = NeatParameter(shape(bits), False, device, dtype)
        self.gate_noise: NeatParameter = NeatParameter(shape(noise_bits), False, device, dtype) if noise_learn else None
        self.gate_gain: NeatParameter = None
        self.gate_mix: NeatParameter = None
        self.gate_down: NeatParameter = None
        self.gate_up: NeatParameter = None
        if not static:
            if dynamic_mode == "elementwise":
                self.gate_gain = NeatParameter(shape(bits), False, device, dtype)
            elif rank is None:
                self.gate_mix = NeatParameter((groups, groups * bits), False, device, dtype)
            else:
                self.gate_down = NeatParameter((groups, rank), False, device, dtype)
                self.gate_up = NeatParameter((rank, groups * bits), False, device, dtype)

    # ------------------------------------------------------------------ parameters

    @staticmethod
    def _rms(parameter: NeatParameter) -> Tensor:
        with torch.no_grad():
            data = parameter.data.detach()
            data = data.to(torch.promote_types(data.dtype, torch.float32))     # float64 keeps its precision
            return data.pow(2).mean().sqrt().clamp_min(1e-6)

    def weight_ref(self) -> float:
        """Reference the scores are divided by: the population RMS of ``gate_bias`` (1 without ``normalize``)."""
        return float(self._rms(self.gate_bias)) if self.normalize else 1.0

    def _weights(self, parameter: NeatParameter, keys) -> Tensor:
        """Parameters of ``keys``, divided by the population RMS with ``normalize``."""
        w = parameter[keys]
        return w / self._rms(parameter).to(w.dtype) if self.normalize else w

    @staticmethod
    def _bit_axis(w: Tensor) -> Tensor:
        """``(genomes, groups)`` -> ``(genomes, groups, 1)``; multi-bit weights pass through."""
        return w.unsqueeze(-1) if w.ndim == 2 else w

    def score(self, weights: Tensor) -> Tensor:
        """Static logit of normalised or raw scores: ``margin + weight_scale * w``, bounded to ``margin +- bound``."""
        z = self.weight_scale * weights
        if self.bound is None:
            return self.margin + z
        return self.margin + self.bound * torch.tanh(z / self.bound)

    def static_logits(self, keys: Union[int, Iterable[int]] = None) -> Tensor:
        """Logits of the weights alone, ``(genomes, groups, bits)``."""
        return self.score(self._bit_axis(self._weights(self.gate_bias, keys)))

    # ------------------------------------------------------------------ levels

    @staticmethod
    def _powers(count: int, ref: Tensor) -> Tensor:
        return 2.0 ** torch.arange(count - 1, -1, -1, device=ref.device, dtype=torch.float32)

    def _decode(self, bits: Tensor, levels: int) -> Tensor:
        count = bits.shape[-1]
        state = (bits.to(torch.float32) * self._powers(count, bits)).sum(-1)
        index = torch.floor((state + 0.5) * levels / 2 ** count).clamp(0, levels - 1)
        return index / (levels - 1)

    def _constrain(self, level: Tensor, priority: Tensor) -> Tensor:
        if self.max_open < self.groups:
            index = priority.topk(self.max_open, dim=-1).indices
            allowed = torch.zeros_like(level, dtype=torch.bool).scatter_(-1, index, torch.ones_like(index, dtype=torch.bool))
            level = level * allowed.to(level.dtype)
        if self.min_open > 0:
            index = priority.topk(self.min_open, dim=-1).indices
            forced = torch.zeros_like(level, dtype=torch.bool).scatter_(-1, index, torch.ones_like(index, dtype=torch.bool))
            level = torch.where(forced & (level <= 0), torch.ones_like(level), level)
        return level

    def _hard_gain(self, logits: Tensor) -> Tensor:
        """Gain of the groups from bit logits ``(..., groups, bits)``; min / max open applied. No gradient."""
        scores = logits.detach()
        powers = self._powers(self.bits, scores)
        priority = (scores * powers).sum(-1) / powers.sum()
        return self._constrain(self._decode(scores > 0, self.levels), priority)

    def _gain(self, logits: Tensor) -> Tensor:
        hard = self._hard_gain(logits)
        if self.mode == "hard":
            return hard
        powers = self._powers(self.bits, logits)
        soft = (torch.sigmoid(logits / self.temperature) * powers).sum(-1) / powers.sum()
        if self.mode == "soft":
            return soft
        if torch.is_grad_enabled() and logits.requires_grad:
            return hard + (soft - soft.detach())
        return hard

    def static_gain(self, keys: Union[int, Iterable[int]] = None) -> Tensor:
        """Gain per genome and group from the weights alone, ``(genomes, groups)`` float."""
        return self._hard_gain(self.static_logits(keys).detach())

    def static_mask(self, keys: Union[int, Iterable[int]] = None) -> Tensor:
        """Groups the weights alone leave at least partly open, ``(genomes, groups)`` bool."""
        return self.static_gain(keys) > 0

    def open_fraction(self, keys: Union[int, Iterable[int]] = None) -> Tensor:
        """Mean gain the weights alone give, per genome."""
        return self.static_gain(keys).to(self.gate_bias.dtype).mean(-1)

    def noise_scale(self, keys: Union[int, Iterable[int]] = None) -> Tensor | None:
        """Noise std per genome and group, ``(genomes, groups)``; ``None`` without ``noise_learn``."""
        if self.gate_noise is None:
            return None
        w = self._bit_axis(self.gate_noise[keys])
        return self.noise * self._decode(w.detach() > 0, self.noise_levels)

    # ------------------------------------------------------------------ forward

    def _axis(self, tensor: Tensor) -> int:
        dim = self.dim if self.dim >= 0 else tensor.ndim + self.dim
        if not 1 <= dim < tensor.ndim:
            raise ValueError(f"Cannot gate dimension {self.dim} of a tensor with shape {tuple(tensor.shape)}; "
                             f"dimension 0 is the genome axis")
        return dim

    def _statistic(self, x: Tensor, trail: int) -> Tensor:
        if self.input_norm:
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.input_stat == "abs":
            x = x.abs()
        elif self.input_stat == "square":
            x = x.square()
        if self.group_size > 1:
            x = x.unflatten(-1, (self.groups, self.group_size)).mean(-1)
        if self.pool is not None:
            first = 1 if self.pool_dims == "all" else x.ndim - 1 - trail
            dims = tuple(range(first, x.ndim - 1))
            if dims:
                x = x.mean(dims, keepdim=True) if self.pool == "mean" else x.amax(dims, keepdim=True)
        return x

    def _project(self, s: Tensor, keys) -> Tensor:
        """Input-dependent term, ``(..., groups, bits)``."""
        if self.dynamic_mode == "elementwise":
            s = s.unsqueeze(-1)
            return s * self.expand(self._bit_axis(self._weights(self.gate_gain, keys)), s, keys=keys)
        q = s.unsqueeze(-2)
        if self.rank is None:
            mix = self.expand(self._weights(self.gate_mix, keys), q, keys=keys)
            z = torch.matmul(q, mix).squeeze(-2) / math.sqrt(self.groups)
        else:
            down = self.expand(self._weights(self.gate_down, keys), q, keys=keys)
            up = self.expand(self._weights(self.gate_up, keys), q, keys=keys)
            z = (torch.matmul(torch.matmul(q, down) / math.sqrt(self.groups), up) / math.sqrt(self.rank)).squeeze(-2)
        return z.unflatten(-1, (self.groups, self.bits))

    def _base(self, x: Tensor, keys) -> Tensor:
        ref = x.unsqueeze(-1)
        return self.expand(self.static_logits(keys), ref, keys=keys)

    def _logits(self, x: Tensor, keys, trail: int) -> Tensor:
        base = self._base(x, keys)
        if self.static:
            return base
        z = self._project(self._statistic(x, trail), keys)
        return base + self.dynamic_range * torch.tanh(self.dynamic_scale * z)

    def _noise(self, logits: Tensor, x: Tensor, keys) -> Tensor:
        if self.gate_noise is None:
            return logits + self.noise * torch.randn_like(logits)
        scale = self.expand(self.noise_scale(keys).unsqueeze(-1), x.unsqueeze(-1), keys=keys)
        return logits + scale.to(logits.dtype) * torch.randn_like(logits)

    def update(self, genomes, params=None, verify=False):
        self._tally = self._count = self._kept = self._dyn = None
        return super().update(genomes, params, verify)

    def _record(self, gain: Tensor, x: Tensor, logits: Tensor, keys) -> None:
        with torch.no_grad():
            samples = max(1, math.prod(x.shape[1:-1]))
            lead = tuple(range(1, gain.ndim - 1))
            rate = gain.detach().to(torch.float32)
            energy = x.detach().float().pow(2)
            if self.group_size > 1:
                energy = energy.unflatten(-1, (self.groups, self.group_size)).mean(-1)
            kept = (energy * rate.square()).sum(-1) / energy.sum(-1).clamp_min(1e-12)
            if self.static:
                dyn = torch.zeros_like(kept)
            else:
                dyn = (logits.detach() - self._base(x, keys).detach()).float().abs().mean((-2, -1))
            if lead:
                rate, kept, dyn = rate.mean(lead), kept.mean(tuple(range(1, kept.ndim))), dyn.mean(tuple(range(1, dyn.ndim)))
            rows = torch.as_tensor(self.gate_bias.get_list(keys), device=rate.device)
            total = self.gate_bias.data.shape[0]
            if self._tally is None or self._tally.shape[0] != total or self._tally.device != rate.device:
                self._tally = torch.zeros(total, self.groups, dtype=torch.float32, device=rate.device)
                self._count = torch.zeros(total, dtype=torch.float32, device=rate.device)
                self._kept = torch.zeros(total, dtype=torch.float32, device=rate.device)
                self._dyn = torch.zeros(total, dtype=torch.float32, device=rate.device)
            self._tally.index_add_(0, rows, rate * samples)
            self._kept.index_add_(0, rows, kept * samples)
            self._dyn.index_add_(0, rows, dyn * samples)
            self._count.index_add_(0, rows, torch.full((rows.numel(),), float(samples), device=rate.device))

    def pop_tally(self):
        """Usage per genome row since the last call or population update, then clears it.

        Returns ``(rates (rows, groups), samples (rows,), {genome key: row}, kept (rows,), dyn (rows,))`` or ``None``
        when nothing was recorded. ``rates``: mean gain per group; ``kept``: share of the input's energy that passed;
        ``dyn``: mean absolute input-dependent (plus noise) logit term.
        """
        if self._tally is None:
            return None
        n = self._count.clamp_min(1.0)
        result = (self._tally / n.unsqueeze(-1), self._count.clone(), dict(self.gate_bias.mapping or self.mapping or {}),
                  self._kept / n, self._dyn / n)
        self._tally = self._count = self._kept = self._dyn = None
        return result

    def forward(self, tensor: Tensor, keys: Union[int, Iterable[int]] = None, return_mask: bool = False):
        dim = self._axis(tensor)
        x = tensor if dim == tensor.ndim - 1 else tensor.movedim(dim, -1)
        if x.shape[-1] != self.features:
            raise ValueError(f"Expected {self.features} features along dimension {self.dim}, got {x.shape[-1]}")

        logits = self._logits(x, keys, tensor.ndim - 1 - dim)
        if self.training and self.noise > 0.0:
            logits = self._noise(logits, x, keys)
        gate = self._gain(logits).to(x.dtype)

        if self.track:
            self._record(gate, x, logits, keys)

        factor = None
        if self.rescale:
            factor = self.groups / gate.detach().sum(-1, keepdim=True).clamp(min=1.0)
        if self.group_size > 1:
            gate = gate.repeat_interleave(self.group_size, dim=-1)

        out = x * gate
        if factor is not None:
            out = out * factor
        if self.fill_value != 0.0:
            out = out + self.fill_value * (1 - gate)
        if dim != tensor.ndim - 1:
            out = out.movedim(-1, dim)
            gate = gate.movedim(-1, dim)
        return (out, gate.detach().expand_as(out)) if return_mask else out
