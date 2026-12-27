"""
Reporting helper for ``nn.Gate``: a log source for the RL trainers (``add_log_source``) that shows how the genomes,
the best one in particular, use the gate where it sits in the model.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Iterable

import numpy as np
import torch

from .attention import _pearson

__all__ = ['gate_logger', 'enable_gate_tracking']

SECTION = 'gate'
EDGE = 0.02  # a pass rate within EDGE of 0 / 1 counts as always closed / always open


def enable_gate_tracking(models: Iterable[Any], enabled: bool = True) -> int:
    """Switches pass-rate tracking on every ``Gate`` of ``models``; returns how many gates were found."""
    from ..nn.layers.gate import Gate

    found = 0
    for model in models:
        for module in model.modules():
            if isinstance(module, Gate):
                module.track = enabled
                found += 1
    return found


def _gates(model) -> list[tuple[str, Any]]:
    from ..nn.layers.gate import Gate

    return [(name, module) for name, module in model.named_modules() if isinstance(module, Gate)]


def _location(model, path: str, gate) -> str:
    """Where the gate sits: its path, its neighbours in the parent sequence, what it gates and its settings."""
    parent_path = path.rsplit('.', 1)[0] if '.' in path else ''
    try:
        parent = model.get_submodule(parent_path) if parent_path else model
    except AttributeError:
        parent = model
    where = f"`{path}`"
    layers = getattr(parent, 'modules_list', None)
    if layers is not None:
        items = list(layers)
        index = next((i for i, m in enumerate(items) if m is gate), None)
        if index is not None:
            before = items[index - 1].__class__.__name__ if index > 0 else 'the input'
            after = items[index + 1].__class__.__name__ if index + 1 < len(items) else 'the output'
            where += f", step {index + 1} of {len(items)} after **{before}**, before **{after}**"
    kind = 'static' if gate.static else f"dynamic ({gate.dynamic_mode})"
    return (f"{where}. Gates dimension {gate.dim}: {gate.features} features in {gate.groups} group(s), {kind}, "
            f"mode={gate.mode}, margin={gate.margin:.3g}, weight_scale={gate.weight_scale:g}, bound={gate.bound}, "
            f"dynamic_range={gate.dynamic_range:g}, noise={gate.noise:g}, min_open={gate.min_open}, "
            f"max_open={gate.max_open}, levels={gate.levels}, normalize={gate.normalize}, "
            f"noise_learn={gate.noise_learn}.")


_HINTS = {
    # weights
    'logit_min_pop': "**How close any genome is to closing a group.** Lowest gate logit over every genome and group "
                     "(a group passes above 0). Flat and far above 0 = the weights are not moving toward gating; "
                     "falling = selection is pushing scores down.",
    'logit_mean_pop': "Mean gate logit over the population. A drift here is the population's weights shifting.",
    'logit_min_best': "Lowest gate logit of the best genome. Below 0 = that group is closed by the weights.",
    'logit_mean_best': "Mean gate logit of the best genome.",
    'step_logit': "How far one weight mutation (current scheduled power) moves a logit. About 0.3-1.5 is healthy: "
                  "far below = weights cannot reach the threshold in reasonable time, far above = a single mutation "
                  "flips groups at random.",
    'init_spread_logit': "Spread of the logits of freshly drawn weights (current scheduled init std). Several units "
                         "above the margin = new genomes start with arbitrary gates.",
    'steps_to_flip_pop': "Mutation steps of the current mutation power that the closest genome still needs to close its "
                         "nearest group (weight distance to the threshold / power). Hundreds or more = effectively never.",
    'static_open_best': "Share of groups the **best genome's weights alone** leave open (input ignored). 1 = nothing "
                        "blocked, falling = the weights learned to close groups.",
    'static_open_pop_mean': "Same, averaged over the population.",
    'static_open_pop_min': "Same, for the genome that closed the most.",
    'static_open_pop_max': "Same, for the genome that closed the least.",
    'static_open_hist': "Distribution over genomes of the weight-only open share (newer = darker).",
    'partial_best': "Share of the best genome's groups its weights set to a partial gain (between 0 and 1).",
    'noise_best': "Mean learned noise std of the best genome. Falling = it is moving from exploring to fixed decisions.",
    'noise_pop_mean': "Mean learned noise std over the population.",
    'closed_best': "Groups the best genome's weights close for every input.",
    'closed_pop_total': "Groups closed by the weights summed over all genomes.",
    'gain_abs_best': "Mean absolute input gain of the best genome. Growing = the genome is starting to read the input.",
    # measured
    'open_best': "**Measured** share of (group, sample) pairs the best genome's gate passed during the last rollout. "
                 "Below the weight-only share = the input (or noise) closes more groups.",
    'open_pop_mean': "Measured pass share averaged over the genomes that ran in the rollout.",
    'open_pop_min': "Measured pass share of the genome that blocked the most.",
    'open_pop_max': "Measured pass share of the genome that blocked the least.",
    'kept_energy_best': "Share of the input's squared magnitude that the best genome's gate let through. 1 = the gate "
                        "changes nothing downstream; lower = information is actually being removed.",
    'kept_energy_pop_mean': "Same, averaged over the genomes that ran.",
    'dyn_abs_best': "Mean size of the input-dependent (plus noise) logit term of the best genome. Compare with the "
                    "lowest logit: it can only change a decision when it is as large.",
    'open_rate_hist_best': "Distribution over the best genome's groups of how often each passes. Spikes at 0 and 1 = "
                           "a fixed filter; mass in between = groups chosen per input.",
    'always_open_best': "Fraction of the best genome's groups that passed every time.",
    'always_closed_best': "Fraction of the best genome's groups that never passed.",
    'switching_best': "Fraction of the best genome's groups whose measured gain differs from the weights-only gain: "
                      "the part of the gate driven by the input or noise.",
    'entropy_best': "Mean binary entropy (bits) of the best genome's group pass rates. 0 = every group is fixed open "
                    "or closed, 1 = every group is a coin flip over the rollout.",
    'samples_best': "Samples the best genome's gate saw in the last rollout.",
    'fitness_corr_static': "**Does closing pay off?** Correlation (-1..1) of fitness with the weight-only open share "
                           "across genomes. Negative = genomes that close more are fitter. Noisy with few genomes.",
    'fitness_corr_open': "Same with the measured pass share of the rollout.",
    'fitness_gap_closing': "Mean fitness of the half that blocks more minus the half that blocks less. **> 0** = "
                           "blocking pays off.",
    'open_rate_history': "Heatmap of the best genome's pass rate per group (columns) over the last updates (rows, "
                         "newest at the bottom). Bright = passes, dark = blocked.",
    'diagnosis': "What the gate is doing and which hyper-parameters would change it.",
}


def _layout(plans: dict[str, set[str]]) -> dict:
    charts: dict[str, list] = {}
    for label, names in plans.items():
        def tags(*wanted: str) -> list[str]:
            return [f"{SECTION}/{label}/{n}" for n in wanted if n in names]

        def add(title: str, *wanted: str) -> None:
            chosen = tags(*wanted)
            if chosen:
                charts[f"{label} | {title}"] = ['Multiline', chosen]

        add("distance to closing: gate logits (a group closes below 0)", 'logit_min_pop', 'logit_mean_pop', 'logit_min_best', 'logit_mean_best')
        add("mutation steps the closest genome still needs", 'steps_to_flip_pop')
        add("scale check: logit moved by one mutation / by fresh weights", 'step_logit', 'init_spread_logit')
        add("share of groups open", 'open_best', 'static_open_best', 'open_pop_mean', 'open_pop_min', 'open_pop_max')
        add("learned noise std", 'noise_best', 'noise_pop_mean')
        add("best genome: partial gains", 'partial_best')
        add("input energy passed through the gate", 'kept_energy_best', 'kept_energy_pop_mean')
        add("best genome: fixed open / fixed closed / input-dependent", 'always_open_best', 'always_closed_best', 'switching_best')
        add("input term vs lowest logit (best genome)", 'dyn_abs_best', 'logit_min_best', 'gain_abs_best')
        add("how input-driven is the best genome (bits)", 'entropy_best')
        add("does closing pay off? (correlation with fitness)", 'fitness_corr_static', 'fitness_corr_open')
        add("fitness gap: blocking half - passing half", 'fitness_gap_closing')
    return {'Gate': charts}


_LAYOUT_HINT = ("How the genomes use the **Gate**: how far their weights are from closing anything, what the best genome "
                "passes and removes during rollouts, how much of that depends on the input, and whether blocking pays "
                "off. Read the 'distance to closing' charts first: while the lowest logit stays far above 0 the gate is "
                "inert. The `diagnosis` text names the hyper-parameters to change.")


def _heatmap(rows: list[np.ndarray]) -> np.ndarray:
    image = np.stack(rows)                                   # (updates, groups), values in 0..1
    columns = max(1, 256 // image.shape[1])
    return np.repeat(np.repeat(image, columns, axis=1), 3, axis=0)


def _entropy(rate: np.ndarray) -> float:
    p = np.clip(rate.astype(np.float64), 1e-9, 1 - 1e-9)
    return float((-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).mean())


def _config_value(trainer, name: str) -> float | None:
    """Current genome config value (the schedulers change it), or None when it cannot be found."""
    config = getattr(getattr(trainer, 'population', None), 'config', None)
    for owner in (getattr(config, 'genome', None), config):
        value = getattr(owner, name, None)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _calibration(gate, scale: float, power: float | None, init_std: float | None) -> str:
    """Is the gate's scale suited to the current (scheduled) weight values? ``scale``: logit change per unit weight."""
    notes = []
    per_weight = scale / gate.weight_scale
    if power:
        step = scale * power
        if step > 2.0:
            notes.append(f"one weight mutation moves a logit by about {step:.1f}: too coarse, lower weight_scale to "
                         f"about {1.0 / (power * per_weight):.2g}")
        elif step < 0.15:
            notes.append(f"one weight mutation moves a logit by only {step:.2f}: too slow, raise weight_scale to about "
                         f"{0.5 / (power * per_weight):.2g}")
        if gate.bound is None and step > 0.5:
            notes.append("set bound (e.g. 4) so that a large scheduled mutation power cannot push logits to extremes")
    spread = gate.weight_scale if gate.normalize else scale * (init_std or 0.0)
    if spread > 3.0:
        notes.append(f"fresh weights spread the logits by {spread:.1f}: scores saturate and mutations rarely flip them")
    if gate.bound is not None and gate.margin + gate.bound < 3 * gate.noise:
        notes.append("margin + bound is within 3 noise: a group can never be reliably open, lower noise or raise bound")
    return ' '.join(f"Calibration: {n}." for n in notes)


def _diagnosis(gate, scale: float, closed_total: int, logit_min: float, power: float | None, best: dict[str, float],
               init_std: float | None = None, frozen: bool = False) -> str:
    message = _status(gate, scale, closed_total, logit_min, power, best, frozen)
    calibration = _calibration(gate, scale, power, init_std)
    return f"{message} {calibration}" if calibration else message


def _status(gate, scale: float, closed_total: int, logit_min: float, power: float | None, best: dict[str, float],
            frozen: bool) -> str:
    r = gate.dynamic_range
    if gate.min_open >= gate.groups:
        return f"OFF: min_open={gate.min_open} equals groups={gate.groups}, so no group can ever close."
    switching = best.get('switching', 0.0)
    if closed_total == 0 and switching == 0.0 and best.get('open', 1.0) >= 1.0 - EDGE:
        lines = [f"INACTIVE: no genome closes any group by its weights. The lowest logit is {logit_min:.2f} "
                 f"(margin {gate.margin:.2f})."]
        if not gate.static and logit_min > r + gate.noise * 3:
            lines.append(f"The input term moves a logit by at most {r:g}, so it cannot close a group on its own.")
        fixes = ["`init_open=0.9` starts about 10% of the scores closed"]
        if not gate.normalize:
            fixes.append("`normalize=True` keeps the logit scale independent of the weight schedules")
        if power:
            fixes.append(f"`weight_scale={gate.weight_scale / (scale * power):.2g}` makes one mutation move a logit by about 1")
        fixes.append(f"`noise={max(gate.noise, 1.0):g}` with `noise_learn=True` adds exploration that evolution can turn down")
        lines.append("Try: " + "; ".join(fixes) + ".")
        return ' '.join(lines)
    parts = [f"{'FROZEN' if frozen else 'ACTIVE'}: {closed_total} group(s) closed by the weights over the population"]
    if 'open' in best:
        parts.append(f"best genome passed {best['open']:.0%} of the gain, {switching:.0%} of groups depend on "
                     f"input/noise, {best.get('kept', 1.0):.0%} of the input energy got through")
    if frozen:
        parts.append("every genome has the same weight-only gate, so selection has nothing to compare: raise noise, "
                     "enable noise_learn or normalize, or lower weight_scale")
    elif closed_total == 0:
        parts.append("only the input term / noise is closing groups; weights have not started to")
    return '; '.join(parts) + '.'


def gate_logger(population: bool = True, history: int = 128, text: bool = True, live: bool = True) -> Callable[[Any], dict]:
    """
    Log source for ``Algorithm.add_log_source`` that shows how the genomes use every ``nn.Gate`` of the trainer's models.

    ``trainer.add_log_source('gate', gate_logger())``

    Tags are ``gate/<label>/<name>`` with ``<label>`` = ``m<i>`` (i-th model; ``m<i>_<path>`` when a model has several
    gates). Only tags that apply to the gate's settings are written (no input tags for a static gate, no measured tags
    with ``live=False`` ...). The gate's location is written as text and in every hint, and ``diagnosis`` (text) says
    whether the gate is inert and which hyper-parameters would change that.

    Weights (what the genome's weights decide for any input): ``logit_{mean,min}_{best,pop}``, ``steps_to_flip_pop``,
    ``static_open_best`` / ``static_open_pop_{mean,min,max}`` / ``static_open_hist``, ``closed_best``,
    ``closed_pop_total``, ``gain_abs_best`` (dynamic gates), ``fitness_corr_static``.

    Measured on the last rollout (tracking is switched on by this source): ``open_best``, ``open_pop_{mean,min,max}``,
    ``kept_energy_{best,pop_mean}``, ``open_rate_hist_best``, ``always_open_best``, ``always_closed_best``,
    ``switching_best``, ``entropy_best``, ``dyn_abs_best``, ``samples_best``, ``fitness_corr_open``,
    ``fitness_gap_closing`` and ``open_rate_history`` (an image of the best genome's pass rate per group).

    :param population: Also log the population statistics and the fitness relations.
    :param history: Updates kept in the pass-rate image (0: no image).
    :param text: Write the gate's location, the diagnosis and the best genome's closed groups as text.
    :param live: Measure the pass rates during rollouts (False: only the weight tags).
    """
    state: dict[str, Any] = {'located': set(), 'where': {}, 'closed': {}, 'rows': {}, 'plans': {},
                             'diag': {}, 'image_failed': False, 'planned': 0}

    def write_text(trainer, tag: str, value: str, step: int) -> None:
        try:
            trainer.tb.call('add_text', tag, value, step)
        except Exception as e:
            warnings.warn(f"gate_logger: could not write {tag}: {e!r}")

    def source(trainer) -> dict[str, dict[str, Any]]:
        out: dict[str, Any] = {}
        genomes = trainer.population.genomes
        step = getattr(trainer, 'updates_done', 0)
        power, init_std = _config_value(trainer, 'weight_mutate_power'), _config_value(trainer, 'weight_init_std')
        with torch.no_grad():
            seen_models: set[int] = set()
            for mi, model in enumerate(trainer.models):
                if id(model) in seen_models:  # one model shared by several genera
                    continue
                seen_models.add(id(model))
                gates = _gates(model)
                keys = [k for k in genomes.keys() if k in model.mapping]
                if not gates or not keys:
                    continue
                fitness = np.array([-np.inf if genomes[k].fitness is None else float(genomes[k].fitness) for k in keys])
                bi = int(np.argmax(fitness))
                finite = np.isfinite(fitness)
                for path, gate in gates:
                    label = f"m{mi}" if len(gates) == 1 else f"m{mi}_{path.replace('.', '_')}"
                    if label not in state['where']:
                        state['where'][label] = _location(model, path, gate)
                    if text and label not in state['located']:
                        state['located'].add(label)
                        write_text(trainer, f"{SECTION}/{label}/location", state['where'][label], step)
                    if gate.min_open >= gate.groups:
                        if text and state['diag'].get(label) is None:
                            state['diag'][label] = _diagnosis(gate, gate.weight_scale, 0, 0.0, power, {}, init_std)
                            write_text(trainer, f"{SECTION}/{label}/diagnosis", state['diag'][label], step)
                        continue
                    if live and not gate.track:
                        gate.track = True
                    names = state['plans'].setdefault(label, set())

                    def put(name: str, value) -> None:
                        out[f"{label}/{name}"] = value
                        names.add(name)

                    # weights only
                    gain = gate.static_gain(keys).float().cpu().numpy()                 # (genomes, groups)
                    logits = gate.static_logits(keys).float().amax(-1).cpu().numpy()    # highest bit of every group
                    ref = gate.weight_ref()
                    scale = gate.weight_scale / ref
                    share = gain.mean(-1)
                    closed_total = int((gain <= 0).sum())
                    frozen = len(keys) > 1 and closed_total > 0 and bool((gain == gain[0]).all())
                    logit_min = float(logits.min())
                    put('logit_min_best', float(logits[bi].min()))
                    put('logit_mean_best', float(logits[bi].mean()))
                    put('static_open_best', float(share[bi]))
                    put('closed_best', int((gain[bi] <= 0).sum()))
                    if gate.levels > 2:
                        put('partial_best', float(((gain[bi] > 0) & (gain[bi] < 1)).mean()))
                    if gate.gate_gain is not None:
                        weight = gate.gate_gain[keys].float().abs()
                        put('gain_abs_best', float(weight.mean(tuple(range(1, weight.ndim)))[bi]))
                    noise = gate.noise_scale(keys)
                    if noise is not None:
                        noise = noise.float().mean(-1).cpu().numpy()
                        put('noise_best', float(noise[bi]))
                    if power:
                        put('step_logit', float(scale * power))
                    if init_std:
                        put('init_spread_logit', float(gate.weight_scale if gate.normalize else scale * init_std))
                    if population:
                        put('logit_min_pop', logit_min)
                        put('logit_mean_pop', float(logits.mean()))
                        put('closed_pop_total', closed_total)
                        if power:
                            limit = -gate.margin
                            if gate.bound is not None:
                                limit = gate.bound * float(np.arctanh(np.clip(limit / gate.bound, -0.999999, 0.999999)))
                            raw = gate.gate_bias[keys].float()
                            raw = raw.unsqueeze(-1) if raw.ndim == 2 else raw
                            distance = (raw - limit / scale).clamp_min(0).amax(-1)
                            distance = distance[distance > 0]
                            if distance.numel():
                                put('steps_to_flip_pop', float(distance.min()) / power)
                        put('static_open_pop_mean', float(share.mean()))
                        put('static_open_pop_min', float(share.min()))
                        put('static_open_pop_max', float(share.max()))
                        put('static_open_hist', share)
                        if noise is not None:
                            put('noise_pop_mean', float(noise.mean()))
                        if finite.sum() >= 3:
                            corr = _pearson(share[finite], fitness[finite])
                            if corr is not None:
                                put('fitness_corr_static', corr)
                    closed = tuple(int(i) for i in np.flatnonzero(gain[bi] <= 0))
                    if text and state['closed'].get(label) != closed:
                        state['closed'][label] = closed
                        shown = ', '.join(map(str, closed[:64])) + (' ...' if len(closed) > 64 else '')
                        write_text(trainer, f"{SECTION}/{label}/closed_groups",
                                   f"best genome {keys[bi]}: {len(closed)} of {gate.groups} groups closed by the weights"
                                   f"{': ' + shown if closed else ''}", step)

                    # measured on the rollout
                    best: dict[str, float] = {}
                    tally = gate.pop_tally() if live else None
                    if tally is not None:
                        rates, counts, mapping = tally[0].cpu().numpy(), tally[1].cpu().numpy(), tally[2]
                        kept, dyn = tally[3].cpu().numpy(), tally[4].cpu().numpy()
                        rows = np.array([mapping.get(k, -1) for k in keys])
                        seen = np.array([r >= 0 and counts[r] > 0 for r in rows])
                        if seen[bi]:
                            rate = rates[rows[bi]]
                            varies = (not gate.static) or gate.noise > 0
                            put('open_best', float(rate.mean()))
                            put('kept_energy_best', float(kept[rows[bi]]))
                            put('samples_best', float(counts[rows[bi]]))
                            put('open_rate_hist_best', rate)
                            put('always_open_best', float((rate >= 1 - EDGE).mean()))
                            put('always_closed_best', float((rate <= EDGE).mean()))
                            best = {'open': float(rate.mean()), 'kept': float(kept[rows[bi]]),
                                    'switching': float((np.abs(rate - gain[bi]) > EDGE).mean())}
                            if varies:
                                put('switching_best', best['switching'])
                                if gate.levels == 2:
                                    put('entropy_best', _entropy(rate))
                                put('dyn_abs_best', float(dyn[rows[bi]]))
                            if population:
                                pop = rates[rows[seen]].mean(-1)
                                put('open_pop_mean', float(pop.mean()))
                                put('open_pop_min', float(pop.min()))
                                put('open_pop_max', float(pop.max()))
                                put('kept_energy_pop_mean', float(kept[rows[seen]].mean()))
                                ok = finite[seen]
                                if ok.sum() >= 3:
                                    corr = _pearson(pop[ok], fitness[seen][ok])
                                    if corr is not None:
                                        put('fitness_corr_open', corr)
                                if ok.sum() >= 4:
                                    ft, op = fitness[seen][ok], pop[ok]
                                    order, half = np.argsort(op), ok.sum() // 2
                                    put('fitness_gap_closing', float(ft[order[:half]].mean() - ft[order[-half:]].mean()))
                            if history > 0:
                                rows_kept = state['rows'].setdefault(label, [])
                                rows_kept.append(rate.astype(np.float32))
                                del rows_kept[:-history]
                                if not state['image_failed']:
                                    try:
                                        trainer.tb.call('add_image', f"{SECTION}/{label}/open_rate_history",
                                                        _heatmap(rows_kept), step, dataformats='HW',
                                                        description=f"{_HINTS['open_rate_history']} **Gate:** {state['where'][label]}")
                                    except Exception as e:
                                        state['image_failed'] = True
                                        warnings.warn(f"gate_logger: pass-rate image disabled ({e!r}); install runlytics[media]")

                    if text:
                        message = _diagnosis(gate, scale, closed_total, logit_min, power, best, init_std, frozen)
                        key = (message.split(':')[0], closed_total, round(logit_min, 1), message.count('Calibration'))
                        if state['diag'].get(label) != key:
                            state['diag'][label] = key
                            write_text(trainer, f"{SECTION}/{label}/diagnosis", message, step)

        if out:
            hints = {}
            for key in out:
                label, name = key.split('/', 1)
                if name in _HINTS:
                    hints[f"{SECTION}/{key}"] = f"{_HINTS[name]} **Gate:** {state['where'][label]}"
            trainer.tb.describe(hints)
        planned = sum(len(v) for v in state['plans'].values())
        if out and planned != state['planned']:
            try:
                trainer.tb.call('add_custom_scalars', _layout(state['plans']), description=_LAYOUT_HINT)
                state['planned'] = planned
            except Exception as e:  # layout is cosmetic: never break training for it
                warnings.warn(f"gate_logger: could not write the chart layout: {e!r}")
        return {SECTION: out}

    return source
