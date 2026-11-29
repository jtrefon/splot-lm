"""Opt-in expert-first W4A32 fake quantization and scheduled QAT.

Quantization is applied only to physical routed-expert gate/up/down Linear
weights on the FP32 chunk64 SPLOT path. FP32 master parameters, optimizer state
and state_dict keys are unchanged. This is not a native INT4 kernel and does not
reduce master/optimizer storage.

The packed codec lives in :mod:`splot.qat_codec` and has no PyTorch dependency.
"""
from __future__ import annotations

import contextlib
import types
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import qat_codec
from .qat_codec import (CODE_ORDER, FORMAT, GROUP_SIZE, IDEAL_BITS_PER_WEIGHT,
                        MAGIC, POLICY, SCALE_ORDER, VERSION, validate_packed)

SELECTION = 'routed_experts'
REQUIRED_POLICY_FIELDS = frozenset({
    'enabled', 'policy', 'version', 'group_size', 'selection',
    'total_updates', 'switch_update',
})
_WRAPPED_ATTR = '_splot_qat_w4a32_wrapped'


def validate_policy(value):
    """Validate the exact opt-in QAT config, including the fixed schedule."""
    if not isinstance(value, dict):
        raise ValueError('qat must be an object')
    if set(value) != REQUIRED_POLICY_FIELDS:
        raise ValueError(f'qat fields must be exactly {sorted(REQUIRED_POLICY_FIELDS)}')
    if value['enabled'] is not True:
        raise ValueError('qat.enabled must be true; omit qat for legacy behavior')
    if value['policy'] != POLICY:
        raise ValueError(f'qat.policy must be {POLICY}')
    if type(value['version']) is not int or value['version'] != VERSION:
        raise ValueError('qat.version must be 1')
    if type(value['group_size']) is not int or value['group_size'] != GROUP_SIZE:
        raise ValueError('qat.group_size must be 64')
    if value['selection'] != SELECTION:
        raise ValueError(f'qat.selection must be {SELECTION}')
    QATSchedule(value['total_updates'], value['switch_update'])
    return dict(value)


def late_switch(total_updates):
    """Return floor(0.9 * total_updates), always leaving >=1 QAT update."""
    total = QATSchedule._positive_int(total_updates, 'total_updates')
    return (9 * total) // 10


@dataclass(frozen=True)
class QATSchedule:
    total_updates: int
    switch_update: int

    def __post_init__(self):
        total = self._positive_int(self.total_updates, 'total_updates')
        switch = self._nonnegative_int(self.switch_update, 'switch_update')
        if switch > total:
            raise ValueError('qat.switch_update must be <= total_updates')
        object.__setattr__(self, 'total_updates', total)
        object.__setattr__(self, 'switch_update', switch)

    @staticmethod
    def _positive_int(value, label):
        if type(value) is not int or value < 1:
            raise ValueError(f'qat.{label} must be a positive integer')
        return value

    @staticmethod
    def _nonnegative_int(value, label):
        if type(value) is not int or value < 0:
            raise ValueError(f'qat.{label} must be a nonnegative integer')
        return value

    @classmethod
    def from_policy(cls, policy):
        return cls(policy['total_updates'], policy['switch_update'])

    @property
    def mode(self):
        if self.switch_update == self.total_updates:
            return 'ptq'
        if self.switch_update == 0:
            return 'from_start'
        return 'late'

    @property
    def qat_updates(self):
        return self.total_updates - self.switch_update

    @property
    def first_qat_update_index(self):
        return None if self.mode == 'ptq' else self.switch_update

    def uses_qat(self, step):
        if type(step) is not int or step < 0 or step >= self.total_updates:
            raise ValueError('update index is outside the fixed schedule')
        return self.mode != 'ptq' and step >= self.switch_update

    def report(self):
        return {
            'total_updates': self.total_updates,
            'switch_update': self.switch_update,
            'first_qat_update_index': self.first_qat_update_index,
            'qat_updates': self.qat_updates,
            'mode': self.mode,
            'quantized_during_training': self.mode != 'ptq',
            'fixed_total_update_budget': True,
        }


def _check_weight(weight):
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError('W4A32 requires a 2-D weight')
    if weight.dtype != torch.float32:
        raise ValueError('W4A32 requires FP32 master weights')
    if torch.is_autocast_enabled(weight.device.type):
        raise ValueError('W4A32 requires autocast to be disabled')
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('W4A32 rejects NaN/Inf weights')


def quantize_weight(weight, *, group_size=GROUP_SIZE):
    """Return FP32 dequantized values, int8 codes and FP32 group scales.

    The scale is detached by construction; this function is a no-grad oracle.
    """
    _check_weight(weight)
    if group_size != GROUP_SIZE:
        raise ValueError('unsupported W4A32 group size')
    out_features, in_features = weight.shape
    groups = (in_features + group_size - 1) // group_size
    tail = groups * group_size - in_features
    with torch.no_grad():
        padded = F.pad(weight, (0, tail))
        grouped = padded.reshape(out_features, groups, group_size)
        max_abs = grouped.abs().amax(-1)
        zero = max_abs.eq(0)
        scale = max_abs / 7.0
        if bool(((~zero) & ((scale == 0) | ~torch.isfinite(scale))).any()):
            raise ValueError('W4A32 nonzero group has zero/nonfinite scale')
        scale = torch.where(zero, torch.ones_like(scale), scale)
        codes = torch.round(grouped / scale.unsqueeze(-1)).clamp(-7, 7).to(torch.int8)
        dequant = (codes.to(torch.float32) * scale.unsqueeze(-1)).reshape(
            out_features, groups * group_size)[:, :in_features]
    return dequant.contiguous(), codes.contiguous(), scale.contiguous()


def fake_quantize_weight(weight, *, group_size=GROUP_SIZE):
    """Identity-STE W4A32 weight used in the forward path."""
    dequant, _, _ = quantize_weight(weight, group_size=group_size)
    return weight + (dequant - weight).detach()


def pack_quantized(entries, *, group_size=GROUP_SIZE):
    """Encode named FP32 weights into the canonical W4A32 artifact."""
    if group_size != GROUP_SIZE:
        raise ValueError('unsupported W4A32 group size')

    def canonical_entries():
        for name, weight in entries:
            dequant, codes, scales = quantize_weight(weight, group_size=group_size)
            yield (name, tuple(weight.shape), codes.reshape(-1).cpu().tolist(),
                   scales.reshape(-1).cpu().tolist())

    return qat_codec.encode_packed(canonical_entries())


def unpack_packed(data):
    """Strict independent decoder; stdlib-only implementation re-exported."""
    return qat_codec.unpack_packed(data)


@dataclass
class QATState:
    policy: dict
    selected: list
    restore: list = field(default_factory=list)

    @property
    def wrapped(self):
        return bool(self.restore)

    def inventory(self):
        return {
            'policy': self.policy,
            'tensor_count': len(self.selected),
            'parameter_numel': sum(item['numel'] for item in self.selected),
            'tensors': [{'name': item['name'], 'shape': list(item['shape']),
                         'numel': item['numel']} for item in sorted(
                             self.selected, key=lambda item: item['name'])],
        }

    def selected_weights(self):
        return [(item['name'], item['module'].weight) for item in
                sorted(self.selected, key=lambda item: item['name'])]

    def wrap(self):
        """Atomically install the fake-quant forward wrappers.

        The full inventory was validated by :func:`select_expert_qat` before
        this method is called. Reapplying an already wrapped state is rejected;
        any exception during installation restores every prior forward.
        """
        if self.restore:
            raise ValueError('QAT is already applied')
        if any(getattr(item['module'], _WRAPPED_ATTR, False) for item in self.selected):
            raise ValueError('QAT module is already wrapped')
        restore = []
        try:
            for item in self.selected:
                module = item['module']
                restore.append((module, module.forward))
                module.forward = types.MethodType(_wrapped_forward, module)
                setattr(module, _WRAPPED_ATTR, True)
        except BaseException:
            for module, original in reversed(restore):
                module.forward = original
                if hasattr(module, _WRAPPED_ATTR):
                    delattr(module, _WRAPPED_ATTR)
            raise
        self.restore = restore
        return self

    def remove(self):
        """Restore all original forwards; safe to call more than once."""
        for module, original in self.restore:
            module.forward = original
            if hasattr(module, _WRAPPED_ATTR):
                delattr(module, _WRAPPED_ATTR)
        self.restore = []
        return self

    def pack(self):
        return pack_quantized(self.selected_weights())

    def report(self, total_parameters, *, packed=None, include_packed=True):
        inventory = self.inventory()
        if packed is None and include_packed:
            packed = self.pack()
        metadata = packed[1] if packed is not None else None
        selected_numel = inventory['parameter_numel']
        if type(total_parameters) is not int or total_parameters < selected_numel:
            raise ValueError('total parameter count is smaller than selected inventory')
        unselected_numel = total_parameters - selected_numel
        selected_ideal = metadata['ideal_selected_bytes'] if metadata is not None else \
            int((selected_numel * IDEAL_BITS_PER_WEIGHT + 7) // 8)
        selected_packed = metadata['total_bytes'] if metadata is not None else None
        unselected_fp32 = unselected_numel * 4
        mixed = selected_packed + unselected_fp32 if selected_packed is not None else None
        whole_ideal = int((total_parameters * IDEAL_BITS_PER_WEIGHT + 7) // 8)
        return {
            'policy': self.policy,
            'schedule': QATSchedule.from_policy(self.policy).report(),
            'inventory': inventory,
            'packed': metadata,
            'selected_fraction': selected_numel / max(1, total_parameters),
            'selected_parameter_numel': selected_numel,
            'selected_ideal_bytes': selected_ideal,
            'selected_packed_bytes': selected_packed,
            'unselected_parameter_numel': unselected_numel,
            'unselected_fp32_bytes': unselected_fp32,
            'mixed_theoretical_weight_bytes': mixed,
            'whole_model_parameter_numel': total_parameters,
            'whole_model_ideal_bytes_if_all_w4a32': whole_ideal,
            'artifact_bytes_private': selected_packed,
            'theoretical_only': True,
            'note': ('Fake quantization only; mixed bytes are a theoretical weight '
                     'payload (selected packed + unselected FP32), not deployed or '
                     'runtime memory. No native INT4, throughput or learning claim.'),
        }

    def deployed_weights(self, payload):
        """Decode a packed artifact and verify it matches this selected inventory."""
        if self.wrapped:
            raise ValueError('remove QAT wrappers before deployed evaluation')
        decoded = qat_codec.unpack_packed(payload)
        expected = {item['name']: tuple(item['shape']) for item in self.selected}
        observed = set(decoded['tensors'])
        if observed != set(expected):
            raise ValueError('packed tensor inventory does not match QAT selection')
        weights = {}
        for name, row in decoded['tensors'].items():
            if tuple(row['shape']) != expected[name]:
                raise ValueError(f'packed tensor shape mismatch: {name}')
            weights[name] = torch.tensor(row['dequant'], dtype=torch.float32).reshape(
                row['shape'])
        return weights


def _wrapped_forward(module, x):
    return F.linear(x, fake_quantize_weight(module.weight), module.bias)


def _selection(model, policy):
    if getattr(getattr(model, 'config', None), 'gdn_algorithm', None) != 'chunk64':
        raise ValueError('QAT requires the FP32 chunk64 SPLOT configuration')
    core = getattr(model, 'core', None)
    if core is None or not len(core):
        raise ValueError('QAT requires a SPLOT core with routed experts')
    selected = []
    seen_modules = set()
    seen_weights = set()
    seen_names = set()
    for block_index, block in enumerate(core):
        moe = getattr(block, 'moe', None)
        if moe is None or not hasattr(moe, 'experts'):
            raise ValueError(f'missing routed expert pool at core block {block_index}')
        experts = moe.experts
        if not len(experts):
            raise ValueError(f'empty routed expert pool at core block {block_index}')
        for expert_index, expert in enumerate(experts):
            for attribute in ('gate', 'up', 'down'):
                linear = getattr(expert, attribute, None)
                if not isinstance(linear, nn.Linear):
                    raise ValueError(
                        f'missing routed expert linear: {block_index}/{expert_index}/{attribute}')
                if getattr(linear, _WRAPPED_ATTR, False):
                    raise ValueError('QAT module is already wrapped')
                _check_weight(linear.weight)
                name = f'core.{block_index}.moe.experts.{expert_index}.{attribute}'
                if name in seen_names:
                    raise ValueError(f'duplicate routed expert name: {name}')
                if id(linear) in seen_modules:
                    raise ValueError(f'duplicate routed expert module alias: {name}')
                if id(linear.weight) in seen_weights:
                    raise ValueError(f'duplicate routed expert weight alias: {name}')
                seen_names.add(name)
                seen_modules.add(id(linear))
                seen_weights.add(id(linear.weight))
                selected.append({'name': name, 'module': linear,
                                 'shape': tuple(linear.weight.shape),
                                 'numel': linear.weight.numel()})
    if not selected:
        raise ValueError('no routed expert linears selected for QAT')
    return selected


def select_expert_qat(model, policy):
    """Validate and select the full physical inventory without mutation."""
    policy = validate_policy(policy)
    return QATState(policy=policy, selected=_selection(model, policy))


def apply_expert_qat(model, policy):
    """Validate the whole inventory, then atomically wrap it exactly once."""
    state = select_expert_qat(model, policy)
    return state.wrap()


class QATController:
    """Schedule-aware wrapper controller used by the training harness."""

    def __init__(self, model, policy):
        self.policy = validate_policy(policy)
        self.schedule = QATSchedule.from_policy(self.policy)
        self.state = select_expert_qat(model, self.policy)

    def prepare_step(self, step):
        active = self.schedule.uses_qat(step)
        if active and not self.state.wrapped:
            self.state.wrap()
        elif not active and self.state.wrapped:
            self.state.remove()
        return active

    def finish(self):
        self.state.remove()
        return self

    def pack(self):
        return self.state.pack()

    def report(self, total_parameters, *, packed=None, include_packed=True):
        return self.state.report(total_parameters, packed=packed,
                                 include_packed=include_packed)


@contextlib.contextmanager
def deployed_state(model, state, payload):
    """Temporarily install independently decoded packed weights and restore masters."""
    weights = state.deployed_weights(payload)
    modules = dict(model.named_modules())
    saved = {}
    try:
        for name, tensor in weights.items():
            module = modules.get(name)
            if module is None or not isinstance(module, nn.Linear):
                raise ValueError(f'packed tensor has no matching linear module: {name}')
            if tuple(module.weight.shape) != tuple(tensor.shape):
                raise ValueError(f'packed tensor shape mismatch at module: {name}')
            with torch.no_grad():
                saved[name] = module.weight.detach().clone()
                module.weight.copy_(tensor)
        yield
    finally:
        for name, tensor in saved.items():
            with torch.no_grad():
                modules[name].weight.copy_(tensor)
