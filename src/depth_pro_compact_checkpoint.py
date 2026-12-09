"""Lossless storage format for the already-selected fast-cut execution graph."""
from collections import OrderedDict
from collections.abc import Mapping
import re

FORMAT = 'apple_depth_pro_fast_cut_active_fp16_v1'
SOURCE_SHA256 = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'
SOURCE_BYTES = 1904446787
IMAGE_BLOCKS_KEPT = (0, 1, 22, 23)
IMAGE_BLOCKS_OMITTED = tuple(range(2, 22))
ARCHITECTURE = {
    'model': 'Apple Depth Pro', 'fov_enabled': False,
    'patch_encoder_blocks': list(range(24)),
    'image_encoder_blocks_kept': list(IMAGE_BLOCKS_KEPT),
    'image_encoder_blocks_omitted': list(IMAGE_BLOCKS_OMITTED),
    'additional_active_pruning': False, 'weight_conversion': False,
}


def omitted_component(name):
    if name.startswith('fov.'):
        return 'fov_disabled'
    match = re.match(r'^encoder\.image_encoder\.blocks\.(\d+)\.', name)
    if match and int(match.group(1)) in IMAGE_BLOCKS_OMITTED:
        return 'image_blocks_already_skipped'
    return None


def block_indices(state, encoder):
    pattern = re.compile(r'^encoder\.' + re.escape(encoder) + r'\.blocks\.(\d+)\.')
    return {int(match.group(1)) for key in state if (match := pattern.match(key))}


def select_active_state(state):
    import torch
    if not isinstance(state, Mapping) or not state:
        raise ValueError('A nonempty official tensor state dictionary is required')
    if any(not isinstance(k, str) or not torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Only named tensors are accepted')
    if block_indices(state, 'image_encoder') != set(range(24)) or block_indices(state, 'patch_encoder') != set(range(24)):
        raise ValueError('Expected both complete 24-block encoders before compact export')
    counts = {name: {'keys': 0, 'elements': 0, 'bytes': 0} for name in (
        'fov_disabled', 'image_blocks_already_skipped', 'retained_active_parameters')}
    active = OrderedDict()
    for name, value in state.items():
        if value.device.type != 'cpu' or value.is_meta or (value.is_floating_point() and value.dtype != torch.float16):
            raise ValueError('Original CPU FP16 tensor values must be retained without conversion')
        omitted = omitted_component(name)
        group = counts[omitted or 'retained_active_parameters']
        group['keys'] += 1
        group['elements'] += value.numel()
        group['bytes'] += value.numel() * value.element_size()
        if omitted is None:
            active[name] = value
    if any(counts[key]['keys'] == 0 for key in counts):
        raise ValueError('Missing expected source components')
    return active, counts


def validate_compact_payload(payload):
    import torch
    if not isinstance(payload, Mapping) or payload.get('format') != FORMAT:
        raise ValueError('A versioned active-FP16 compact checkpoint is required')
    if payload.get('source_checkpoint_sha256') != SOURCE_SHA256 or payload.get('source_checkpoint_bytes') != SOURCE_BYTES:
        raise ValueError('Compact checkpoint does not match the verified source checkpoint family')
    if payload.get('architecture') != ARCHITECTURE:
        raise ValueError('Compact execution layout mismatch')
    state = payload.get('state_dict')
    if not isinstance(state, Mapping) or not state:
        raise ValueError('Compact tensor state dictionary is missing')
    if any(not isinstance(k, str) or not torch.is_tensor(v) for k, v in state.items()):
        raise ValueError('Invalid compact tensor entry')
    if any(omitted_component(key) is not None for key in state):
        raise ValueError('Compact checkpoint still contains inactive branches')
    if block_indices(state, 'image_encoder') != set(IMAGE_BLOCKS_KEPT) or block_indices(state, 'patch_encoder') != set(range(24)):
        raise ValueError('Compact encoder blocks are incomplete or unexpected')
    if any(v.is_meta or v.device.type != 'cpu' or (v.is_floating_point() and v.dtype != torch.float16) for v in state.values()):
        raise ValueError('Compact checkpoint must preserve CPU FP16 values')
    counts = payload.get('component_counts')
    if not isinstance(counts, Mapping) or not counts.get('fov_disabled', {}).get('elements', 0):
        raise ValueError('Compact omission audit is missing')
    actual = {'keys': len(state), 'elements': sum(v.numel() for v in state.values()),
              'bytes': sum(v.numel() * v.element_size() for v in state.values())}
    if actual != counts.get('retained_active_parameters'):
        raise ValueError('Compact tensor count or storage audit mismatch')
    metadata = {'format': FORMAT, 'source_checkpoint_sha256': SOURCE_SHA256,
                'component_counts': counts, 'active_tensor_values_preserved': True,
                'omitted_fov_tensor_elements': counts['fov_disabled']['elements'],
                'image_encoder_blocks_kept': list(IMAGE_BLOCKS_KEPT),
                'additional_active_pruning': False}
    # The model loader additionally uses strict=True, assign=True to reject any
    # missing/extra tensor or shape mismatch against the actual architecture.
    return state, metadata


def apply_compact_image_layout(model):
    import torch
    if hasattr(model, 'fov') or len(model.encoder.patch_encoder.blocks) != 24 or len(model.encoder.image_encoder.blocks) != 24:
        raise ValueError('Expected no-FOV Depth Pro architecture with original block indices')
    for index in IMAGE_BLOCKS_OMITTED:
        model.encoder.image_encoder.blocks[index] = torch.nn.Identity()
