"""Opt-in FP32 OpenVINO patch encoder, all 24 blocks and all 577 tokens.

Only the execution backend changes. No pooling, RGB resizing, quantization,
student weights or numerical/bitwise equivalence claims are introduced.
Spatial patch omissions still use the existing independent support certificate.
"""
from pathlib import Path
import sys
import threading
import time
import types

from .depth_pro_openvino_stages import CpuStage


class FullTokenPatchRuntime:
    def __init__(self, model, prefix, suffix, metadata):
        self.model = model
        self.patch = model.encoder.patch_encoder
        self.original = self.patch.forward
        self.prefix, self.suffix = prefix, suffix
        self.metadata = metadata
        self.enabled = False
        self.lock = threading.Lock()

    def enable(self, enabled):
        self.enabled = bool(enabled)

    def forward(self, patches):
        import torch
        patch = self.patch
        if not self.enabled:
            return self.original(patches)
        if (torch.is_grad_enabled() or patch.training or patches.device.type != 'cpu'
                or patches.dtype != torch.float32):
            raise RuntimeError('Full-token backend requires CPU FP32 eval/inference mode')
        if (getattr(patch, '_fine_token_budget_configured', False) or
                getattr(patch, '_fine_token_budget', None) is not None):
            raise RuntimeError('Full-token backend must not use token pooling or resize')
        ids = list(getattr(patch, '_sparse_patch_indices', []) or [])
        if (patches.shape[0] != 35 or len(set(ids)) != len(ids) or 34 not in ids
                or any(type(i) is not int or not 0 <= i < 35 for i in ids)):
            raise ValueError('Certified single-image sparse patch indices required')
        if not self.lock.acquire(False):
            raise RuntimeError('Concurrent full-token patch inference')
        try:
            tokens = patch.norm_pre(patch.patch_drop(patch._pos_embed(patch.patch_embed(patches[ids]))))
            if tokens.shape[1] != 577:
                raise RuntimeError('Full-token path requires 577 tokens per selected patch')
            hook0, hook1 = self.prefix(tokens)
            output = patch.norm(self.suffix(hook1)[0])
            def expand(value):
                full = value.new_zeros((35, *value.shape[1:]))
                full[ids] = value
                return full
            self.model.encoder.backbone_highres_hook0 = expand(hook0)
            self.model.encoder.backbone_highres_hook1 = expand(hook1)
            patch._full_token_backend_last_stats = {
                'patch_cpu_backend': 'OpenVINO_full_tokens_grouped_stages_fp32',
                'selected_patch_indices': ids, 'tokens_per_selected_patch': 577,
                'all_24_blocks_retained': True, 'token_pooling': False,
                'patch_rgb_px': 384, 'checkpoint_weights_unchanged': True,
                'approximate_neural_architecture': False,
                'numerically_bitwise_equivalent_to_torch': False,
                'early_hooks_full_resolution': True,
            }
            return expand(output)
        finally:
            self.lock.release()

    def install(self):
        if getattr(self.patch, '_openvino_full_token_configured', False):
            raise ValueError('Full-token runtime is already installed')
        runtime = self
        def forward(this, patches):
            return runtime.forward(patches)
        self.patch.forward = types.MethodType(forward, self.patch)
        self.patch._openvino_full_token_configured = True

    def close(self):
        if self.lock.locked():
            raise RuntimeError('Cannot close active full-token patch inference')
        self.patch.forward = self.original
        self.patch._openvino_full_token_configured = False
        self.enabled = False


def configure_openvino_full_tokens(model, runtime_dir, threads=4):
    import torch
    patch = model.encoder.patch_encoder
    if (threads < 1 or model.training or len(patch.blocks) != 24
            or not getattr(patch, '_cpu_sparse_landmarks', False)
            or not getattr(model, '_local_decoder_configured', False)
            or getattr(patch, '_fine_token_budget_configured', False)
            or getattr(patch, '_openvino_full_token_configured', False)
            or getattr(model.encoder, '_compact_enabled', False)
            or list(model.encoder.hook_block_ids[:2]) != [5, 11]
            or any(getattr(b, '_cpu_buffer_reuse_configured', False) for b in patch.blocks)):
        raise ValueError('Unmodified certified full-token 24-block CPU path required')
    sys.path.insert(0, str(Path(runtime_dir).resolve()))
    sys.modules['openvino_telemetry'] = None
    import openvino as ov
    core = ov.Core()
    supported = {str(p) for p in core.get_property('CPU', 'SUPPORTED_PROPERTIES')}
    required = {'INFERENCE_PRECISION_HINT', 'INFERENCE_NUM_THREADS', 'NUM_STREAMS',
                'DYNAMIC_QUANTIZATION_GROUP_SIZE'}
    if not required.issubset(supported):
        raise RuntimeError('Explicit FP32 controls unavailable')
    config = {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': 1, 'INFERENCE_NUM_THREADS': threads,
              'INFERENCE_PRECISION_HINT': 'f32', 'DYNAMIC_QUANTIZATION_GROUP_SIZE': 0}
    if 'ENABLE_HYPER_THREADING' in supported:
        config['ENABLE_HYPER_THREADING'] = True
    if 'ENABLE_CPU_PINNING' in supported:
        config['ENABLE_CPU_PINNING'] = False
    class StageExport(torch.nn.Module):
        def __init__(self, blocks, prefix):
            super().__init__()
            self.blocks = torch.nn.ModuleList(blocks)
            self.prefix = prefix
        def forward(self, x):
            first = x
            for index, block in enumerate(self.blocks):
                x = block(x, attn_mask=None, is_causal=False)
                if index == 5:
                    first = x
            return (first, x) if self.prefix else x
    metadata = {
        'backend': 'OpenVINO_full_tokens_grouped_stages', 'version': ov.__version__, 'device': 'CPU',
        'cpu_name': str(core.get_property('CPU', 'FULL_DEVICE_NAME')),
        'requested_config': config, 'stages': [], 'precision': 'float32',
        'checkpoint_weights_changed': False, 'tokens_per_selected_patch': 577,
        'all_24_blocks_retained': True, 'token_pooling': False, 'patch_rgb_px': 384,
        'conversion_telemetry_disabled_for_process': True, 'numerically_bitwise_equivalent': False,
    }
    stages = []
    started = time.perf_counter()
    for prefix in (True, False):
        stage_started = time.perf_counter()
        blocks = patch.blocks[:12] if prefix else patch.blocks[12:]
        wrapper = StageExport(blocks, prefix).eval()
        count = 2 if prefix else 1
        shape = ov.PartialShape([ov.Dimension(1, 35), 577, 1024])
        with torch.inference_mode():
            converted = ov.convert_model(wrapper, example_input=torch.zeros(1, 577, 1024),
                                         input=[shape], share_weights=True)
        compiled = core.compile_model(converted, 'CPU', config)
        if str(compiled.get_property('INFERENCE_PRECISION_HINT')) not in ('f32', "<Type: 'float32'>"):
            raise RuntimeError('CPU stage did not report FP32')
        request = compiled.create_infer_request()
        port = compiled.input(0)
        def invoke(array, request=request, port=port, compiled=compiled, count=count):
            request.infer({port: array}, share_inputs=True)
            return [request.get_output_tensor(index).data for index in range(count)]
        stages.append(CpuStage(invoke, count))
        metadata['stages'].append({
            'name': 'prefix' if prefix else 'suffix', 'blocks': 12, 'outputs': count,
            'tokens_per_patch': 577, 'compile_seconds': time.perf_counter() - stage_started,
            'effective_config': {key: str(compiled.get_property(key)) for key in config},
        })
        print('CPU full-token', metadata['stages'][-1]['name'], 'compiled', flush=True)
    metadata['conversion_and_compile_seconds'] = time.perf_counter() - started
    runtime = FullTokenPatchRuntime(model, *stages, metadata)
    runtime.install()
    return runtime
