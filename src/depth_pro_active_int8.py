"""Engine-bound storage of the exact active QNNPACK weights; no re-quantization."""
from pathlib import Path
import importlib
import platform
import sys
import time
import types

from .depth_pro_compact_checkpoint import IMAGE_BLOCKS_KEPT, apply_compact_image_layout

FORMAT = 'apple_depth_pro_fast_cut_active_qnnpack_int8_v1'
PARENT_SHA256 = '4085fc21f8d1899fbe6826f0e27492a4f2be43e71bc9136e4aa45216a11381ba'


def expected_linear_names():
    names = {f'encoder.patch_encoder.blocks.{i}.{part}' for i in range(24)
             for part in ('attn.qkv','attn.proj','mlp.fc1','mlp.fc2')}
    names.update(f'encoder.image_encoder.blocks.{i}.mlp.fc1' for i in IMAGE_BLOCKS_KEPT)
    return names


def validate_payload(payload, *, check_host=True):
    import torch
    if not isinstance(payload,dict):raise ValueError('Prepared checkpoint payload must be a dictionary')
    if payload.get('format') != FORMAT or payload.get('parent_active_fp16_sha256') != PARENT_SHA256:
        raise ValueError('Unsupported prepared-INT8 checkpoint/source')
    if payload.get('image_encoder_blocks_kept') != list(IMAGE_BLOCKS_KEPT) or payload.get('patch_encoder_blocks') != 24:
        raise ValueError('Prepared checkpoint execution layout mismatch')
    if set(payload.get('quantized_linears', {})) != expected_linear_names():
        raise ValueError('Prepared checkpoint must contain exactly the 100 active INT8 layers')
    if payload.get('quantized_engine') != 'qnnpack' or payload.get('torch_version') != str(torch.__version__):
        raise ValueError('Use the exported QNNPACK/Torch version; no engine or precision fallback')
    if payload.get('timm_version') != str(importlib.import_module('timm').__version__):
        raise ValueError('Use the tested timm version')
    if check_host and platform.machine().lower() not in ('aarch64','arm64'):
        raise ValueError('Prepared QNNPACK checkpoint targets ARM64; use active FP16 on other hosts')
    for name, entry in payload['quantized_linears'].items():
        weight, scales, zeros, bias = (entry[k] for k in ('int_repr','scales','zero_points','bias'))
        shape = (entry['out_features'], entry['in_features'])
        if weight.dtype != torch.int8 or tuple(weight.shape) != shape or weight.device.type != 'cpu':
            raise ValueError('Invalid INT8 weight: '+name)
        if entry['version'] != 4 or entry['axis'] != 0 or entry['qscheme'] != 'torch.per_channel_affine':
            raise ValueError('Unsupported quantized tensor representation')
        if scales.dtype != torch.float64 or zeros.dtype != torch.int64 or tuple(scales.shape) != (shape[0],) or zeros.shape != scales.shape:
            raise ValueError('Invalid per-channel quantization parameters')
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError('Invalid quantization scales')
        if bias.dtype != torch.float32 or tuple(bias.shape) != (shape[0],):
            raise ValueError('Invalid INT8 bias')
        if entry['chunk_rows'] != (64 if name.endswith('.mlp.fc2') else 0):
            raise ValueError('Activation chunk policy changed')
    if not isinstance(payload.get('parameters'), dict) or not isinstance(payload.get('buffers'), dict):
        raise ValueError('Missing floating tensor inventory')


def attach_chunk64(module, runner):
    """Same 64-row boundaries and outer-pool behavior as the verified core."""
    import torch
    from torch.ao.nn.quantized.dynamic import Linear
    def forward(this, x):
        flat = x.reshape(-1, x.shape[-1])
        this._dynamic_kernel_invocations_last_call = max(1, (len(flat)+63)//64)
        if len(flat) <= 64:
            return Linear.forward(this, x)
        output = x.new_empty((len(flat), this.out_features))
        starts = list(range(0, len(flat), 64))
        pool = runner.f_chunk_pool_executor()
        if pool is None:
            for start in starts:
                output[start:start+64].copy_(Linear.forward(this, flat[start:start+64]))
        else:
            def work(group):
                with torch.inference_mode():
                    for start in group:
                        output[start:start+64].copy_(Linear.forward(this, flat[start:start+64]))
            n = runner.f_opts['chunk_pool']
            groups = [starts[k::n] for k in range(n) if starts[k::n]]
            old_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                for future in [pool.submit(work,g) for g in groups[1:]] + [pool.submit(work,groups[0])]:
                    future.result()
            finally:
                torch.set_num_threads(old_threads)
        return output.reshape(*x.shape[:-1], module.out_features)
    module.forward = types.MethodType(forward, module)


def export_active_int8(runner, output):
    import torch
    from torch.ao.nn.quantized.dynamic import Linear
    from .depth_pro_prequantized_cpu import model_fingerprint
    output = Path(output)
    if output.exists() or platform.machine().lower() not in ('aarch64','arm64'):
        raise ValueError('Use a new output on ARM64')
    if torch.backends.quantized.engine != 'qnnpack' or runner.int8_fc2_chunk_rows != 64:
        raise ValueError('Verified QNNPACK/chunk64 runner required')
    floats, buffers = {}, {}
    for items, destination in ((runner.model.named_parameters(),floats),(runner.model.named_buffers(),buffers)):
        for name, tensor in items:
            value = tensor.detach().cpu()
            if value.is_floating_point():
                half = value.half()
                if not torch.equal(half.float().contiguous().reshape(-1).view(torch.uint8),
                                   value.float().contiguous().reshape(-1).view(torch.uint8)):
                    raise ValueError('Floating master cannot be stored losslessly as FP16: '+name)
                value = half
            destination[name] = value
    layers = {}
    for name, module in runner.model.named_modules():
        if isinstance(module, Linear):
            weight = module.weight()
            layers[name] = {'int_repr': weight.int_repr(), 'scales': weight.q_per_channel_scales(),
                            'zero_points': weight.q_per_channel_zero_points(), 'axis': weight.q_per_channel_axis(),
                            'qscheme': str(weight.qscheme()), 'bias': module.bias().detach(),
                            'in_features': module.in_features, 'out_features': module.out_features,
                            'version': module.version, 'chunk_rows': 64 if name.endswith('.mlp.fc2') else 0}
    payload = {'format':FORMAT,'torch_version':str(torch.__version__),
               'timm_version':str(importlib.import_module('timm').__version__),
               'quantized_engine':'qnnpack','parent_active_fp16_sha256':PARENT_SHA256,
               'image_encoder_blocks_kept':list(IMAGE_BLOCKS_KEPT),'patch_encoder_blocks':24,
               'parameters':floats,'buffers':buffers,'quantized_linears':layers,
               'model_fingerprint':model_fingerprint(runner.model),
               'quantization_info':runner.quantization_info,
               'original_parameter_count':runner.original_parameter_count,
               'omitted_fov_tensor_elements':runner.omitted_fov_tensor_elements,
               'parent_checkpoint_required_at_inference':False,'new_quantization_policy':False}
    validate_payload(payload)
    torch.save(payload, output)
    return {'format':FORMAT,'bytes':output.stat().st_size,'model_fingerprint':payload['model_fingerprint'],
            'quantized_layers':len(layers),'parent_checkpoint_required_at_inference':False}


def load_prepared_int8(this, torch_module, *, research_portable_x86=False):
    import torch
    from dataclasses import replace
    from torch.ao.nn.quantized.dynamic import Linear
    from .depth_pro_prequantized_cpu import model_fingerprint, _assign
    import google_colab_v3 as core
    payload = torch.load(str(this.checkpoint), map_location='cpu', mmap=True, weights_only=True)
    validate_payload(payload, check_host=not research_portable_x86)
    if research_portable_x86:
        if platform.machine().lower() not in ('amd64','x86_64') or 'x86' not in torch.backends.quantized.supported_engines:
            raise ValueError('Explicit portable research staging requires x86 CPU support')
        # Packing only: exact exported INT8 values are fingerprinted below.
        # The portable runner replaces these modules before real inference.
        torch.backends.quantized.engine = 'x86'
    else:
        torch.backends.quantized.engine = 'qnnpack'
    sys.path.insert(0, str(Path(this.depth_pro_repo)/'src'))
    package = importlib.import_module('depth_pro')
    factory = importlib.import_module('depth_pro.depth_pro')
    config = replace(factory.DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None, use_fov_head=False)
    with torch.device('meta'):
        model, _ = package.create_model_and_transforms(config=config, device=torch.device('meta'), precision=torch.float32)
    apply_compact_image_layout(model)
    for name, entry in payload['quantized_linears'].items():
        original = model.get_submodule(name)
        if not isinstance(original,torch.nn.Linear) or original.in_features != entry['in_features'] or original.out_features != entry['out_features']:
            raise ValueError('Prepared linear architecture mismatch: '+name)
        weight = torch._make_per_channel_quantized_tensor(entry['int_repr'],entry['scales'],entry['zero_points'],entry['axis'])
        module = Linear(entry['in_features'],entry['out_features'],bias_=True,dtype=torch.qint8)
        module.set_weight_bias(weight,entry['bias']); module.version=entry['version']
        if entry['chunk_rows']:
            attach_chunk64(module,this)
        parent,key=name.rsplit('.',1);setattr(model.get_submodule(parent),key,module)
    if set(dict(model.named_parameters())) != set(payload['parameters']) or set(dict(model.named_buffers())) != set(payload['buffers']):
        raise ValueError('Prepared floating/buffer inventory mismatch')
    for items,values,buffer in ((list(model.named_parameters()),payload['parameters'],False),
                               (list(model.named_buffers()),payload['buffers'],True)):
        for name,template in items:
            value=values[name]
            if value.shape != template.shape or value.device.type!='cpu' or value.is_meta:
                raise ValueError('Prepared tensor shape/device mismatch: '+name)
            if value.is_floating_point() and value.dtype != torch.float16:
                raise ValueError('Expected lossless FP16 master storage')
            _assign(model,name,value,buffer)
    model=model.float().eval().to(memory_format=torch.channels_last)
    for module in model.modules():
        if hasattr(module,'fused_attn'):module.fused_attn=this.attention=='sdpa'
    if any(t.is_meta for t in (*model.parameters(),*model.buffers())):
        raise ValueError('Prepared model contains uninitialized tensors')
    actual=model_fingerprint(model)
    if actual != payload['model_fingerprint']:
        raise ValueError('Prepared model values/quantization differ from exported model')
    this.model=model;this.lossless_half_storage=False
    this._batch_all_depth_pro_patches(torch)
    core.install_tiled_convolutions(model,this.conv_tile)
    this._release_consumed_decoder_features(torch)
    model._f_roi_global=bool(this.f_opts.get('roi_global'))
    this.original_parameter_count=payload['original_parameter_count']
    this.omitted_fov_tensor_elements=payload['omitted_fov_tensor_elements']
    this.quantization_info=dict(payload['quantization_info'])
    this.quantization_info['export_conversion_seconds']=this.quantization_info.pop('conversion_seconds',None)
    this.quantization_info['conversion_seconds']=0.
    this.compact_checkpoint_metadata={'format':FORMAT,'parent_active_fp16_sha256':PARENT_SHA256,
                                     'parent_checkpoint_required_at_inference':False}
    this.prequantized_manifest={'format':FORMAT,'model_fingerprint_expected':payload['model_fingerprint'],
                               'model_fingerprint_actual':actual,'weights_bitwise_verified':True,
                               'runtime_weight_quantization_performed':False,'activation_quantization':'same dynamic policy'}
    with torch.inference_mode():
        op=model.encoder.patch_encoder.blocks[0].mlp.fc1
        y=op(torch.linspace(-1,1,op.in_features).reshape(1,1,op.in_features))
        if not torch.isfinite(y).all():raise ValueError('Prepared INT8 operator probe failed')
