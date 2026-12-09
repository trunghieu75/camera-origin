"""Standalone prequantized Depth Pro CPU checkpoint; no teacher at inference.

Only model construction/loading changes. The existing two-view query evaluator,
focal lock, global scale and free-height Kabsch are reused verbatim.
"""
from pathlib import Path
import hashlib
import importlib
import math
import sys
import time
import types

import torch

from .depth_pro_team_full import TeamFullPipelineRuntime
from .team_depth_pro_origin import TeamDepthProOriginRuntime
from .hybrid_locked_pipeline import HybridLockedPipeline

FORMAT = 'apple_depth_pro_prequantized_cpu_v1'


def _tensor_hash(value):
    value=value.detach().cpu().contiguous()
    h=hashlib.sha256()
    h.update(str((tuple(value.shape),str(value.dtype))).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def model_fingerprint(model):
    from torch.ao.nn.quantized.dynamic import Linear
    h=hashlib.sha256()
    for prefix,iterator in [('parameter',model.named_parameters()),('buffer',model.named_buffers())]:
        for name,t in iterator:
            h.update((prefix+name+str(tuple(t.stride()))+_tensor_hash(t)).encode())
    for name,module in model.named_modules():
        if isinstance(module,Linear):
            w=module.weight()
            h.update((name+str((module.in_features,module.out_features,module.version,w.qscheme(),w.q_per_channel_axis()))).encode())
            for t in (w.int_repr(),w.q_per_channel_scales(),w.q_per_channel_zero_points(),module.bias()):
                h.update(_tensor_hash(t).encode())
    return h.hexdigest()


def export_prequantized(runner,path,parent_sha256):
    """Store exact INT8 values and losslessly compressed FP16 master tensors."""
    from torch.ao.nn.quantized.dynamic import Linear
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if not runner.lossless_half_storage or runner.int8_fc2_chunk_rows!=64 or runner.patch_batch!=8:
        raise ValueError('Verified half-master/fast-fc2/chunk64/batch8 source required')
    model=runner.model
    floats={};buffers={}
    for kind,items,dest in [('parameter',model.named_parameters(),floats),('buffer',model.named_buffers(),buffers)]:
        for name,value in items:
            tensor=value.detach().cpu()
            if tensor.is_floating_point():
                half=tensor.half()
                if not torch.equal(half.to(tensor.dtype),tensor):
                    raise ValueError('Tensor is not a lossless half master: '+name)
                tensor=half
            dest[name]=tensor
    layers={}
    for name,module in model.named_modules():
        if isinstance(module,Linear):
            if module._packed_params.dtype!=torch.qint8 or module.version!=4:
                raise ValueError('Expected exact dynamic INT8 version4')
            layers[name]={'weight':module.weight(),'bias':module.bias().detach(),
                'in_features':module.in_features,'out_features':module.out_features,'version':module.version,
                'chunk_rows':64 if name.endswith('.mlp.fc2') else 0}
    if len(layers)!=120:raise ValueError('The full fast-fc2 policy must contain120 INT8 projections')
    fingerprint=model_fingerprint(model)
    payload={'format':FORMAT,'torch_version':str(torch.__version__),
        'timm_version':str(importlib.import_module('timm').__version__),
        'quantized_engine':str(torch.backends.quantized.engine),'parent_checkpoint_sha256':str(parent_sha256),
        'parameters':floats,'buffers':buffers,'quantized_linears':layers,
        'model_fingerprint':fingerprint,'lossless_half_storage':True,'canonical_size':1536,
        'patch_batch':8,'patch_execution':'selected','fc2_chunk_rows':64,
        'original_parameter_count':int(runner.original_parameter_count),
        'omitted_fov_tensor_elements':int(runner.omitted_fov_tensor_elements),
        'quantization_info':runner.quantization_info,
        'parent_checkpoint_required_at_inference':False,'source':'Apple Depth Pro; same trained values/quantization policy; no pruning'}
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,path)
    return {'path':str(path.resolve()),'bytes':path.stat().st_size,'model_fingerprint':fingerprint,
            'quantized_linears':len(layers),'parent_checkpoint_required_at_inference':False,
            'lossless_fp16_master_values':True,'quantization_repeated_at_inference':False}


def _chunk64(module,x):
    from torch.ao.nn.quantized.dynamic import Linear
    flat=x.reshape(-1,x.shape[-1])
    module._dynamic_kernel_invocations_last_call=max(1,(len(flat)+63)//64)
    if len(flat)<=64:return Linear.forward(module,x)
    output=x.new_empty((len(flat),module.out_features))
    for start in range(0,len(flat),64):
        output[start:start+64].copy_(Linear.forward(module,flat[start:start+64]))
    return output.reshape(*x.shape[:-1],module.out_features)


def _assign(module,path,value,buffer=False):
    parent,name=path.rsplit('.',1) if '.' in path else ('',path)
    owner=module.get_submodule(parent) if parent else module
    if buffer:owner._buffers[name]=value
    else:owner._parameters[name]=torch.nn.Parameter(value,requires_grad=False)


def _load_prequantized(this,torch_module):
    from dataclasses import replace
    from torch.ao.nn.quantized.dynamic import Linear
    import google_colab_v3 as core
    payload=torch.load(str(this.checkpoint),map_location='cpu',mmap=True,weights_only=True)
    if payload.get('format')!=FORMAT:raise ValueError('Not a supported prequantized checkpoint')
    if (payload['torch_version']!=str(torch.__version__)
            or payload['timm_version']!=str(importlib.import_module('timm').__version__)):
        raise ValueError('Use the tested Torch/timm versions; no silent runtime conversion')
    engine=payload['quantized_engine']
    if engine not in torch.backends.quantized.supported_engines:
        raise ValueError('The checkpoint quantized engine is not supported on this host')
    torch.backends.quantized.engine=engine
    source=Path(this.depth_pro_repo).resolve()/'src'
    sys.path.insert(0,str(source))
    package=importlib.import_module('depth_pro')
    factory=importlib.import_module('depth_pro.depth_pro')
    config=replace(factory.DEFAULT_MONODEPTH_CONFIG_DICT,checkpoint_uri=None,use_fov_head=False)
    with torch.device('meta'):
        model,_=package.create_model_and_transforms(config=config,device=torch.device('meta'),precision=torch.float32)
    for name,entry in payload['quantized_linears'].items():
        original=model.get_submodule(name)
        if not isinstance(original,torch.nn.Linear):raise ValueError('Unexpected architecture at '+name)
        if tuple(entry['weight'].shape)!=(entry['out_features'],entry['in_features']):
            raise ValueError('Invalid stored quantized weight shape')
        linear=Linear(entry['in_features'],entry['out_features'],bias_=True,dtype=torch.qint8)
        linear.set_weight_bias(entry['weight'],entry['bias'])
        linear.version=entry['version']
        if entry['chunk_rows']==64:linear.forward=types.MethodType(_chunk64,linear)
        elif entry['chunk_rows']!=0:raise ValueError('Unsupported activation grouping')
        parent,key=name.rsplit('.',1);setattr(model.get_submodule(parent),key,linear)
    if set(dict(model.named_parameters()))!=set(payload['parameters']):
        raise ValueError('Floating parameter inventory mismatch')
    if set(dict(model.named_buffers()))!=set(payload['buffers']):
        raise ValueError('Buffer inventory mismatch')
    for name,param in list(model.named_parameters()):
        value=payload['parameters'][name]
        if tuple(value.shape)!=tuple(param.shape):raise ValueError('Floating parameter shape mismatch: '+name)
        _assign(model,name,value)
    for name,buffer in list(model.named_buffers()):
        value=payload['buffers'][name]
        if tuple(value.shape)!=tuple(buffer.shape):raise ValueError('Buffer shape mismatch')
        _assign(model,name,value,True)
    this.model=model.eval();this.lossless_half_storage=True
    for name,child in model.encoder.named_children():
        if name not in ('patch_encoder','image_encoder'):child.float()
    model.decoder.float();model.head.float()
    model.to(memory_format=torch.channels_last)
    for module in model.modules():
        if hasattr(module,'fused_attn'):module.fused_attn=this.attention=='sdpa'
    if any(t.is_meta or t.device.type!='cpu' for t in (*model.parameters(),*model.buffers())):
        raise ValueError('Uninitialized or non-CPU model tensor')
    this._batch_all_depth_pro_patches(torch)
    core.install_tiled_convolutions(model,this.conv_tile)
    this._release_consumed_decoder_features(torch)
    this.original_parameter_count=payload['original_parameter_count']
    this.omitted_fov_tensor_elements=payload['omitted_fov_tensor_elements']
    this.quantization_info=payload['quantization_info']
    this.prequantized_manifest={k:payload[k] for k in ('format','torch_version','timm_version',
        'parent_checkpoint_sha256','model_fingerprint','parent_checkpoint_required_at_inference')}


class PrequantizedOriginRuntime(TeamDepthProOriginRuntime):
    def __init__(self,checkpoint,package_root,threads=4):
        self.package_root=Path(package_root).resolve();self.checkpoint=Path(checkpoint).resolve()
        sys.path.insert(0,str(self.package_root/'app'))
        import google_colab_v3 as core
        torch.set_num_threads(threads)
        self.runner=core.DepthRunner('depth_pro',checkpoint=str(self.checkpoint),device='cpu',threads=threads,
            patch_batch=8,depth_pro_repo=str(self.package_root/'third_party/ml-depth-pro'),skip_fov=True,
            patch_mlp_precision='int8',quant_backend='x86',int8_mlp_scope='fc1',patch_execution='selected',
            extra_int8='patch_qkv_proj_image_fc1',patch_fc2_int8_blocks=list(range(24)),int8_fc2_chunk_rows=64)
        self.runner._load_depth_pro=types.MethodType(_load_prequantized,self.runner)
        start=time.perf_counter();self.runner.load();self.runner.prepare_execution()
        self.metadata={'precision':'fast_fc2','torch':str(torch.__version__),'threads':threads,'device':'cpu',
            'load_seconds':time.perf_counter()-start,'checkpoint_sha256':self.runner.checkpoint_sha256,
            'quantization':self.runner.quantization_info,'fov_loaded':hasattr(self.runner.model,'fov'),
            'geometry_solver_imported_from_team':False,'prequantized_checkpoint':True,
            'runtime_weight_quantization_performed':False,'parent_checkpoint_required':False,
            'manifest':self.runner.prequantized_manifest}


class PrequantizedFullRuntime(TeamFullPipelineRuntime):
    def __init__(self,checkpoint,team_package,threads=4,focal_px=6627.008,reference_size=(8192,6144)):
        if not math.isfinite(focal_px) or focal_px<=0 or len(reference_size)!=2 or min(reference_size)<=0:
            raise ValueError('Positive supplied focal/reference size required')
        self.backend=PrequantizedOriginRuntime(checkpoint,team_package,threads)
        self.model=self.backend.runner.model;self.checkpoint=Path(checkpoint).resolve()
        self.repository=Path(team_package).resolve()/'third_party/ml-depth-pro'
        self.focal_reference=float(focal_px);self.reference_size=tuple(reference_size)
        self.load_seconds=self.backend.metadata['load_seconds'];self.threads=threads
        self.requests=0;self.source=None;self.last_arrays=None


class PrequantizedLockedPipeline(HybridLockedPipeline):
    def __init__(self,checkpoint,team_package,threads=4,focal_px=6627.008,reference_size=(8192,6144)):
        import run_autonomous as app
        from .verified_checkpoint_session import VerifiedCheckpointSession
        self.original_digest=app.digest;self.checkpoint=Path(checkpoint).resolve()
        self.guard=VerifiedCheckpointSession(self.checkpoint,self.original_digest)
        self.runtime=PrequantizedFullRuntime(self.checkpoint,team_package,threads,focal_px,reference_size)
        self.threads=threads;self.focal_px=float(focal_px);self.reference_size=tuple(reference_size)
        self.closed=False;self.audit=None

    def run(self,*args,**kwargs):
        import run_autonomous as app
        old=app.save
        identity={'prequantized_checkpoint':True,'runtime_weight_quantization_performed':False,
                  'parent_checkpoint_required':False,'checkpoint_manifest':self.runtime.backend.metadata['manifest']}
        def writer(path,value):
            name=Path(path).name
            if name in ('protocol_before_inference.json','selection_before_evaluation.json','result.json'):
                value.update(identity)
            elif name=='inference_metadata.json':
                for row in value.values():row['runtime'].update(identity)
            return old(path,value)
        app.save=writer
        try:return super().run(*args,**kwargs)
        finally:app.save=old
