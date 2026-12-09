"""Opt-in research CPU execution using two stages, not 24 private arenas.

Original 12-block prefix emits both detailed features; original 12-block
suffix is reused serially for fine/context tokens. Same late-pool algorithm,
FP32 checkpoint, FOV, decoder and geometry. Not a bitwise equivalence claim.
"""
from pathlib import Path
import sys
import threading
import time
import types


class CpuStage:
    """Copy every output before a serial compiled request can be reused."""
    def __init__(self,invoke,outputs,width=1024):
        self.invoke=invoke;self.outputs=outputs;self.width=width
        self.lock=threading.Lock();self.calls=0

    def __call__(self,x):
        import torch
        if (torch.is_grad_enabled() or x.device.type!='cpu' or x.dtype!=torch.float32
                or x.ndim!=3 or x.shape[-1]!=self.width):
            raise RuntimeError('Stage requires CPU FP32 inference-mode tokens')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent CPU stage request')
        try:
            arrays=self.invoke(x.detach().contiguous().numpy())
            if len(arrays)!=self.outputs:raise RuntimeError('Incorrect stage output count')
            results=tuple(torch.from_numpy(a.copy(order='C')) for a in arrays)
            if any(y.shape!=x.shape or y.dtype!=x.dtype for y in results):
                raise RuntimeError('Stage changed token shape or dtype')
            self.calls+=1
            return results
        finally:self.lock.release()


class GroupedPatchRuntime:
    def __init__(self,model,prefix,suffix,metadata):
        self.model=model;self.patch=model.encoder.patch_encoder
        self.original=self.patch.forward;self.prefix=prefix;self.suffix=suffix
        self.metadata=metadata;self.enabled=False;self.lock=threading.Lock()

    def enable(self,enabled):self.enabled=bool(enabled)

    def forward(self,patches):
        import torch
        from thu_vien.depth_pro_token_budget import FineTokenBudget,pool_token_grid,_combine
        patch=self.patch;encoder=self.model.encoder
        if not self.enabled:return self.original(patches)
        budget=patch._fine_token_budget
        if not isinstance(budget,FineTokenBudget) or budget.method!='late_pool' or budget.grid!=12:
            raise RuntimeError('Grouped backend only supports the fixed late_pool12 study')
        if (torch.is_grad_enabled() or patch.training or patches.device.type!='cpu'
                or patches.dtype!=torch.float32):raise RuntimeError('CPU FP32 eval/inference required')
        ids=list(getattr(patch,'_sparse_patch_indices',[]) or [])
        if (patches.shape[0]!=35 or len(set(ids))!=len(ids) or 34 not in ids
                or any(type(i) is not int or not 0<=i<35 for i in ids)):
            raise ValueError('Certified single-image sparse patch indices required')
        fine_pos=[i for i,p in enumerate(ids) if p<25]
        context_pos=[i for i,p in enumerate(ids) if p>=25]
        if not fine_pos or not context_pos:raise ValueError('Fine and context patches required')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent grouped inference')
        try:
            tokens=patch.norm_pre(patch.patch_drop(patch._pos_embed(patch.patch_embed(patches[ids]))))
            hook0,hook1=self.prefix(tokens)
            fine=pool_token_grid(hook1[fine_pos],12)
            context=hook1[context_pos]
            # Interleaving original suffix blocks is mathematically independent
            # between the two patch batches. Each gets all 12 original blocks.
            fine=self.suffix(fine)[0]
            context=self.suffix(context)[0]
            output=_combine(patch.norm(fine),patch.norm(context),fine_pos,context_pos,len(ids))
            def expand(value):
                full=value.new_zeros((35,*value.shape[1:]));full[ids]=value;return full
            encoder.backbone_highres_hook0=expand(hook0)
            encoder.backbone_highres_hook1=expand(hook1)
            patch._fine_token_budget_last_stats=dict(budget.summary(),fine_patch_count=len(fine_pos),
                full_context_patch_count=len(context_pos),selected_patch_indices=ids,
                patch_cpu_backend='OpenVINO_grouped_stages_fp32',early_hook0_exact=False,
                early_hook1_exact=False,early_hooks_full_resolution=True,
                early_hooks_same_algorithm_but_not_bitwise_torch=True)
            return expand(output)
        finally:self.lock.release()

    def install(self):
        runtime=self
        def forward(this,patches):return runtime.forward(patches)
        self.patch.forward=types.MethodType(forward,self.patch)

    def close(self):
        if self.lock.locked():raise RuntimeError('Cannot close active grouped inference')
        self.patch.forward=self.original;self.enabled=False


def configure_openvino_grouped_stages(model,runtime_dir,threads=12):
    import torch
    if threads<1 or model.training:raise ValueError('Positive threads and eval model required')
    patch=model.encoder.patch_encoder
    if (len(patch.blocks)!=24 or not getattr(patch,'_fine_token_budget_configured',False)
            or list(model.encoder.hook_block_ids[:2])!=[5,11]
            or any(getattr(b,'_cpu_buffer_reuse_configured',False) for b in patch.blocks)):
        raise ValueError('Unmodified 24-block late-token research path required')
    sys.path.insert(0,str(Path(runtime_dir).resolve()));sys.modules['openvino_telemetry']=None
    import openvino as ov
    core=ov.Core();supported={str(p) for p in core.get_property('CPU','SUPPORTED_PROPERTIES')}
    required={'INFERENCE_PRECISION_HINT','INFERENCE_NUM_THREADS','NUM_STREAMS','DYNAMIC_QUANTIZATION_GROUP_SIZE'}
    if not required.issubset(supported):raise RuntimeError('Explicit FP32 controls unavailable')
    config={'PERFORMANCE_HINT':'LATENCY','NUM_STREAMS':1,'INFERENCE_NUM_THREADS':threads,
        'INFERENCE_PRECISION_HINT':'f32','DYNAMIC_QUANTIZATION_GROUP_SIZE':0}
    if 'ENABLE_HYPER_THREADING' in supported:config['ENABLE_HYPER_THREADING']=True
    if 'ENABLE_CPU_PINNING' in supported:config['ENABLE_CPU_PINNING']=False
    class StageExport(torch.nn.Module):
        def __init__(self,blocks,prefix):
            super().__init__();self.blocks=torch.nn.ModuleList(blocks);self.prefix=prefix
        def forward(self,x):
            first=x
            for i,block in enumerate(self.blocks):
                x=block(x,attn_mask=None,is_causal=False)
                if i==5:first=x
            return (first,x) if self.prefix else x
    metadata={'backend':'OpenVINO_grouped_stages','version':ov.__version__,'device':'CPU',
        'cpu_name':str(core.get_property('CPU','FULL_DEVICE_NAME')),'requested_config':config,
        'stages':[],'precision':'float32','checkpoint_weights_changed':False,
        'conversion_telemetry_disabled_for_process':True,'numerically_bitwise_equivalent':False}
    stages=[];started=time.perf_counter()
    for prefix in [True,False]:
        stage_started=time.perf_counter();blocks=patch.blocks[:12] if prefix else patch.blocks[12:]
        wrapper=StageExport(blocks,prefix).eval();count=2 if prefix else 1
        shape=ov.PartialShape([ov.Dimension(1,35),577 if prefix else ov.Dimension(145,577),1024])
        with torch.inference_mode():
            converted=ov.convert_model(wrapper,example_input=torch.zeros(1,577 if prefix else 145,1024),
                input=[shape],share_weights=True)
        compiled=core.compile_model(converted,'CPU',config)
        if str(compiled.get_property('INFERENCE_PRECISION_HINT')) not in ('f32',"<Type: 'float32'>"):
            raise RuntimeError('CPU stage did not report FP32')
        request=compiled.create_infer_request();port=compiled.input(0)
        def invoke(array,request=request,port=port,compiled=compiled,count=count):
            request.infer({port:array},share_inputs=True)
            return [request.get_output_tensor(i).data for i in range(count)]
        stages.append(CpuStage(invoke,count))
        metadata['stages'].append({'name':'prefix' if prefix else 'suffix','blocks':12,
            'outputs':count,'compile_seconds':time.perf_counter()-stage_started,
            'effective_config':{k:str(compiled.get_property(k)) for k in config}})
        print('CPU grouped',metadata['stages'][-1]['name'],'compiled',flush=True)
    metadata['conversion_and_compile_seconds']=time.perf_counter()-started
    runtime=GroupedPatchRuntime(model,*stages,metadata);runtime.install();return runtime
