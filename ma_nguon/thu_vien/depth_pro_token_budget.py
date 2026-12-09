"""Research-only approximate fine-branch token budgets for Apple Depth Pro.

Same checkpoint and all 24 transformer blocks. Middle/coarse patch features,
image encoder, FOV and decoder retain their original resolution. Fine outputs
are approximations, NOT numerically certified equivalents of full tokens.
The omission certificate still applies only to spatially omitted patches.
"""
from dataclasses import asdict, dataclass
import types


@dataclass(frozen=True)
class FineTokenBudget:
    method: str
    grid: int = 12

    def __post_init__(self):
        if self.method not in ('late_pool', 'resize_rgb', 'mid_pool') or type(self.grid) is not int or not 8 <= self.grid <= 23:
            raise ValueError('Research fine-token method and integer grid 8..23 required')

    def summary(self):
        return dict(asdict(self), original_grid=24, original_tokens_including_cls=577,
            fine_tokens_including_cls=self.grid**2+1,
            fine_patch_rgb_px=self.grid*16 if self.method=='resize_rgb' else 384,
            pooling_after_block=11 if self.method=='late_pool' else 5 if self.method=='mid_pool' else None,
            proportional_attention=self.method=='mid_pool',
            early_hook0_exact=self.method in ('late_pool','mid_pool'), early_hook1_exact=self.method=='late_pool',
            all_24_blocks_retained=True, middle_coarse_full_resolution=True,
            checkpoint_weights_unchanged=True, approximate_neural_inference=True,
            numerical_equivalence_to_baseline=False, camera_reference_used=False)


def resize_token_grid(tokens, target=24):
    """Preserve CLS, resize spatial features; never reinterpret image pixels."""
    import torch
    import torch.nn.functional as F
    count=tokens.shape[1]-1
    source=int(count**.5)
    if tokens.ndim!=3 or source*source!=count:
        raise ValueError('One CLS plus square spatial-token grid required')
    if source==target:return tokens
    spatial=tokens[:,1:].transpose(1,2).reshape(tokens.shape[0],tokens.shape[2],source,source)
    spatial=F.interpolate(spatial,size=(target,target),mode='bilinear',align_corners=False)
    return torch.cat((tokens[:,:1],spatial.flatten(2).transpose(1,2)),dim=1)


def pool_token_grid(tokens, target):
    import torch
    import torch.nn.functional as F
    count=tokens.shape[1]-1
    source=int(count**.5)
    if tokens.ndim!=3 or source*source!=count or target>=source:
        raise ValueError('Pooling requires a smaller square grid and one CLS')
    spatial=tokens[:,1:].transpose(1,2).reshape(tokens.shape[0],tokens.shape[2],source,source)
    spatial=F.adaptive_avg_pool2d(spatial,(target,target))
    return torch.cat((tokens[:,:1],spatial.flatten(2).transpose(1,2)),dim=1)


def proportional_attention_bias(tokens, original_grid=24):
    """CLS has unit mass; a pooled spatial token represents original_grid²/grid².

    Equivalent to repeated identical K/V tokens, not a lossless guarantee for
    merging different features. Inspired by ToMe proportional attention;
    this is fixed-grid pooling, not the ToMe matching/merging algorithm.
    """
    import math
    count=tokens.shape[1]-1
    grid=int(count**.5)
    if grid*grid!=count or grid>=original_grid:
        raise ValueError('One CLS and a reduced spatial grid required')
    bias=tokens.new_full((1,1,1,count+1),math.log((original_grid/grid)**2))
    bias[...,0]=0
    return bias


def _combine(fine, context, fine_positions, context_positions, size):
    full=fine.new_zeros((size,577,fine.shape[-1]))
    full[fine_positions]=resize_token_grid(fine)
    full[context_positions]=context
    return full


def configure_fine_token_budget(model):
    """Opt-in wrapper above the existing sparse scheduler; None is exact baseline."""
    import torch
    import torch.nn.functional as F
    encoder=model.encoder
    patch=encoder.patch_encoder
    if (not getattr(patch,'_cpu_sparse_landmarks',False)
            or not getattr(model,'_local_decoder_configured',False)
            or getattr(patch,'_fine_token_budget_configured',False)
            or getattr(encoder,'_compact_enabled',False)):
        raise ValueError('Unmodified certified sparse/local path required')
    if (len(patch.blocks)!=24 or list(encoder.hook_block_ids[:2])!=[5,11]
            or patch.num_prefix_tokens!=1 or not patch.dynamic_img_size
            or tuple(patch.patch_embed.patch_size)!=(16,16)
            or tuple(patch.patch_embed.grid_size)!=(24,24)
            or any(getattr(b,'_cpu_buffer_reuse_configured',False) for b in patch.blocks)):
        raise ValueError('Official dynamic 24-block, 24x24-grid, single-CLS backbone required')
    baseline=patch.forward
    original=patch._sparse_original_forward

    def forward(this, patches):
        budget=this._fine_token_budget
        if budget is None:return baseline(patches)
        if not isinstance(budget,FineTokenBudget):raise ValueError('Validated FineTokenBudget required')
        if torch.is_grad_enabled() or this.training or patches.dtype!=torch.float32 or patches.device.type!='cpu':
            raise RuntimeError('Fine-token research path is CPU FP32 eval/inference-only')
        ids=list(getattr(this,'_sparse_patch_indices',[]) or [])
        if (patches.shape[0]!=35 or len(set(ids))!=len(ids) or 34 not in ids
                or any(type(i) is not int or i<0 or i>=35 for i in ids)):
            raise ValueError('Certified single-image selected patch indices required')
        fine_pos=[i for i,p in enumerate(ids) if p<25]
        context_pos=[i for i,p in enumerate(ids) if p>=25]
        if not fine_pos or not context_pos:raise ValueError('Fine and full context patches required')
        selected=patches[ids]
        hooks={}
        if budget.method=='resize_rgb':
            reduced=F.interpolate(selected[fine_pos],size=(budget.grid*16,)*2,
                mode='bilinear',align_corners=False,antialias=True)
            fine=original(reduced)
            fine_hooks=[encoder.backbone_highres_hook0,encoder.backbone_highres_hook1]
            context=original(selected[context_pos])
            context_hooks=[encoder.backbone_highres_hook0,encoder.backbone_highres_hook1]
            for index in range(2):
                hooks[index]=_combine(fine_hooks[index],context_hooks[index],fine_pos,context_pos,len(ids))
        else:
            tokens=this.norm_pre(this.patch_drop(this._pos_embed(this.patch_embed(selected))))
            split=6 if budget.method=='mid_pool' else 12
            for index in range(split):
                tokens=this.blocks[index](tokens)
                if index==5:hooks[0]=tokens
                elif index==11:hooks[1]=tokens
            fine=pool_token_grid(tokens[fine_pos],budget.grid)
            context=tokens[context_pos]
            bias=proportional_attention_bias(fine) if budget.method=='mid_pool' else None
            for index in range(split,24):
                fine=this.blocks[index](fine,attn_mask=bias)
                context=this.blocks[index](context)
                if index==11:hooks[1]=_combine(fine,context,fine_pos,context_pos,len(ids))
            fine=this.norm(fine)
            context=this.norm(context)
        output=_combine(fine,context,fine_pos,context_pos,len(ids))
        def expand(value):
            full=value.new_zeros((35,*value.shape[1:]));full[ids]=value;return full
        encoder.backbone_highres_hook0=expand(hooks[0])
        encoder.backbone_highres_hook1=expand(hooks[1])
        this._fine_token_budget_last_stats=dict(budget.summary(),fine_patch_count=len(fine_pos),
            full_context_patch_count=len(context_pos),selected_patch_indices=ids)
        return expand(output)

    patch.forward=types.MethodType(forward,patch)
    patch._fine_token_budget=None
    patch._fine_token_budget_configured=True
    return patch
