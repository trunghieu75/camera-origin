"""Exact-support local decoder/head execution for official Apple Depth Pro.

Same modules and weights, with explicit global crop coordinates and receptive
field halos. Low-resolution features for FOV remain full. Outputs are valid
only inside the three requested landmark supports, never a dense depth map.
"""
from dataclasses import dataclass
import math
import time
import types
import numpy as np
from .depth_pro_landmark_sparse import requested_mask,_validate_local_architecture


@dataclass(frozen=True)
class Box:
    y0:int
    x0:int
    y1:int
    x1:int

    @property
    def shape(self):return (self.y1-self.y0,self.x1-self.x0)

    def scaled(self,factor):return Box(*(a*factor for a in (self.y0,self.x0,self.y1,self.x1)))

    def to_list(self):return [self.y0,self.x0,self.y1,self.x1]


def expand(box,radius,shape):
    return Box(max(0,box.y0-radius),max(0,box.x0-radius),
               min(shape[0],box.y1+radius),min(shape[1],box.x1+radius))


def parent(box,factor):
    return Box(box.y0//factor,box.x0//factor,
               (box.y1+factor-1)//factor,(box.x1+factor-1)//factor)


def crop(tensor,owner,target):
    if tuple(tensor.shape[-2:])!=owner.shape:
        raise ValueError('Tensor does not match its global crop coordinates')
    if not (owner.y0<=target.y0<target.y1<=owner.y1 and owner.x0<=target.x0<target.x1<=owner.x1):
        raise ValueError('Requested data extends outside certified tensor support')
    return tensor[...,target.y0-owner.y0:target.y1-owner.y0,target.x0-owner.x0:target.x1-owner.x0]


@dataclass
class LocalDecoderPlan:
    full_size:tuple
    canonical_size:int
    valid_output:np.ndarray
    canonical_output:Box
    decoder_targets:list
    fusion_inputs:list
    encoder_inputs:list

    def summary(self):
        c=self.canonical_size
        return {'output_domain':'three_requested_landmark_supports_only',
                'full_size':list(self.full_size),'canonical_size':c,
                'canonical_output_box_yxyx':self.canonical_output.to_list(),
                'valid_output_pixel_count':int(self.valid_output.sum()),
                'decoder_output_box_yxyx':self.decoder_targets[0].to_list(),
                'decoder_output_area_fraction':float(np.prod(self.decoder_targets[0].shape)/(c/2)**2),
                'fusion_input_boxes_yxyx':[b.to_list() for b in self.fusion_inputs],
                'encoder_input_boxes_yxyx':[b.to_list() for b in self.encoder_inputs],
                'halo_policy':'four 3x3 convolutions per skip fusion; two on lowest fusion; exact nonoverlapping deconvolution parents',
                'camera_reference_used':False,'landmark_gps_used':False}


def local_decoder_plan(pixels,size,encoder_invalid=None,radius=90,canonical_size=1536,valid_output_override=None):
    width,height=size;c=canonical_size
    if c%32 or c<32:raise ValueError('Canonical image size must be divisible by 32')
    if radius<0:raise ValueError('Support radius must be nonnegative')
    valid=requested_mask(pixels,size,radius if valid_output_override is None else 0)
    if valid_output_override is not None:
        supplied=np.asarray(valid_output_override)
        if supplied.dtype!=np.bool_ or supplied.shape!=valid.shape or np.any(valid&~supplied):
            raise ValueError('Explicit support must be boolean, image-sized and contain all landmark centres')
        valid=supplied.copy()
    if encoder_invalid is not None:
        if np.shape(encoder_invalid)!=valid.shape or np.any(valid&encoder_invalid):
            raise ValueError('Encoder does not certify every requested output pixel')
    rows,cols=np.where(valid)
    if not rows.size:raise ValueError('No requested depth pixels')
    # Include both bilinear neighbors of every original-resolution pixel.
    y0=max(0,math.floor((int(rows.min())+.5)*c/height-.5))
    x0=max(0,math.floor((int(cols.min())+.5)*c/width-.5))
    y1=min(c,math.floor((int(rows.max())+.5)*c/height-.5)+2)
    x1=min(c,math.floor((int(cols.max())+.5)*c/width-.5)+2)
    output=Box(y0,x0,y1,x1)
    # Head is Conv3 -> Deconv2 -> Conv3 -> ReLU -> Conv1 -> ReLU.
    desired=expand(parent(expand(output,1,(c,c)),2),1,(c//2,c//2))
    targets=[];inputs=[];encoders=[]
    for i in range(5):
        size_i=c//(2**(i+1));shape=(size_i,size_i)
        targets.append(desired)
        pre=parent(desired,2) if i else desired
        source=expand(pre,2 if i==4 else 4,shape)
        inputs.append(source)
        encoders.append(expand(source,0 if i==0 else 1,shape))
        desired=source
    return LocalDecoderPlan(tuple(size),c,valid,output,targets,inputs,encoders)


def decode_local(model,encodings,plan,cropped_encoder_outputs=False):
    """Call the original learned blocks on local windows with safe halos."""
    import torch
    c=plan.canonical_size
    if len(encodings)!=5:raise ValueError('Five encoder scales required')
    low=model.decoder.convs[-1](encodings[-1]) # full feature map for FOV
    feature=None
    for i in range(4,-1,-1):
        source=plan.fusion_inputs[i]
        if i==4:
            size_i=c//32
            feature=crop(low,Box(0,0,size_i,size_i),source)
            value=model.decoder.fusions[i](feature)
        else:
            size_i=c//(2**(i+1))
            owner=plan.encoder_inputs[i] if cropped_encoder_outputs and i<3 else Box(0,0,size_i,size_i)
            enc=crop(encodings[i],owner,plan.encoder_inputs[i])
            projected=model.decoder.convs[i](enc)
            projected=crop(projected,plan.encoder_inputs[i],source)
            # The previous fusion target is exactly this fusion's input box.
            if tuple(feature.shape[-2:])!=source.shape:raise ValueError('Decoder crop chain mismatch')
            value=model.decoder.fusions[i](feature,projected)
        owner=source.scaled(2) if i else source
        feature=crop(value,owner,plan.decoder_targets[i])
    tile=model.head(feature)
    tile=crop(tile,plan.decoder_targets[0].scaled(2),plan.canonical_output)
    full=tile.new_zeros((tile.shape[0],tile.shape[1],c,c))
    b=plan.canonical_output;full[...,b.y0:b.y1,b.x0:b.x1]=tile
    return full,low


def configure_local_decoder(model):
    """Install an opt-in runtime path. Plan=None preserves normal execution."""
    import torch
    _validate_local_architecture(model)
    if getattr(model,'_local_decoder_configured',False):raise ValueError('Local decoder already configured')
    original_forward=model.forward;original_infer=model.infer
    for name,index,factor in [('upsample_latent0',0,8),('upsample_latent1',1,4),('upsample0',2,2)]:
        block=getattr(model.encoder,name);original=block.forward
        def upsample(this,x,original=original,index=index,factor=factor):
            plan=model._local_decoder_plan
            if plan is None:return original(x)
            desired=plan.encoder_inputs[index];needed=parent(desired,factor)
            value=original(crop(x,Box(0,0,*x.shape[-2:]),needed))
            return crop(value,needed.scaled(factor),desired)
        block.forward=types.MethodType(upsample,block)
    def forward(this,x):
        plan=this._local_decoder_plan
        if plan is None:return original_forward(x)
        if torch.is_grad_enabled():raise RuntimeError('Local decoder is inference-only')
        if tuple(x.shape)!=(1,3,1536,1536):raise ValueError('Single-image official internal size required')
        started=time.perf_counter();encodings=this.encoder(x);encoded=time.perf_counter()
        inverse,low=decode_local(this,encodings,plan,cropped_encoder_outputs=True)
        decoded=time.perf_counter()
        fov=this.fov.forward(x,low.detach()) if hasattr(this,'fov') else None
        this._local_decoder_last_stats={'encoder_seconds':encoded-started,
            'decoder_head_seconds':decoded-encoded,'fov_seconds':time.perf_counter()-decoded}
        return inverse,fov
    def infer(this,x,f_px=None,interpolation_mode='bilinear'):
        plan=this._local_decoder_plan
        if plan is not None:
            if interpolation_mode!='bilinear' or tuple(x.shape[-2:])!=(plan.full_size[1],plan.full_size[0]):
                raise ValueError('Local decoder plan requires matching original resolution and bilinear interpolation')
        prediction=original_infer(x,f_px=f_px,interpolation_mode=interpolation_mode)
        if plan is not None:
            invalid=torch.from_numpy(~plan.valid_output).to(prediction['depth'].device)
            prediction['depth']=prediction['depth'].masked_fill(invalid,float('nan'))
        return prediction
    model.forward=types.MethodType(forward,model)
    model.infer=types.MethodType(infer,model)
    model._local_decoder_plan=None;model._local_decoder_configured=True
    return model
