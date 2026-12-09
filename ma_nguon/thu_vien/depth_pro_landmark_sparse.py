"""Experimental ROI-sparse high-resolution patch encoding for Apple Depth Pro.

By default all 10 middle/coarse patches, the image encoder and FOV remain.
An explicit multiscale option may also select middle patches, using its own
forward omission certificate. The coarse patch, image encoder and FOV are
always retained. Dense output outside certified support is INVALID, not a
cheaper full-image depth prediction. Checkpoint/solver are unchanged.
"""
from dataclasses import asdict,dataclass
import types
import numpy as np


@dataclass(frozen=True)
class SparseLandmarkProtocol:
    support_radius_px: int = 90
    initial_dependency_margin_internal_px: int = 64
    maximum_dependency_margin_internal_px: int = 256
    internal_size: int = 1536


def _dilate(mask,radius):
    import cv2
    if not radius:return mask
    return cv2.dilate(mask,np.ones((2*radius+1,2*radius+1),np.uint8),
                      borderType=cv2.BORDER_CONSTANT,borderValue=0)


def canonical_invalid_mask(highres_keep,middle_keep=None):
    """Conservative dependency propagation for the official local conv decoder.

    Encoder.merge crops 24x24 high-res tokens by padding=3 and middle tokens
    by padding=6. Projection uses
    1x1 convolutions and non-overlapping 2x2/stride2 transposed convolutions.
    Every decoder residual has two 3x3 convolutions. No BatchNorm is present.
    """
    keep=np.asarray(highres_keep,dtype=bool)
    if keep.shape!=(25,):raise ValueError('25 high-resolution patch flags required')
    extents=[21,18,18,18,21]
    blocks=[]
    for row in range(5):
        blocks.append(np.concatenate([np.full((extents[row],extents[col]),not keep[row*5+col],dtype=np.uint8)
            for col in range(5)],axis=1))
    high=np.concatenate(blocks,axis=0)
    repeat=lambda m,n:np.repeat(np.repeat(m,n,axis=0),n,axis=1)
    if middle_keep is None:middle_keep=np.ones(9,bool)
    middle_keep=np.asarray(middle_keep,dtype=bool)
    if middle_keep.shape!=(9,):raise ValueError('9 middle-resolution patch flags required')
    middle_extents=[18,12,18] # merge(padding=6), 3x3 original 24x24 tokens
    middle=np.concatenate([np.concatenate([
        np.full((middle_extents[row],middle_extents[col]),not middle_keep[row*3+col],dtype=np.uint8)
        for col in range(3)],axis=1) for row in range(3)],axis=0)
    enc=[repeat(high,8),repeat(high,4),repeat(high,2),repeat(middle,2),np.zeros((48,48),np.uint8)]
    features=_dilate(enc[-1],1) # convs[-1], all coarse evidence is retained
    for i in range(4,-1,-1):
        if i<4:
            skip=_dilate(enc[i],0 if i==0 else 1) # encoder projection conv
            skip=_dilate(skip,2) # resnet1
            features=np.maximum(features,skip)
        features=_dilate(features,2) # resnet2
        if i!=0:features=repeat(features,2) # non-overlapping deconvolution
    # head: Conv3, Deconv2/stride2, Conv3, ReLU, Conv1, ReLU
    return _dilate(repeat(_dilate(features,1),2),1).astype(bool)


def output_invalid_mask(highres_keep,size,middle_keep=None):
    import torch
    import torch.nn.functional as F
    width,height=size
    mask=canonical_invalid_mask(highres_keep,middle_keep)
    return (F.interpolate(torch.from_numpy(mask.astype(np.float32))[None,None],
            size=(height,width),mode='bilinear',align_corners=False)[0,0].numpy()>0)


def requested_mask(pixels,size,radius):
    width,height=size;pixels=np.asarray(pixels,dtype=float)
    if pixels.shape!=(3,2) or not np.all(np.isfinite(pixels)):
        raise ValueError('Three finite landmark pixels required')
    if np.any(pixels<0) or np.any(pixels>=np.array([width,height])):
        raise ValueError('Landmark outside image')
    mask=np.zeros((height,width),bool)
    for u,v in pixels:
        x,y=round(u),round(v)
        mask[max(0,y-radius):min(height,y+radius+1),max(0,x-radius):min(width,x+radius+1)]=True
    return mask


def sparse_patch_plan(pixels,size,protocol=SparseLandmarkProtocol()):
    """No RGB interpretation, GPS, heights or camera references enter planning."""
    if protocol.support_radius_px<0:raise ValueError('Nonnegative support radius required')
    if protocol.internal_size!=1536:raise ValueError('Official 1536 architecture required')
    width,height=size;wanted=requested_mask(pixels,size,protocol.support_radius_px)
    points=np.asarray(pixels,dtype=float)
    edges=np.array([0,21,39,57,75,96])*16 # merged high-res token tile boundaries
    for margin in range(protocol.initial_dependency_margin_internal_px,
                        protocol.maximum_dependency_margin_internal_px+1,32):
        keep=np.zeros(25,bool)
        for u,v in points:
            x=(u+.5)*1536/width-.5;y=(v+.5)*1536/height-.5
            rx=(protocol.support_radius_px+1)*1536/width+margin
            ry=(protocol.support_radius_px+1)*1536/height+margin
            for row in range(5):
                for col in range(5):
                    if edges[col]<=x+rx and edges[col+1]>=x-rx and edges[row]<=y+ry and edges[row+1]>=y-ry:
                        keep[row*5+col]=True
        invalid=output_invalid_mask(keep,size)
        if not np.any(invalid&wanted):break
    else:
        keep=np.ones(25,bool);invalid=np.zeros((height,width),bool);margin=None
    selected=np.r_[np.flatnonzero(keep),np.arange(25,35)]
    result={'high_resolution_keep':keep.tolist(),'selected_patch_indices':selected.tolist(),
            'selected_patch_count':len(selected),'full_patch_count':35,
            'omitted_high_resolution_patch_count':int(25-keep.sum()),
            'dependency_margin_internal_px':margin,'requested_support_pixel_count':int(wanted.sum()),
            'certified_output_pixel_count':int((~invalid).sum()),'support_certified_by_dependency_mask':True,
            'protocol':asdict(protocol),'pixel_uv_unchanged':points.tolist(),
            'camera_reference_used':False,'landmark_gps_used_in_patch_plan':False}
    return result,invalid


def _validate_local_architecture(model):
    import torch
    if model.img_size!=1536 or model.encoder.out_size!=24 or len(model.decoder.convs)!=5:
        raise ValueError('Unsupported Depth Pro dimensions')
    if any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError('Batch normalization is not covered by sparse dependency proof')
    for i,projection in enumerate(model.decoder.convs):
        if isinstance(projection,torch.nn.Identity) and i==0:continue
        expected=1 if i==0 else 3
        if not isinstance(projection,torch.nn.Conv2d) or projection.kernel_size!=(expected,expected) or projection.stride!=(1,1) or projection.dilation!=(1,1) or projection.padding!=(expected//2,expected//2):
            raise ValueError('Unsupported decoder projection')
    for name,count in [('upsample_latent0',3),('upsample_latent1',2),('upsample0',1),('upsample1',1),('upsample2',1)]:
        block=getattr(model.encoder,name)
        if len(block)!=count+1 or not isinstance(block[0],torch.nn.Conv2d) or block[0].kernel_size!=(1,1) or block[0].stride!=(1,1):
            raise ValueError('Unsupported encoder upsampling projection')
        if any(not isinstance(m,torch.nn.ConvTranspose2d) for m in list(block)[1:]):
            raise ValueError('Unsupported encoder upsampling operations')
    expected_head=[torch.nn.Conv2d,torch.nn.ConvTranspose2d,torch.nn.Conv2d,torch.nn.ReLU,torch.nn.Conv2d,torch.nn.ReLU]
    if len(model.head)!=6 or any(not isinstance(m,t) for m,t in zip(model.head,expected_head)):
        raise ValueError('Unsupported depth head operations')
    for i,kernel in [(0,3),(2,3),(4,1)]:
        m=model.head[i]
        if m.kernel_size!=(kernel,kernel) or m.stride!=(1,1) or m.padding!=(kernel//2,kernel//2) or m.dilation!=(1,1):
            raise ValueError('Unsupported depth head receptive field')
    for i,fusion in enumerate(model.decoder.fusions):
        if bool(fusion.use_deconv)!=(i!=0):raise ValueError('Unsupported decoder upsampling')
        for residual in (fusion.resnet1,fusion.resnet2):
            convs=[m for m in residual.modules() if isinstance(m,torch.nn.Conv2d)]
            if residual.shortcut is not None or len(convs)!=2 or any(m.kernel_size!=(3,3) or m.stride!=(1,1) or m.padding!=(1,1) or m.dilation!=(1,1) for m in convs):
                raise ValueError('Unsupported residual receptive field')
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.ConvTranspose2d):
            if module.kernel_size!=(2,2) or module.stride!=(2,2) or module.padding!=(0,0):
                raise ValueError('Unsupported deconvolution: '+name)


def configure_sparse_landmark_patches(model,allow_middle_selection=False):
    """Install inference-only patch selection, preserving both feature hooks."""
    import torch
    _validate_local_architecture(model)
    encoder=model.encoder;patch=encoder.patch_encoder
    if getattr(patch,'_cpu_sparse_landmarks',False) or getattr(patch,'_cpu_patch_batch_size',None) is not None:
        raise ValueError('Sparse scheduling cannot be combined/reconfigured')
    original=patch.forward
    patch._sparse_original_forward=original
    def forward(this,patches):
        indices=getattr(this,'_sparse_patch_indices',None)
        if indices is None:return original(patches)
        if torch.is_grad_enabled():raise RuntimeError('Sparse patch selection is inference-only')
        if patches.shape[0]!=35:raise ValueError('Only single-image 35-patch inference is certified')
        required={34} if allow_middle_selection else set(range(25,35))
        if len(set(indices))!=len(indices) or any(i<0 or i>=35 for i in indices) or not required.issubset(indices):
            raise ValueError('Sparse schedule must retain every required middle/coarse patch without duplicates')
        index=torch.as_tensor(indices,device=patches.device,dtype=torch.long)
        encoded=original(patches[index])
        hook0=encoder.backbone_highres_hook0;hook1=encoder.backbone_highres_hook1
        def expand(value):
            full=value.new_zeros((35,*value.shape[1:]));full[index]=value;return full
        encoder.backbone_highres_hook0=expand(hook0)
        encoder.backbone_highres_hook1=expand(hook1)
        return expand(encoded)
    patch.forward=types.MethodType(forward,patch)
    patch._cpu_sparse_landmarks=True
    return patch
