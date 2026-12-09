"""CPU loading optimizations for the unchanged official Apple Depth Pro network."""
from dataclasses import replace
from pathlib import Path
import sys
import types


def read_streamed_fp32_state(checkpoint):
    """Read official uncompressed tensor records one at a time into FP32.

    Avoid simultaneously resident whole-file FP16 mappings and FP32 weights.
    Meta-device metadata is weights-only; every raw storage is checked against
    the ZIP record offset, size and CRC before use. Unsupported layouts fail
    explicitly rather than silently changing the loaded weights.
    """
    import struct
    import zipfile
    import zlib
    import torch
    # Current PyTorch exposes checkpoint offsets on meta storages, avoiding
    # both model-data allocation and the extra FakeTensor/Dynamo import cost.
    metadata = torch.load(str(checkpoint), map_location='meta', weights_only=True)
    if not isinstance(metadata, dict):
        raise ValueError('Stream loading requires a tensor state dictionary')
    records = {}
    with zipfile.ZipFile(checkpoint) as archive, Path(checkpoint).open('rb') as stream:
        byteorders = [entry for entry in archive.infolist() if entry.filename.endswith('/byteorder')]
        if len(byteorders) != 1 or archive.read(byteorders[0]).decode('ascii') != sys.byteorder:
            raise ValueError('Stream loading requires explicit native checkpoint byte order')
        for entry in archive.infolist():
            if len(entry.filename.split('/')) < 2 or entry.filename.split('/')[-2] != 'data':
                continue
            if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
                raise ValueError('Stream loading requires uncompressed unencrypted tensor records')
            stream.seek(entry.header_offset)
            header = stream.read(30)
            if len(header) != 30 or header[:4] != b'PK\x03\x04':
                raise ValueError('Invalid checkpoint local ZIP header')
            name_size, extra_size = struct.unpack_from('<HH', header, 26)
            offset = entry.header_offset + 30 + name_size + extra_size
            records[offset] = (entry.file_size, entry.CRC)
        planned = []
        seen = set()
        for name, tensor in metadata.items():
            if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
                raise ValueError('Stream loading requires named tensors only')
            if tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.storage_offset() != 0 or tensor.is_complex():
                raise ValueError('Unsupported streamed tensor layout: ' + name)
            count = tensor.numel(); nbytes = count * tensor.element_size()
            offset = getattr(tensor.untyped_storage(), '_checkpoint_offset', None)
            if count and (offset is None or offset not in records or records[offset][0] != nbytes
                          or tensor.untyped_storage().nbytes() != nbytes or offset in seen):
                raise ValueError('Unsupported checkpoint tensor storage/alias: ' + name)
            if count:seen.add(offset)
            planned.append((offset if count else -1, name, tuple(tensor.shape), tensor.dtype, count, nbytes))
        # Sequential reads are friendlier than state-dict order on slow storage.
        result = {}
        for offset, name, shape, dtype, count, nbytes in sorted(planned):
            target_dtype = torch.float32 if dtype.is_floating_point else dtype
            if not count:
                result[name] = torch.empty(shape, dtype=target_dtype)
                continue
            stream.seek(offset); raw = bytearray(nbytes)
            if stream.readinto(raw) != nbytes or zlib.crc32(raw) != records[offset][1]:
                raise ValueError('Checkpoint tensor is truncated or fails CRC: ' + name)
            view = torch.frombuffer(raw, dtype=dtype, count=count).reshape(shape)
            result[name] = view.to(dtype=target_dtype, copy=True)
            del view, raw
    return result


def load_depth_pro_cpu(checkpoint, repository, stream_weights=False):
    """Build on meta, then assign the exact checkpoint tensors without random CPU weights.

    The official factory still constructs every layer and registers its hooks.
    Strict loading must populate all parameters and buffers before inference.
    No quantization, reduced model, or alternative depth network is involved.
    """
    import torch
    from torchvision.transforms import Compose, ConvertImageDtype, Normalize, ToTensor

    sys.path.insert(0, str(Path(repository) / 'src'))
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    with torch.device('meta'):
        model, _ = depth_pro.create_model_and_transforms(
            config=replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None),
            device=torch.device('meta'), precision=torch.float32)
    state = (read_streamed_fp32_state(checkpoint) if stream_weights else
             torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=True))
    model.load_state_dict(state, strict=True, assign=True)
    del state
    # The official FP32 factory copies mixed/half checkpoint tensors into FP32
    # parameters. assign=True preserves checkpoint dtype, so convert explicitly.
    model.float()
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError('Depth Pro checkpoint did not materialize the complete model')
    model.eval()
    transform = Compose([ToTensor(), Normalize([.5, .5, .5], [.5, .5, .5]),
                         ConvertImageDtype(torch.float32)])
    return model, transform


def configure_patch_batches(model, batch_size):
    """Run every original patch in smaller inference batches, retaining both hooks.

    This only changes scheduling. It does not omit image patches or change the
    network resolution, weights, patch order, or downstream decoder.
    """
    import torch
    if batch_size < 1:
        raise ValueError('Patch batch size must be positive')
    encoder = model.encoder
    patch_encoder = encoder.patch_encoder
    if getattr(patch_encoder, '_cpu_patch_batch_size', None) is not None:
        raise ValueError('Patch batching is already configured')
    original_forward = patch_encoder.forward

    def forward(this, patches):
        if torch.is_grad_enabled():
            raise RuntimeError('Patch batching is intended for inference only')
        if patches.shape[0] <= batch_size:
            return original_forward(patches)
        outputs, hook0, hook1 = [], [], []
        for part in patches.split(batch_size, dim=0):
            outputs.append(original_forward(part))
            hook0.append(encoder.backbone_highres_hook0)
            hook1.append(encoder.backbone_highres_hook1)
        encoder.backbone_highres_hook0 = torch.cat(hook0, dim=0)
        encoder.backbone_highres_hook1 = torch.cat(hook1, dim=0)
        return torch.cat(outputs, dim=0)

    patch_encoder.forward = types.MethodType(forward, patch_encoder)
    patch_encoder._cpu_patch_batch_size = batch_size


def peak_process_memory_mb():
    """OS peak resident working set; includes model, tensors, libraries and maps."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        info = Counters()
        info.cb = ctypes.sizeof(info)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            return info.PeakWorkingSetSize / (1024 ** 2)
    else:
        import resource
        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return maximum / (1024 ** 2 if sys.platform == 'darwin' else 1024)
    return None
