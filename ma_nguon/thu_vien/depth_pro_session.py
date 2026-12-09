"""Explicit CPU model lifetime across independent image requests, not depth caching."""
from pathlib import Path
import threading


class DepthProCpuSession:
    """One model, fixed options, serial requests; no images/results are stored here.

    Each lease must enclose the complete inference request. A failed request
    invalidates the model rather than reusing possibly incomplete wrappers.
    The checkpoint is still hashed by the caller before every image.
    """
    def __init__(self, loader=None):
        if loader is None:
            from .depth_pro_cpu import load_depth_pro_cpu
            loader = load_depth_pro_cpu
        self._loader = loader
        self._lock = threading.Lock()
        self._leased = False
        self._owner = None
        self._bundle = None
        self._key = None
        self.model_load_count = 0
        self.request_count = 0

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('CPU model session cannot process concurrent/reentrant requests')
        self._leased = True
        self._owner = threading.get_ident()
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is not None:self._discard_bundle()
        finally:
            self._owner = None
            self._leased = False
            self._lock.release()

    def _discard_bundle(self):
        bundle=self._bundle
        self._bundle=self._key=None
        if bundle is not None:
            model,_=bundle
            runtime=getattr(model,'_openvino_grouped_runtime',None)
            if runtime is not None:
                runtime.close()
                delattr(model,'_openvino_grouped_runtime')

    def get(self, checkpoint, repository, checkpoint_sha256, options):
        if not self._leased or self._owner != threading.get_ident():
            raise RuntimeError('Hold a session lease before requesting its model')
        if (not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64
                or any(c not in '0123456789abcdef' for c in checkpoint_sha256)):
            raise ValueError('Verified lowercase checkpoint SHA256 required')
        key = (str(Path(checkpoint).resolve()), str(Path(repository).resolve()),
               checkpoint_sha256, tuple(sorted(options.items())))
        reused = self._bundle is not None
        if reused and key != self._key:
            raise ValueError('Cannot change checkpoint, repository or runtime options within a CPU session')
        if not reused:
            self._bundle = self._loader(checkpoint, repository)
            self._key = key
            self.model_load_count += 1
        model, transform = self._bundle
        # Per-view execution plans must be rebuilt from this image's pixels.
        if hasattr(model, '_local_decoder_plan'):
            model._local_decoder_plan = None
        if hasattr(model.encoder.patch_encoder, '_sparse_patch_indices'):
            model.encoder.patch_encoder._sparse_patch_indices = None
        self.request_count += 1
        return model, transform, reused

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Cannot close CPU model session during a request')
        try:
            self._discard_bundle()
        finally:
            self._lock.release()

    def clear_image_state(self):
        if not self._leased or self._owner != threading.get_ident():
            raise RuntimeError('Hold a session lease before clearing image state')
        if self._bundle is None:
            return
        model,_=self._bundle
        if hasattr(model,'_local_decoder_plan'):
            model._local_decoder_plan=None
        encoder=model.encoder
        for name in ('backbone_highres_hook0','backbone_highres_hook1'):
            if hasattr(encoder,name):delattr(encoder,name)
        if hasattr(encoder.patch_encoder,'_sparse_patch_indices'):
            encoder.patch_encoder._sparse_patch_indices=None
