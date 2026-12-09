"""Opt-in batch pipelining: compute the NEXT image's Depth Pro queries while the current
image finishes its geometry, selection and file writes.

Exactness: the prefetch runs the same functions as FastCutRuntime.infer on the same inputs
(reduced JPEG decode of the same file bytes, same normalisation, same compact query support,
same evaluate_fast_cut_support, same model and kernels). When the request reaches infer, the
unchanged infer body runs with the decode and network call answered from the prefetch, after
checking that image SHA-256, landmark pixels, focal and size are identical. Any mismatch or
prefetch error -> the normal sequential computation (counted in .fallbacks). Depth is still
computed fresh for every image; nothing is reused between images.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib, sys, time
import numpy as np


class DepthPrefetch:
    def __init__(self, pipe):
        self.pipe = pipe; self.pool = None; self.pending = None; self.next_job = None
        self.used = 0; self.fallbacks = 0; self.submitted = 0; self.last = None; self.prev = None

    # ---- prefetch (worker thread)
    def _compute(self, job):
        import torch
        import thu_vien.depth_pro_fast_cut as fc
        from .depth_pro_compact_planning import compact_depth_support
        started = time.perf_counter()
        runtime = self.pipe.runtime; core = sys.modules['google_colab_v3']
        data = open(job['image'], 'rb').read(); sha = hashlib.sha256(data).hexdigest()
        width, height = job['size']
        focal = float(job['focal']) * width / tuple(job['size'])[0]  # same expression as infer with reference_size = size
        pixels = np.array([[l['pixel']['u'], l['pixel']['v']] for l in job['landmarks']])
        support = compact_depth_support(pixels, (width, height), physical_views=1)
        decoded = core._decode_depth_pro(BytesIO(data), lean=True)
        tensor = torch.from_numpy(decoded[0]).permute(2, 0, 1).float() / 255.; tensor = (tensor - .5) / .5
        with torch.inference_mode():
            out = fc.evaluate_fast_cut_support(runtime.backend.runner, tensor, support, (width, height), focal, pixels)
        for key in ('backbone_highres_hook0', 'backbone_highres_hook1'):
            if hasattr(runtime.model.encoder, key): delattr(runtime.model.encoder, key)
        return {'sha': sha, 'pixels': pixels, 'focal': focal, 'size': (width, height), 'decoded': decoded, 'out': out,
                'seconds': time.perf_counter() - started, 'finished': time.perf_counter()}

    def _submit(self, job):
        self.pending = (job, self.pool.submit(self._compute, job)); self.submitted += 1

    # ---- request side
    def __enter__(self):
        import thu_vien.depth_pro_fast_cut as fc
        runtime = self.pipe.runtime; core = sys.modules['google_colab_v3']
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='depth-prefetch')
        self.prev = vars(runtime).get('infer'); inner = runtime.infer

        def infer(rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash, view_names=('original',), **options):
            pending, self.pending = self.pending, None
            hit = None
            if pending is not None:
                t = time.perf_counter()
                try: hit = pending[1].result()
                except Exception: hit = None
                wait = time.perf_counter() - t
                width, height = rgb.shape[1], rgb.shape[0]
                ok = (hit is not None and hit['sha'] == image_hash and hit['size'] == (width, height)
                      and hit['focal'] == runtime.focal_reference * width / runtime.reference_size[0]
                      and np.array_equal(hit['pixels'], np.asarray(options.get('sparse_landmark_pixels'))))
                if not ok: hit = None
                self.last = {'prefetch_used': ok, 'main_thread_wait_s': wait, 'prefetch_seconds': None if hit is None else hit['seconds']}
            else:
                self.last = {'prefetch_used': False}
            if hit is None:
                if pending is not None: self.fallbacks += 1
                result = inner(rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash, view_names, **options)
            else:
                saved = core._decode_depth_pro, fc.evaluate_fast_cut_support
                core._decode_depth_pro = lambda *a, **k: hit['decoded']
                fc.evaluate_fast_cut_support = lambda *a, **k: hit['out']
                try: result = inner(rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash, view_names, **options)
                finally: core._decode_depth_pro, fc.evaluate_fast_cut_support = saved
                self.used += 1
            if self.next_job is not None:  # depth of this image is done: start the next one now
                job, self.next_job = self.next_job, None; self._submit(job)
            return result
        runtime.infer = infer
        return self

    def __exit__(self, *exc):
        if self.pending is not None:
            try: self.pending[1].result()
            except Exception: pass
            self.pending = None
        runtime = self.pipe.runtime
        if self.prev is None: vars(runtime).pop('infer', None)
        else: runtime.infer = self.prev
        self.pool.shutdown(wait=True)
