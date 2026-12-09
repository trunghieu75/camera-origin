"""Request/session overhead reductions with unchanged inputs, depth and geometry.

1. SessionSourceDigest: Python source files of this project are hashed once per
   resident-model session; every later use checks path + (dev, inode, size,
   mtime_ns, ctime_ns) and the session ends with a full content re-hash of every
   cached source.  Images, configs, checkpoints and per-request output files are
   NOT cached (checkpoint keeps its own verified session).  Same pattern as
   verified_checkpoint_session.py; outputs stay provisional until finish().
2. OrientedSizeOnly: callers that only read ``ImageOps.exif_transpose(im).size``
   (allow-listed by source file) receive the EXIF-oriented size without a full
   JPEG decode.  The one real decode in run_autonomous.run is untouched; its
   oriented size is checked against every size-only answer of the request.
3. Imports used during a request are loaded once at session start, and
   long-lived objects are moved out of the cyclic GC generations with
   gc.freeze() after model loading, so the existing per-request gc.collect()
   only scans request objects.  The gc.collect() call itself is retained.

No depth, vertical, geometry or selection value is cached between images.
"""
from pathlib import Path
import gc
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
_SWAP={5,6,7,8}


class SessionSourceDigest:
    def __init__(self,original):
        self.original=original;self.cache={};self.hits=0;self.misses=0;self.closed=False;self.final=None

    @staticmethod
    def _identity(path):
        s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def _is_source(self,path):
        try:resolved=Path(path).resolve()
        except OSError:return None
        if resolved.suffix!='.py':return None
        try:rel=resolved.relative_to(ROOT)
        except ValueError:return None
        if rel.parts and rel.parts[0] in ('outputs','inputs','exports','runs','tmp','output'):return None
        return resolved

    def __call__(self,path):
        source=self._is_source(path)
        if source is None:return self.original(path)
        if self.closed:raise RuntimeError('Source digest session has ended')
        identity=self._identity(source);hit=self.cache.get(source)
        if hit is not None:
            if hit[0]!=identity:raise RuntimeError('Source file changed during resident session: '+str(source))
            self.hits+=1;return hit[1]
        value=self.original(source);self.misses+=1
        if self._identity(source)!=identity:raise RuntimeError('Source file changed while hashing: '+str(source))
        self.cache[source]=(identity,value);return value

    def finish(self):
        if self.final is not None:return self.final
        self.closed=True;started=time.perf_counter();changed=[]
        for source,(identity,value) in self.cache.items():
            if self._identity(source)!=identity or self.original(source)!=value:changed.append(str(source))
        self.final={'verified':not changed,'changed_sources':changed,'cached_source_files':len(self.cache),
            'cached_uses':self.hits,'full_hashes_at_first_use':self.misses,'full_rehash_at_session_end':len(self.cache),
            'final_rehash_seconds':time.perf_counter()-started,
            'scope':'Project .py sources only; images/configs/checkpoint/output files hashed as before'}
        if changed:raise RuntimeError('Source files changed during session; outputs must not be accepted')
        return self.final


class _OrientedSize:
    """Only `.size` is allowed; anything else is an error (never silently decoded)."""
    __slots__=('size',)
    def __init__(self,size):self.size=size
    def __getattr__(self,name):raise AttributeError('Size-only EXIF proxy: '+name)


class OrientedSizeOnly:
    ALLOWED=('run_camera_origin_oriented.py','depth_pro_locked_single_view.py')

    def __enter__(self):
        from PIL import ImageOps
        self.module=ImageOps;self.original=ImageOps.exif_transpose;self.answers=[];self.decoded=[]
        allowed=self.ALLOWED;original=self.original;answers=self.answers;decoded=self.decoded
        def exif_transpose(image,*args,**kwargs):
            caller=Path(sys._getframe(1).f_code.co_filename).name
            if caller in allowed and not args and not kwargs:
                orientation=int(image.getexif().get(274,1) or 1)
                w,h=image.size;size=(h,w) if orientation in _SWAP else (w,h)
                answers.append((caller,str(getattr(image,'filename','')),size));return _OrientedSize(size)
            result=original(image,*args,**kwargs)
            decoded.append((caller,str(getattr(image,'filename','')),result.size));return result
        ImageOps.exif_transpose=exif_transpose
        return self

    def check(self):
        """Every size-only answer must equal the request's real oriented decode size."""
        real={(Path(f).resolve(),s) for c,f,s in self.decoded if c=='run_autonomous.py' and f}
        files={f for f,_ in real}
        for caller,f,size in self.answers:
            if Path(f).resolve() not in files or (Path(f).resolve(),size) not in real:
                raise RuntimeError('Size-only EXIF answer not confirmed by the real decode: '+caller)
        return {'size_only_answers':len(self.answers),'full_decodes':len(self.decoded),'confirmed_by_real_decode':True}

    def __exit__(self,*args):
        self.module.exif_transpose=self.original


def preload_request_modules():
    """Import modules a request needs (cv2, geometry, V3) before timing starts."""
    started=time.perf_counter()
    import cv2  # noqa: F401  (automatic vertical)
    from thu_vien import (automatic_vertical_batched,locked_focal_geometry,guarded_origin_pipeline,  # noqa: F401
        guarded_origin_selection,team_v3_range_calibration,v3_quality_selection,origin_input_sensitivity,
        anchored_depth_sampling,depth_pro_query_support,pose_acceptance,oriented_origin_selection,
        low_confidence_origin_selection,noise_budget_origin_selection,depth_pro_compact_planning,
        fast_request_geometry,landmark_quality)
    import run_autonomous_batch,run_camera_origin_oriented  # noqa: F401
    return time.perf_counter()-started


def freeze_long_lived_objects():
    started=time.perf_counter();gc.collect();gc.freeze()
    return {'gc_frozen_objects':gc.get_freeze_count(),'seconds':time.perf_counter()-started}
