"""Batch-scoped SHA-256 reuse for one resident model, with content bookends.

Each hit checks path, file identity, size, mtime and ctime. Full content is hashed
before model loading and after the session; outputs remain provisional until
finish succeeds. This never caches neural predictions or hashes arbitrary inputs.
"""
from pathlib import Path
import time


class VerifiedCheckpointSession:
    def __init__(self,path,digest):
        self.requested_path=Path(path).absolute();self.path=self.requested_path.resolve(strict=True)
        self.original_digest=digest;self.hits=0;self.closed=False;self.final_audit=None
        self.identity=self._identity();started=time.perf_counter()
        self.sha256=digest(self.path);self.initial_hash_seconds=time.perf_counter()-started
        self._check()

    def _identity(self):
        if self.requested_path.resolve(strict=True)!=self.path:
            raise RuntimeError('Checkpoint path changed during the resident-model session')
        s=self.path.stat()
        if not self.path.is_file():raise RuntimeError('Checkpoint is not a regular file')
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def _check(self):
        if self._identity()!=self.identity:
            raise RuntimeError('Checkpoint identity or metadata changed; resident-model results are invalid')

    def digest(self,path):
        current=Path(path)
        requested=current.absolute()==self.requested_path
        resolved=current.resolve()==self.path
        if not (requested or resolved):return self.original_digest(path)
        if self.closed:raise RuntimeError('Checkpoint verification session has ended')
        self._check();self.hits+=1;return self.sha256

    def finish(self):
        if self.closed:
            if self.final_audit is None:raise RuntimeError('Previous checkpoint verification failed')
            return self.final_audit
        self.closed=True;self._check();started=time.perf_counter()
        final=self.original_digest(self.path);elapsed=time.perf_counter()-started;self._check()
        if final!=self.sha256:
            raise RuntimeError('Checkpoint content changed; batch outputs must not be accepted')
        self.final_audit={'verified':True,'checkpoint_sha256':self.sha256,'final_checkpoint_sha256':final,
            'checkpoint_path':str(self.path),'initial_hash_seconds':self.initial_hash_seconds,
            'final_hash_seconds':elapsed,'cached_checkpoint_hash_uses':self.hits,
            'full_checkpoint_content_hashes':2,'metadata_checked_for_every_use':True,
            'identity_fields':['device','inode','size','mtime_ns','ctime_ns'],
            'other_files_hashed_normally':True,'neural_results_cached':False,
            'scope':'One resident-model session only; initial/final content hashes outside per-image timers',
            'provisional_outputs_until_final_verification':True}
        return self.final_audit
