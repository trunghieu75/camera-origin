"""Opt-in: compute the automatic Up estimate in a worker thread while Depth Pro runs.

The Up estimate under the locked-focal context depends only on the decoded RGB array and the
supplied focal (LockedFocalGeometryContext.vertical ignores the focal argument and uses the
supplied one). It does not read depth. So the same call can be started when depth inference
starts; the main thread later receives exactly that call's result (same function, same RGB object).
If the expected locked wrapper is not active, nothing is overlapped (plain sequential call).
Exceptions from the worker are re-raised at the original call site.
"""
from concurrent.futures import ThreadPoolExecutor
import time

LOCKED_QUALNAME = 'LockedFocalGeometryContext.__enter__.<locals>.vertical'


class ParallelVertical:
    def __init__(self, pipe):
        self.pipe = pipe; self.pool = None; self.overlapped = 0; self.sequential = 0; self.last = None

    def __enter__(self):
        import run_autonomous as app
        self.last = None
        runtime = self.pipe.runtime; self.prev = vars(runtime).get('infer'); original_infer = runtime.infer  # chains with other wrappers
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='up-estimate')

        def infer(rgb, *args, **kwargs):
            vertical = app.automatic_vertical
            if getattr(vertical, '__qualname__', '') != LOCKED_QUALNAME:
                self.sequential += 1; return original_infer(rgb, *args, **kwargs)
            started = time.perf_counter()
            future = self.pool.submit(lambda: (vertical(rgb, None), time.perf_counter()))

            def waiter(rgb2, focal2):
                app.automatic_vertical = vertical  # one use only
                if rgb2 is not rgb:  # unexpected caller: wait for the worker, then compute sequentially
                    future.exception(); return vertical(rgb2, focal2)
                t = time.perf_counter(); value, finished = future.result()
                self.last = {'up_thread_seconds': finished - started, 'main_thread_wait_s': time.perf_counter() - t}
                return value
            app.automatic_vertical = waiter
            self.overlapped += 1
            try:
                return original_infer(rgb, *args, **kwargs)
            except BaseException:
                app.automatic_vertical = vertical; future.exception(); raise
        runtime.infer = infer
        return self

    def __exit__(self, *exc):
        if self.prev is None: vars(self.pipe.runtime).pop('infer', None)
        else: self.pipe.runtime.infer = self.prev
        self.pool.shutdown(wait=True)
