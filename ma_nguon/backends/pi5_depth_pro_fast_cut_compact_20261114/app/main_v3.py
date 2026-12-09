#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU Depth Pro patch-batch experiment. Results stay in RAM/stdout only.

Images, calibration and reference reports must be supplied externally. Normal
execution uses --patch-batch. --compare-batches launches fresh workers in rotated
order, so model memory from a larger batch cannot pollute another batch's RSS.
No token, selected spatial patch or solver equation is removed. The optimized
CLI defaults to per-channel dynamic INT8 on patch MLP fc1, patch Q/K/V,
patch attention output projections and image MLP fc1, batch 4, and reduced-copy
scheduling. Native compilation remains opt-in because its
incremental benefit was small and its outputs were not bitwise identical.
Use --extra-int8 none for the previous INT8 fc1-only policy, or
--mlp-precision fp32 for the floating-point model reference. Comparison commands
fix their policies explicitly; no policy is selected from an image or its GT.
Use --extra-int8 patch_qkv_image_fc1 for the preceding policy with FP32 patch
attention output projections. The default policy is global for every image.
Quantized arithmetic and performance require separate validation on ARM.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import shutil
import sys
import threading
import time

sys.dont_write_bytecode = True
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    sys.stderr.reconfigure(encoding="utf-8",errors="replace")


def scaled_focal(value,reference,size):
    if not all(math.isfinite(float(x)) and float(x)>0 for x in (value,*reference,*size)):
        raise ValueError("Focal and dimensions must be finite and positive")
    sx,sy=size[0]/reference[0],size[1]/reference[1]
    if not math.isclose(sx,sy,rel_tol=1e-6,abs_tol=1e-9):
        # Same sensor held in the other orientation: focal in pixels is rotation invariant.
        rx,ry=size[0]/reference[1],size[1]/reference[0]
        if math.isclose(rx,ry,rel_tol=1e-6,abs_tol=1e-9):return float(value)*rx
        raise ValueError("Nonuniform resize requires separate fx/fy calibration")
    return float(value)*sx


class MemorySampler:
    def __init__(self,process):
        self.process=process
        self.peak_rss=process.memory_info().rss
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.sample,daemon=True)
    def sample(self):
        while not self.stop.wait(.01):
            self.peak_rss=max(self.peak_rss,self.process.memory_info().rss)
    def __enter__(self):
        self.thread.start();return self
    def __exit__(self,*_):
        self.stop.set();self.thread.join()
        self.peak_rss=max(self.peak_rss,self.process.memory_info().rss)


def emit(prefix,value):
    print(prefix+json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)


def worker(args):
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]=str(args.threads)
    os.environ.update(USE_TF="0",USE_FLAX="0",PYTHONDONTWRITEBYTECODE="1")
    if args.patch_execution == "compile":
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        if args.compiler_cache:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(args.compiler_cache).resolve())
        if os.name == "nt" and shutil.which("cl") is None:
            from setuptools._distutils._msvccompiler import _get_vc_env
            environment = _get_vc_env("x64")
            for key in ("path", "include", "lib", "libpath"):
                if key in environment:os.environ[key.upper()] = environment[key]
            if shutil.which("cl") is None:raise RuntimeError("Inductor requires an available C++ compiler")
    if args.dependency_dir:
        dep=Path(args.dependency_dir).resolve()
        if not dep.is_dir():raise FileNotFoundError(dep)
        if os.name!="nt" and any(dep.glob("*.pyd")):
            raise ValueError("Windows dependency binaries cannot be used on ARM/Linux")
        sys.path.insert(0,str(dep))
    import psutil
    import torch
    import google_colab_v3 as core
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    prepared=[]
    for config in args.configs:
        cf,image,data,lms,size,height,_=core.read_inputs(config)
        # Per-image calibration in the config (e.g. Depth Pro FOV estimate) wins over the CLI lens.
        if data.get("camera_focal_px") is not None:
            focal=float(data["camera_focal_px"])
            source=data.get("camera_focal_source",{})
            if source.get("image_size_wh") and tuple(source["image_size_wh"])!=tuple(size):
                focal=scaled_focal(focal,source["image_size_wh"],size)
        elif args.focal_px is not None:
            focal=scaled_focal(args.focal_px,args.reference_size,size)
        else:
            raise ValueError(f"{cf.name}: no camera_focal_px in config and no --focal-px")
        prepared.append((cf,image,size,focal))
    if len({row[0] for row in prepared})!=len(prepared):
        raise ValueError("Duplicate input configurations")
    runner=core.DepthRunner("depth_pro",checkpoint=args.checkpoint,device="cpu",threads=args.threads,
                           patch_batch=args.patch_batch,depth_pro_repo=args.depth_pro_repo,skip_fov=True,
                           patch_mlp_precision=args.mlp_precision,quant_backend=args.quant_backend,
                           int8_mlp_scope=args.int8_mlp_scope,patch_execution=args.patch_execution,
                           extra_int8=args.extra_int8, patch_fc2_int8_blocks=args.patch_fc2_int8_blocks,
                           int8_fc2_chunk_rows=args.fc2_chunk_rows, fc2_float_kernel=args.fc2_float_kernel,
                           image_int8_projections=args.image_int8_projections,
                           token_merge_ratio=args.tome_ratio, token_merge_start_block=args.tome_start,
                           token_merge_protect_radius=args.tome_protect,
                           patch_policy=({"mode":"cover","k0":args.patch_k0,"k1":args.patch_k1}
                                         if args.patch_cover else None),
                           image_skip_blocks=args.image_skip_blocks,
                           low_memory_weights=not args.resident_fp32,f_opts=args.f_opts)
    process=psutil.Process()
    runner.load()
    runner.prepare_execution()
    metrics={"patch_s":0.0,"image_s":0.0,"microbatches":[],"all_fp32":True,"int8_linear_calls":0,"int8_kernel_calls":0}
    starts={}
    stages={}
    def pre(name):
        def hook(module,inputs):starts[name]=time.perf_counter()
        return hook
    def post(name,key):
        def hook(module,inputs,output):metrics[key]+=time.perf_counter()-starts.pop(name)
        return hook
    def batches(module,inputs):
        metrics["microbatches"].append(int(inputs[0].shape[0]))
        metrics["all_fp32"] &= inputs[0].dtype==torch.float32
    patch=runner.model.encoder.patch_encoder;image_encoder=runner.model.encoder.image_encoder
    handles=[patch.register_forward_pre_hook(pre("patch")),patch.register_forward_hook(post("patch","patch_s")),
             image_encoder.register_forward_pre_hook(pre("image")),image_encoder.register_forward_hook(post("image","image_s")),
             patch.blocks[0].register_forward_pre_hook(batches)]
    def int8_call(module,inputs,output):
        metrics["int8_linear_calls"]+=1
        metrics["int8_kernel_calls"]+=getattr(module,"_dynamic_kernel_invocations_last_call",1)
        assert inputs[0].dtype==torch.float32 and output.dtype==torch.float32
    if args.mlp_precision=="int8":
        from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear
        for module in runner.model.encoder.modules():
            if isinstance(module,QuantizedLinear):handles.append(module.register_forward_hook(int8_call))
    if args.profile_stages:
        def stage_pre(module,inputs):starts[id(module)]=time.perf_counter()
        def stage_post(key):
            def hook(module,inputs,output):stages[key]=stages.get(key,0.0)+time.perf_counter()-starts.pop(id(module))
            return hook
        for encoder_name,encoder in (("patch",patch),("image",image_encoder)):
            for block in encoder.blocks:
                for group,module in (("attention",block.attn),("qkv",block.attn.qkv),("attn_proj",block.attn.proj),
                                     ("mlp",block.mlp),("fc1",block.mlp.fc1),("gelu",block.mlp.act),("fc2",block.mlp.fc2)):
                    handles.extend((module.register_forward_pre_hook(stage_pre),
                                    module.register_forward_hook(stage_post(encoder_name+"_"+group))))
        original_phase=core._fp32_phase
        @contextmanager
        def timed_phase(module,half):
            start=time.perf_counter()
            with original_phase(module,half):
                stages["weights_to_fp32"]=stages.get("weights_to_fp32",0.0)+time.perf_counter()-start
                try:yield
                finally:start=time.perf_counter()
            stages["weights_to_idle"]=stages.get("weights_to_idle",0.0)+time.perf_counter()-start
        core._fp32_phase=timed_phase
    meta={"patch_batch":args.patch_batch,"mlp_precision":args.mlp_precision,"execution":runner.execution_info,
          "quantization":runner.quantization_info,"load_s":runner.load_seconds,"torch":torch.__version__,
          "threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),
          "cpu_capability":torch.backends.cpu.get_cpu_capability(),
          "original_parameter_count":runner.original_parameter_count,
          "floating_parameter_count":sum(p.numel() for p in runner.model.parameters()),
          "fov_loaded":hasattr(runner.model,"fov"),"pid":os.getpid()}
    emit("@@WORKER@@",meta)
    failures=[]
    try:
        for cf,image,size,focal in prepared:
            stages.clear()
            metrics.update(patch_s=0.0,image_s=0.0,microbatches=[],all_fp32=True,int8_linear_calls=0,int8_kernel_calls=0)
            with MemorySampler(process) as memory:
                try:
                    result=core.run_pipeline(cf,runner=runner,focal_px=focal,output_dir=False)
                except Exception as exc:  # one bad image must not end the batch
                    import traceback;traceback.print_exc()
                    failures.append(str(cf));emit("@@ERROR@@",{"config":str(cf),"image":str(image),"error":f"{type(exc).__name__}: {exc}"})
                    continue
            inference=result["run_manifest"]["depth"]
            assert sum(metrics["microbatches"])==inference["depth_pro_pyramid_patches_computed"]
            assert max(metrics["microbatches"])<=args.patch_batch and metrics["all_fp32"]
            if args.mlp_precision=="int8":
                # Skipped image blocks no longer own INT8 Linear modules: count the live ones.
                live_image=sum(isinstance(m,QuantizedLinear) for m in image_encoder.modules())
                if not runner.image_skip_blocks:
                    assert live_image==runner.quantization_info["image_linear_count"]
                assert metrics["int8_linear_calls"]==(runner.quantization_info["patch_linear_count"]*len(metrics["microbatches"])
                                                       +live_image)
            row={"config":str(cf),"image":str(image),"patch_batch":args.patch_batch,"mlp_precision":args.mlp_precision,
                 "patch_execution":args.patch_execution,
                 "extra_int8":args.extra_int8,"profile_stages_s":dict(stages),
                 "patch_fc2_int8_blocks":args.patch_fc2_int8_blocks,"fc2_chunk_rows":args.fc2_chunk_rows,
                 "fc2_float_kernel":args.fc2_float_kernel,
                 "image_int8_projections":args.image_int8_projections,
                 "token_merge":runner.execution_info["token_merge"],
                 "inflight_s":result["inflight_drone_latency_sec"],"patch_s":metrics["patch_s"],
                 "image_encoder_s":metrics["image_s"],"preprocess_s":inference["timings_s"]["preprocess"],
                 "sampled_peak_rss_bytes":memory.peak_rss,"process_memory":core.memory_metrics(),
                 "microbatches":metrics["microbatches"],"all_encoder_inputs_fp32":metrics["all_fp32"],
                 "int8_linear_calls":metrics["int8_linear_calls"],
                 "int8_kernel_calls":metrics["int8_kernel_calls"],"int8_linear_calls_are_module_invocations":True,
                 "result":result}
            emit("@@ROW@@",row)
        if failures:raise SystemExit(f"{len(failures)} image(s) failed: {failures}")
    finally:
        for handle in handles:handle.remove()
        if args.profile_stages:core._fp32_phase=original_phase


def reference_comparison(row,references):
    import numpy as np
    result=row["result"];matches=[]
    for report in references:
        for candidate in report.get("results",[]):
            old=candidate["result"]
            if old["run_manifest"]["image_sha256"]!=result["run_manifest"]["image_sha256"]:continue
            if old["focal_px"]!=result["focal_px"] or old["height_fixed_m"]!=result["height_fixed_m"]:continue
            if len(old["landmarks"])!=len(result["landmarks"]):continue
            if any(a[key]!=b[key] for a,b in zip(old["landmarks"],result["landmarks"]) for key in ("id","gps","pixel_uv")):continue
            assert old["ground_truth_evaluation_only"]==result["ground_truth_evaluation_only"]
            prior_depth=old["run_manifest"]["depth"];new_depth=result["run_manifest"]["depth"]
            for key in ("mode","backend","checkpoint_sha256","attention","focal_source",
                        "same_focal_for_metric_depth_and_geometry","fov_branch_loaded",
                        "omitted_fov_tensor_elements","depth_shape_hw","no_synthetic_features","depth_pro_conv_tile"):
                if key not in prior_depth or prior_depth[key]!=new_depth.get(key):
                    raise ValueError("Historical baseline provenance mismatch: "+key)
            if prior_depth["mode"]!="live_model_inference" or prior_depth["precision"]!="float32":
                raise ValueError("Historical accuracy baseline must be real FP32 inference")
            if not prior_depth["no_synthetic_features"]:
                raise ValueError("Synthetic reference features are not valid")
            if prior_depth.get("exact_dependency_roi")!=new_depth.get("exact_dependency_roi"):
                raise ValueError("Historical baseline uses different spatial dependencies or sampling geometry")
            delta=np.asarray(result["camera_enu_m"])-np.asarray(old["camera_enu_m"])
            increase=result["horizontal_error_m"]-old["horizontal_error_m"]
            depths=np.asarray(result["run_manifest"]["depth"]["landmark_depths_m"])
            olddepths=np.asarray(old["run_manifest"]["depth"]["landmark_depths_m"])
            matches.append({"position_difference_m":float(np.linalg.norm(delta)),
                            "max_abs_depth_difference_m":float(np.max(np.abs(depths-olddepths))),
                            "horizontal_error_increase_m":increase,"pass_2m":increase<=2.0})
    if len(matches)>1:raise ValueError("Multiple matching references")
    return matches[0] if matches else None


def benchmark(args):
    variants=args.compare_batches
    if len(set(variants))!=len(variants):raise ValueError("Duplicate batch sizes")
    if 1 not in variants:raise ValueError("Include batch 1 as the comparison reference")
    references=[json.loads(Path(path).read_text(encoding="utf-8-sig")) for path in args.baseline_reports]
    rows=[];workers=[]
    common=["--focal-px",str(args.focal_px),"--reference-size",*[str(x) for x in args.reference_size],"--threads",str(args.threads),
            "--mlp-precision",args.mlp_precision,"--quant-backend",args.quant_backend,"--int8-mlp-scope",args.int8_mlp_scope,
            "--patch-execution",args.patch_execution,"--extra-int8","none"]
    for option,key in (("--checkpoint","checkpoint"),("--depth-pro-repo","depth_pro_repo"),("--dependency-dir","dependency_dir"),("--compiler-cache","compiler_cache")):
        if getattr(args,key):common.extend((option,str(getattr(args,key))))
    total=args.repeat*len(variants)*len(args.configs)
    print(f"PLAN: {total} inferences, {args.repeat} rotated rounds, {len(variants)} batch sizes; fresh process per batch per round; no files",flush=True)
    for repeat in range(args.repeat):
        offset=repeat%len(variants)
        order=variants[offset:]+variants[:offset]
        shift=(2*repeat)%len(args.configs)
        cases=args.configs[shift:]+args.configs[:shift]
        for batch in order:
            command=[sys.executable,"-B","-u",str(Path(__file__).resolve()),*cases,*common,"--worker","--patch-batch",str(batch)]
            environment={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                                     env=environment,bufsize=1,creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            count=0
            print(f"ROUND {repeat+1}/{args.repeat} batch={batch}",flush=True)
            for line in process.stdout:
                if line.startswith("@@ROW@@"):
                    row=json.loads(line[len("@@ROW@@"):]);row["round"]=repeat+1
                    row["historical_fixed_focal_comparison"]=reference_comparison(row,references)
                    rows.append(row);count+=1
                    comparison=row["historical_fixed_focal_comparison"]
                    print(f"DONE {len(rows)}/{total} {Path(row['image']).name} batch={batch} | patch={row['patch_s']:.3f}s total={row['inflight_s']:.3f}s peakRSS={row['sampled_peak_rss_bytes']/1e9:.3f}GB | error={row['result']['horizontal_error_m']:.6f}m delta={comparison['horizontal_error_increase_m'] if comparison else None} | microbatches={row['microbatches']}",flush=True)
                elif line.startswith("@@WORKER@@"):
                    meta=json.loads(line[len("@@WORKER@@"):]);meta["round"]=repeat+1;workers.append(meta)
                    print(f"LOADED pid={meta['pid']} load={meta['load_s']:.3f}s",flush=True)
                else:
                    print(line.rstrip(),flush=True)
            if process.wait()!=0 or count!=len(args.configs):
                raise RuntimeError(f"Worker failed: batch={batch}, round={repeat+1}, completed={count}")
    import numpy as np
    per_image=[]
    aggregate=[]
    for batch in variants:
        selected=[row for row in rows if row["patch_batch"]==batch]
        comparisons=[row["historical_fixed_focal_comparison"] for row in selected]
        medians=[]
        differences=[]
        for config in args.configs:
            path=str(Path(config).resolve())
            matching=[row for row in selected if row["config"]==path]
            assert len(matching)==args.repeat
            base=[row for row in rows if row["patch_batch"]==1 and row["config"]==path]
            max_increase=max(row["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for row in matching for b in base)
            max_position=max(float(np.linalg.norm(np.asarray(row["result"]["camera_enu_m"])-np.asarray(b["result"]["camera_enu_m"]))) for row in matching for b in base)
            differences.append((max_increase,max_position))
            median=statistics.median(row["inflight_s"] for row in matching);medians.append(median)
            per_image.append({"image":Path(matching[0]["image"]).name,"patch_batch":batch,
                              "mean_inflight_s":statistics.mean(row["inflight_s"] for row in matching),"median_inflight_s":median,
                              "mean_patch_s":statistics.mean(row["patch_s"] for row in matching),
                              "inflight_trials_s":[row["inflight_s"] for row in matching],
                              "horizontal_error_m":matching[-1]["result"]["horizontal_error_m"],
                              "max_error_increase_vs_batch1_m":max_increase,"max_position_difference_vs_batch1_m":max_position})
        peak=max(max(row["sampled_peak_rss_bytes"],row["process_memory"]["peak_rss_mib"]*2**20) for row in selected)
        quality=all(c is not None and c["pass_2m"] for c in comparisons) if references else all(x[0]<=2.0 for x in differences)
        aggregate.append({"patch_batch":batch,"runs":len(selected),"mean_patch_s":statistics.mean(row["patch_s"] for row in selected),
                          "mean_inflight_s":statistics.mean(row["inflight_s"] for row in selected),
                          "sum_per_image_median_inflight_s":sum(medians),"peak_rss_bytes":peak,
                          "max_error_increase_vs_batch1_m":max(x[0] for x in differences),
                          "max_position_difference_vs_batch1_m":max(x[1] for x in differences),
                          "max_abs_error_change_vs_historical_fixed_focal_m":max(abs(c["horizontal_error_increase_m"]) for c in comparisons if c) if references else None,
                          "max_abs_depth_change_vs_historical_fixed_focal_m":max(c["max_abs_depth_difference_m"] for c in comparisons if c) if references else None,
                          "accuracy_pass":quality,"memory_under_6_decimal_GB_on_PC":peak<=6e9})
    eligible=[row for row in aggregate if row["accuracy_pass"] and row["memory_under_6_decimal_GB_on_PC"]]
    winner=min(eligible,key=lambda row:row["sum_per_image_median_inflight_s"])["patch_batch"] if eligible else None
    report={"aggregate":aggregate,"per_image":per_image,"workers":workers,"selected_batch_on_PC":winner,
            "selection_rule":"Minimum sum of per-image median total latencies among accuracy-passing, <=6GB RSS variants. Not a Pi measurement.",
            "timing_notes":"3 rounds rotated across batch sizes and image order; no discarded warm-up; fresh workers isolate memory; same CPU threads, checkpoint, preprocessing, focal and solver.",
            "runtime_sources_sha256":{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in
                                      (Path(__file__),Path(__file__).with_name("google_colab_v3.py"))}}
    emit("@@BENCHMARK@@",report)


def benchmark_mlp(args):
    """Validate one global quantization policy; never repair estimates with GT."""
    references=[json.loads(Path(path).read_text(encoding="utf-8-sig")) for path in args.baseline_reports]
    variants=["fp32","int8"]
    rows=[];workers=[];early_rejection=False
    common=["--focal-px",str(args.focal_px),"--reference-size",*[str(x) for x in args.reference_size],
            "--threads",str(args.threads),"--patch-batch",str(args.patch_batch),"--quant-backend",args.quant_backend,
            "--int8-mlp-scope",args.int8_mlp_scope,"--patch-execution",args.patch_execution,"--extra-int8","none"]
    for option,key in (("--checkpoint","checkpoint"),("--depth-pro-repo","depth_pro_repo"),("--dependency-dir","dependency_dir"),("--compiler-cache","compiler_cache")):
        if getattr(args,key):common.extend((option,str(getattr(args,key))))
    planned=args.repeat*2*len(args.configs)
    print(f"PLAN MLP: up to {planned} real inferences; fixed patch batch={args.patch_batch}; first-round accuracy gate; no files",flush=True)
    for repeat in range(args.repeat):
        order=variants if repeat%2==0 else list(reversed(variants))
        shift=(2*repeat)%len(args.configs)
        cases=args.configs[shift:]+args.configs[:shift]
        for precision in order:
            command=[sys.executable,"-B","-u",str(Path(__file__).resolve()),*cases,*common,
                     "--worker","--mlp-precision",precision]
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                                     env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},bufsize=1,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            count=0
            print(f"ROUND {repeat+1}/{args.repeat} MLP={precision}",flush=True)
            for line in process.stdout:
                if line.startswith("@@ROW@@"):
                    row=json.loads(line[len("@@ROW@@"):]);row["round"]=repeat+1
                    row["historical_fixed_focal_comparison"]=reference_comparison(row,references)
                    rows.append(row);count+=1
                    comparison=row["historical_fixed_focal_comparison"]
                    print(f"DONE {len(rows)}/{planned} {Path(row['image']).name} MLP={precision} | patch={row['patch_s']:.3f}s total={row['inflight_s']:.3f}s peakRSS={row['sampled_peak_rss_bytes']/1e9:.3f}GB | error={row['result']['horizontal_error_m']:.6f}m delta={comparison['horizontal_error_increase_m'] if comparison else None} | INT8 calls={row['int8_linear_calls']}",flush=True)
                elif line.startswith("@@WORKER@@"):
                    meta=json.loads(line[len("@@WORKER@@"):]);meta["round"]=repeat+1;workers.append(meta)
                    q=meta["quantization"]
                    print(f"LOADED MLP={precision} load={meta['load_s']:.3f}s | quantized_linears={q.get('linear_count',0)} backend={q.get('backend')} | parameter_elements={meta['original_parameter_count']}",flush=True)
                else:
                    print(line.rstrip(),flush=True)
            if process.wait()!=0 or count!=len(args.configs):
                raise RuntimeError(f"Worker failed: MLP={precision}, round={repeat+1}, completed={count}")
        # Stop redundant repetitions if ANY image violates the agreed budget.
        # Every configuration has already produced an unmodified prediction.
        current=[row for row in rows if row["mlp_precision"]=="int8" and row["round"]==repeat+1]
        for row in current:
            base=[b for b in rows if b["mlp_precision"]=="fp32" and b["config"]==row["config"]]
            if not base:raise ValueError("Missing fresh FP32 comparison")
            increase=max(row["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for b in base)
            old=row["historical_fixed_focal_comparison"]
            if increase>2.0 or (old is not None and not old["pass_2m"]):early_rejection=True
        if early_rejection:
            print("ACCURACY GATE: global INT8 MLP policy rejected; no output correction and no automatic layer/image tuning",flush=True)
            break
    import numpy as np
    aggregate=[];per_image=[]
    for precision in variants:
        selected=[r for r in rows if r["mlp_precision"]==precision]
        medians=[];changes=[]
        for config in args.configs:
            path=str(Path(config).resolve())
            matching=[r for r in selected if r["config"]==path]
            base=[r for r in rows if r["mlp_precision"]=="fp32" and r["config"]==path]
            increase=max(r["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for r in matching for b in base)
            move=max(float(np.linalg.norm(np.asarray(r["result"]["camera_enu_m"])-np.asarray(b["result"]["camera_enu_m"]))) for r in matching for b in base)
            depth_change=max(float(np.max(np.abs(np.asarray(r["result"]["run_manifest"]["depth"]["landmark_depths_m"])-
                                                          np.asarray(b["result"]["run_manifest"]["depth"]["landmark_depths_m"])))) for r in matching for b in base)
            median=statistics.median(r["inflight_s"] for r in matching);medians.append(median);changes.append(increase)
            per_image.append({"image":Path(matching[0]["image"]).name,"mlp_precision":precision,"runs":len(matching),
                              "mean_inflight_s":statistics.mean(r["inflight_s"] for r in matching),"median_inflight_s":median,
                              "mean_patch_s":statistics.mean(r["patch_s"] for r in matching),
                              "horizontal_error_m":matching[-1]["result"]["horizontal_error_m"],
                              "max_error_increase_vs_fp32_m":increase,"max_position_change_vs_fp32_m":move,
                              "max_abs_depth_change_vs_fp32_m":depth_change,"pass_2m":increase<=2.0})
        peak=max(max(r["sampled_peak_rss_bytes"],r["process_memory"]["peak_rss_mib"]*2**20) for r in selected)
        original_comparisons=[r["historical_fixed_focal_comparison"] for r in selected]
        quality=all(change<=2.0 for change in changes) and all(c is None or c["pass_2m"] for c in original_comparisons)
        aggregate.append({"mlp_precision":precision,"runs":len(selected),"mean_patch_s":statistics.mean(r["patch_s"] for r in selected),
                          "mean_inflight_s":statistics.mean(r["inflight_s"] for r in selected),
                          "sum_per_image_median_inflight_s":sum(medians),"peak_rss_bytes":peak,
                          "max_error_increase_vs_fp32_m":max(changes),"images_passing_2m":sum(change<=2.0 for change in changes),
                          "accuracy_pass":quality,"total_int8_linear_calls":sum(r["int8_linear_calls"] for r in selected),
                          "memory_under_6_decimal_GB_on_PC":peak<=6e9})
    eligible=[r for r in aggregate if r["accuracy_pass"] and r["memory_under_6_decimal_GB_on_PC"]]
    winner=min(eligible,key=lambda r:r["sum_per_image_median_inflight_s"])["mlp_precision"] if eligible else None
    emit("@@MLP_BENCHMARK@@",{"aggregate":aggregate,"per_image":per_image,"workers":workers,
          "selected_precision_on_PC":winner,"first_round_accuracy_rejection":early_rejection,
          "planned_inferences":planned,"completed_inferences":len(rows),"patch_batch":args.patch_batch,"int8_mlp_scope":args.int8_mlp_scope,
          "timing_notes":"Fresh process per mode/round; rotated execution order; no discarded warm-up. INT8 is backend-specific, not a Pi measurement.",
          "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__),Path(__file__).with_name("google_colab_v3.py"))}})


def benchmark_execution(args):
    """Compare scheduling/compilation with the same trained and quantized model."""
    variants=args.execution_variants
    if "reference" not in variants or len(set(variants))!=len(variants):
        raise ValueError("Use unique execution modes including reference")
    references=[json.loads(Path(path).read_text(encoding="utf-8-sig")) for path in args.baseline_reports]
    rows=[];workers=[];failures=[]
    common=["--focal-px",str(args.focal_px),"--reference-size",*[str(x) for x in args.reference_size],
            "--threads",str(args.threads),"--patch-batch",str(args.patch_batch),
            "--mlp-precision",args.mlp_precision,"--int8-mlp-scope",args.int8_mlp_scope,"--quant-backend",args.quant_backend,
            "--extra-int8","none"]
    for option,key in (("--checkpoint","checkpoint"),("--depth-pro-repo","depth_pro_repo"),
                       ("--dependency-dir","dependency_dir"),("--compiler-cache","compiler_cache")):
        if getattr(args,key):common.extend((option,str(getattr(args,key))))
    disabled=set()
    total=args.repeat*len(variants)*len(args.configs)
    print(f"PLAN EXECUTION: up to {total} real inferences, modes={variants}, fresh workers, no result files",flush=True)
    for repeat in range(args.repeat):
        order=variants[repeat%len(variants):]+variants[:repeat%len(variants)]
        shift=(2*repeat)%len(args.configs);cases=args.configs[shift:]+args.configs[:shift]
        for mode in order:
            if mode in disabled:continue
            command=[sys.executable,"-B","-u",str(Path(__file__).resolve()),*cases,*common,"--worker","--patch-execution",mode]
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                                     env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},bufsize=1,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            count=0;tail=[]
            print(f"ROUND {repeat+1}/{args.repeat} execution={mode}",flush=True)
            for line in process.stdout:
                if line.startswith("@@ROW@@"):
                    row=json.loads(line[len("@@ROW@@"):]);row["round"]=repeat+1
                    row["historical_fixed_focal_comparison"]=reference_comparison(row,references)
                    rows.append(row);count+=1
                    print(f"DONE {len(rows)}/{total} {Path(row['image']).name} execution={mode} | total={row['inflight_s']:.3f}s patch={row['patch_s']:.3f}s peakRSS={row['sampled_peak_rss_bytes']/1e9:.3f}GB | error={row['result']['horizontal_error_m']:.9f}m | INT8 calls={row['int8_linear_calls']}",flush=True)
                elif line.startswith("@@WORKER@@"):
                    meta=json.loads(line[len("@@WORKER@@"):]);meta["round"]=repeat+1;workers.append(meta)
                    print(f"READY mode={mode} load={meta['load_s']:.3f}s execution_setup={meta['execution']['warmup_seconds']:.3f}s graphs={meta['execution'].get('warmup_unique_graphs',0)}",flush=True)
                else:
                    tail.append(line.rstrip());tail=tail[-12:]
                    print(line.rstrip(),flush=True)
            status=process.wait()
            if status!=0 or count!=len(args.configs):
                failure={"mode":mode,"round":repeat+1,"completed_images":count,"return_code":status,"error_tail":tail}
                failures.append(failure);disabled.add(mode)
                print(f"MODE FAILED {mode}: excluded, no silent execution fallback",flush=True)
                if mode=="reference":raise RuntimeError(f"Reference failed: {failure}")
    import numpy as np
    aggregate=[];per_image=[]
    for mode in variants:
        selected=[r for r in rows if r["patch_execution"]==mode]
        if not selected:
            aggregate.append({"mode":mode,"runs":0,"status":"failed"});continue
        medians=[];changes=[];moves=[];depth_changes=[];exact=[]
        for config in args.configs:
            path=str(Path(config).resolve())
            matching=[r for r in selected if r["config"]==path]
            base=[r for r in rows if r["patch_execution"]=="reference" and r["config"]==path]
            if not matching or not base:continue
            increase=max(r["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for r in matching for b in base)
            move=max(float(np.linalg.norm(np.asarray(r["result"]["camera_enu_m"])-np.asarray(b["result"]["camera_enu_m"]))) for r in matching for b in base)
            diff=max(abs(x-y) for r in matching for b in base for x,y in zip(
                r["result"]["run_manifest"]["depth"]["landmark_depths_m"],
                b["result"]["run_manifest"]["depth"]["landmark_depths_m"]))
            equal=all(r["result"]["camera_enu_m"]==b["result"]["camera_enu_m"] and r["result"]["run_manifest"]["depth"]["landmark_depths_m"]==b["result"]["run_manifest"]["depth"]["landmark_depths_m"] for r in matching for b in base)
            median=statistics.median(r["inflight_s"] for r in matching)
            medians.append(median);changes.append(increase);moves.append(move);depth_changes.append(diff);exact.append(equal)
            per_image.append({"image":Path(matching[0]["image"]).name,"mode":mode,"runs":len(matching),
                              "mean_inflight_s":statistics.mean(r["inflight_s"] for r in matching),"median_inflight_s":median,
                              "trials_s":[r["inflight_s"] for r in matching],"mean_patch_s":statistics.mean(r["patch_s"] for r in matching),
                              "max_horizontal_error_increase_m":increase,"max_position_difference_m":move,
                              "max_abs_depth_difference_m":diff,"bitwise_equal":equal})
        peak=max(max(r["sampled_peak_rss_bytes"],r["process_memory"]["peak_rss_mib"]*2**20) for r in selected)
        previous=[r["historical_fixed_focal_comparison"] for r in selected]
        quality=len(medians)==len(args.configs) and all(c<=2.0 for c in changes) and all(c is None or c["pass_2m"] for c in previous)
        aggregate.append({"mode":mode,"runs":len(selected),"status":"failed" if mode in disabled else "complete",
                          "mean_inflight_s":statistics.mean(r["inflight_s"] for r in selected),
                          "mean_patch_s":statistics.mean(r["patch_s"] for r in selected),
                          "sum_per_image_median_inflight_s":sum(medians),"peak_rss_bytes":peak,
                          "max_horizontal_error_increase_m":max(changes),"max_position_difference_m":max(moves),
                          "max_abs_depth_difference_m":max(depth_changes),"all_bitwise_equal":all(exact),
                          "accuracy_pass":quality,"memory_under_6_decimal_GB_on_PC":peak<=6e9})
    eligible=[r for r in aggregate if r.get("status")=="complete" and r.get("accuracy_pass") and r.get("memory_under_6_decimal_GB_on_PC")]
    winner=min(eligible,key=lambda r:r["sum_per_image_median_inflight_s"])["mode"] if eligible else None
    emit("@@EXECUTION_BENCHMARK@@",{"aggregate":aggregate,"per_image":per_image,"workers":workers,"failures":failures,
         "selected_execution_on_PC":winner,"fastest_measured_execution_on_PC":winner,
         "cli_default_execution":args.patch_execution,"completed_inferences":len(rows),"planned_inferences":total,
         "compiler_timing_note":"Native compile/warmup is measured separately; compiler binaries live only in a temporary cache. Not a Pi measurement."})


class ForeignPythonWatch:
    """Flag substantial competing Python CPU work without controlling that work."""
    def __init__(self):
        self.previous={}
        self.started=time.time()
    def sample(self,ignore=()):
        import psutil
        peak=0.0;busy=[]
        for process in psutil.process_iter(["name"]):
            if process.pid in (os.getpid(),*ignore) or "python" not in (process.info["name"] or "").lower():continue
            try:
                created=process.create_time();cpu=process.cpu_times();now=time.time()
                value=cpu.user+cpu.system;key=(process.pid,created)
                previous=self.previous.get(key)
                self.previous[key]=(value,now)
                if previous is None:
                    if created<self.started:continue
                    previous=(0.0,created)
                percent=max(0.0,100*(value-previous[0])/max(now-previous[1],.001))
                peak=max(peak,percent)
                if percent>50:busy.append(process.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        return {"peak_one_core_percent":peak,"competing_pids":busy,"timing_valid":not busy}


def benchmark_projections(args):
    """Fresh workers, architectural policies, GT used only for evaluation/gating.

    No result files, per-image precision policies or prediction corrections.
    A worker batch with substantial competing Python CPU work is excluded from
    timing comparisons, while its unmodified accuracy results remain visible.
    """
    variants=args.projection_variants
    reference=args.projection_reference
    if reference not in variants or len(set(variants))!=len(variants):
        raise ValueError("Projection variants must be unique and include the selected reference policy")
    reports=[json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in args.baseline_reports]
    common=["--focal-px",str(args.focal_px),"--reference-size",*[str(n) for n in args.reference_size],
            "--threads",str(args.threads),"--patch-batch",str(args.patch_batch),"--patch-execution",args.patch_execution,
            "--int8-mlp-scope",args.int8_mlp_scope,"--quant-backend",args.quant_backend,"--worker"]
    for option,key in (("--checkpoint","checkpoint"),("--depth-pro-repo","depth_pro_repo"),("--dependency-dir","dependency_dir")):
        if getattr(args,key):common.extend((option,str(getattr(args,key))))
    if args.profile_stages:common.append("--profile-stages")
    rows=[];workers=[];failures=[];disabled=set();watch=ForeignPythonWatch();watch.sample()
    def run(mode,round_number,cases):
        quiet=0
        while quiet<3:
            time.sleep(2)
            check=watch.sample()
            quiet=quiet+1 if check["timing_valid"] else 0
            if not check["timing_valid"]:
                print(f"WAIT competing Python CPU work: {check['competing_pids']}; other jobs left untouched",flush=True)
        precision="fp32" if mode=="fp32" else "int8"
        extra="none" if mode=="fp32" else mode
        command=[sys.executable,"-B","-u",str(Path(__file__).resolve()),*cases,*common,
                 "--mlp-precision",precision,"--extra-int8",extra]
        print(f"START projection={mode} round={round_number}",flush=True)
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                                 env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"},bufsize=1,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        batch=[];tail=[];load=[]
        for line in process.stdout:
            if line.startswith("@@ROW@@"):
                row=json.loads(line[len("@@ROW@@"):]);row.update(policy=mode,round=round_number)
                if row["result"]["horizontal_error_m"] is None:raise ValueError("Accuracy benchmark requires evaluation-only ground truth")
                row["historical_fixed_focal_comparison"]=reference_comparison(row,reports)
                batch.append(row);rows.append(row);load.append(watch.sample((process.pid,)))
                print(f"DONE projection={mode} round={round_number} {Path(row['image']).name} | total={row['inflight_s']:.3f}s patch={row['patch_s']:.3f}s image={row['image_encoder_s']:.3f}s error={row['result']['horizontal_error_m']:.9f}m RAM={row['sampled_peak_rss_bytes']/1e9:.3f}GB INT8calls={row['int8_linear_calls']}",flush=True)
            elif line.startswith("@@WORKER@@"):
                meta=json.loads(line[len("@@WORKER@@"):]);meta.update(policy=mode,round=round_number);workers.append(meta)
                load.append(watch.sample((process.pid,)))
                print(f"READY projection={mode} load={meta['load_s']:.3f}s INT8linears={meta['quantization'].get('linear_count',0)}",flush=True)
            else:tail=(tail+[line.rstrip()])[-12:]
        status=process.wait();load.append(watch.sample())
        valid=all(item["timing_valid"] for item in load)
        for row in batch:
            row["timing_valid"]=valid
            row["foreign_python_peak_one_core_percent"]=max(item["peak_one_core_percent"] for item in load)
        if not valid:print(f"TIMING EXCLUDED: projection={mode} round={round_number}; competing Python CPU work detected",flush=True)
        if status or len(batch)!=len(cases):
            failures.append(dict(policy=mode,round=round_number,status=status,completed=len(batch),tail=tail));disabled.add(mode)
            print("FAILED "+json.dumps(failures[-1],ensure_ascii=False),flush=True)
            if mode in ("fp32",reference):raise RuntimeError("Required reference worker failed")
        return valid
    run("fp32",0,args.configs)
    for repetition in range(args.repeat):
        order=variants[repetition%len(variants):]+variants[:repetition%len(variants)]
        shift=(2*repetition)%len(args.configs);cases=args.configs[shift:]+args.configs[:shift]
        for mode in order:
            while mode not in disabled:
                if run(mode,repetition+1,cases):break
                print(f"RETRY projection={mode}; previous timing excluded, accuracy records retained",flush=True)
        for mode in variants:
            if mode==reference or mode in disabled:continue
            for row in (r for r in rows if r["policy"]==mode):
                controls=[b for b in rows if b["policy"] in (reference,"fp32") and b["config"]==row["config"]]
                old=row["historical_fixed_focal_comparison"]
                if any(row["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"]>2 for b in controls) or (old and not old["pass_2m"]):
                    disabled.add(mode)
                    print(f"ACCURACY GATE REJECTED {mode}; all image predictions remain unmodified",flush=True);break
        if all(mode==reference or mode in disabled for mode in variants):
            print("STOP: all additional projection policies failed; redundant repetitions skipped",flush=True)
            break
    aggregate=[];per_image=[]
    for mode in ("fp32",*variants):
        selected=[r for r in rows if r["policy"]==mode]
        if not selected:continue
        medians=[];deltas=[];deltas_fp32=[];passes=[]
        for config in args.configs:
            same=[r for r in selected if r["config"]==str(Path(config).resolve())]
            if not same:continue
            base=[b for b in rows if b["policy"]==reference and b["config"]==same[0]["config"]]
            fp32=[b for b in rows if b["policy"]=="fp32" and b["config"]==same[0]["config"]]
            delta=max(r["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for r in same for b in base)
            original=max(r["result"]["horizontal_error_m"]-b["result"]["horizontal_error_m"] for r in same for b in fp32)
            previous=[r["historical_fixed_focal_comparison"] for r in same]
            good=delta<=2 and original<=2 and all(p is None or p["pass_2m"] for p in previous)
            timed=[r for r in same if r["timing_valid"]]
            median=statistics.median(r["inflight_s"] for r in timed) if timed else None
            if median is not None:medians.append(median)
            deltas.append(delta);deltas_fp32.append(original);passes.append(good)
            per_image.append(dict(policy=mode,image=Path(same[0]["image"]).name,runs=len(same),valid_timing_runs=len(timed),
                                  trials_s=[r["inflight_s"] for r in same],timing_valid=[r["timing_valid"] for r in same],median_s=median,
                                  error_m=same[-1]["result"]["horizontal_error_m"],increase_vs_current_m=delta,
                                  increase_vs_fp32_m=original,pass_2m=good,
                                  depths_m=same[-1]["result"]["run_manifest"]["depth"]["landmark_depths_m"],
                                  position_enu=same[-1]["result"]["camera_enu_m"],
                                  deterministic=all(r["result"]["camera_enu_m"]==same[0]["result"]["camera_enu_m"] for r in same)))
        timed=[r for r in selected if r["timing_valid"]]
        keys=sorted({k for r in timed for k in r["profile_stages_s"]})
        aggregate.append(dict(policy=mode,runs=len(selected),valid_timing_runs=len(timed),
                              mean_s=statistics.mean(r["inflight_s"] for r in timed) if timed else None,
                              mean_per_image_median_s=statistics.mean(medians) if len(medians)==len(args.configs) else None,
                              mean_patch_s=statistics.mean(r["patch_s"] for r in timed) if timed else None,
                              mean_image_s=statistics.mean(r["image_encoder_s"] for r in timed) if timed else None,
                              mean_preprocess_s=statistics.mean(r["preprocess_s"] for r in timed) if timed else None,
                              peak_rss_bytes=max(max(r["sampled_peak_rss_bytes"],r["process_memory"]["peak_rss_mib"]*2**20) for r in selected),
                              profile_mean_s={k:statistics.mean(r["profile_stages_s"].get(k,0) for r in timed) for k in keys},
                              max_increase_vs_current_m=max(deltas),max_increase_vs_fp32_m=max(deltas_fp32),
                              images_pass=sum(passes),accuracy_pass=all(passes) and mode not in disabled,
                              actual_int8_calls=sum(r["int8_linear_calls"] for r in selected)))
    emit("@@PROJECTION_BENCHMARK@@",dict(aggregate=aggregate,per_image=per_image,workers=workers,failures=failures,
         reference_policy=reference,
         completed_inferences=len(rows),cpu="PC CPU; not a Raspberry Pi measurement",profile_stages=args.profile_stages,
         competing_python_threshold_one_core_percent=50,
         source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name("google_colab_v3.py"))}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs",nargs="+")
    p.add_argument("--focal-px",type=float,help="Fallback lens for configs without camera_focal_px")
    p.add_argument("--reference-size",nargs=2,type=int)
    p.add_argument("--patch-batch",type=int,default=None,help="Default 4; fast-fc2 preset defaults to 8. Validate ARM performance separately")
    p.add_argument("--fast-fc2",action="store_true",
                   help="Opt-in global policy: batch 8, all patch FC2 INT8, activation chunks of 64 rows; no image-specific settings")
    p.add_argument("--fast-cut",action="store_true",
                   help="Opt-in APPROXIMATE preset (implies --fast-fc2): --patch-cover --patch-k0 0 --patch-k1 2, "
                        "--image-skip-blocks 2..21, --resident-fp32. Validated 16/16 within +3 m (max +1.45 m) on the D6/D9 set")
    p.add_argument("--low-memory",action="store_true",
                   help="With --fast-cut: keep FP16 weight storage between phases instead of resident FP32 (~0.7 GB less RAM)")
    p.add_argument("--compare-batches",nargs="+",type=int,choices=(1,2,4))
    p.add_argument("--mlp-precision",choices=("fp32","int8"),default="int8",
                   help="Default INT8 fc1 passed the current PC cases; fp32 restores the reference")
    p.add_argument("--quant-backend",choices=("auto","x86","fbgemm","onednn","qnnpack"),default="auto")
    p.add_argument("--int8-mlp-scope",choices=("both","fc1","fc2"),default="fc1",
                   help="Default fc1: one global policy for every image/block; both failed the current accuracy budget")
    p.add_argument("--extra-int8",choices=("none","patch_qkv","image_fc1","patch_qkv_image_fc1","patch_qkv_proj_image_fc1"),default=None,
                   help="Normal default: patch_qkv_proj_image_fc1; patch_qkv_image_fc1 restores FP32 patch attn.proj. References/comparisons default to none")
    p.add_argument("--profile-stages",action="store_true",help="Measure encoder submodules and weight conversions; stdout only")
    p.add_argument("--patch-fc2-int8-blocks",nargs="*",type=int,default=[],
                   help="Experimental fixed FC2 block indices, shared across every image; default leaves FC2 FP32")
    p.add_argument("--fc2-chunk-rows",type=int,default=0,
                   help="Experimental INT8 FC2 activation row chunk size; 0 retains the standard dynamic operator")
    p.add_argument("--fc2-float-kernel",choices=("dense","mkldnn"),default="dense",
                   help="Optional packed FP32 FC2, requires build support and extra immutable weight caches")
    p.add_argument("--image-int8-projections",nargs="*",choices=("qkv","proj","fc2"),default=[],
                   help="Experimental additional image encoder Linear projections; one global policy for every frame")
    p.add_argument("--tome-ratio",type=float,default=0.0,
                   help="Opt-in token merging in the patch encoder: fraction of 577 tokens merged per block (0 = off, exact)")
    p.add_argument("--tome-start",type=int,default=0,help="First patch-encoder block that merges tokens")
    p.add_argument("--tome-protect",type=int,default=2,
                   help="Never merge tokens within this many tokens of a landmark pixel; -1 disables protection")
    p.add_argument("--patch-cover",action="store_true",
                   help="Opt-in APPROXIMATE spatial cut: compute only the nearest 384-px window(s) per landmark at level0/level1 "
                        "(+ patch 34); halo cells owned by uncomputed patches borrow the nearest computed window's real feature")
    p.add_argument("--patch-k0",type=int,default=None,help="With --patch-cover: max level0 windows (default: best one per landmark; 0 = none)")
    p.add_argument("--patch-k1",type=int,default=None,help="With --patch-cover: max level1 windows (default: best one per landmark; 0 = none)")
    p.add_argument("--image-skip-blocks",nargs="*",type=int,default=[],
                   help="Opt-in layer cut: global image-encoder block indices replaced by identity")
    p.add_argument("--resident-fp32",action="store_true",
                   help="Keep floating weights resident in FP32 (no per-image FP16<->FP32 casts); exact values, ~0.7 GB more RAM")
    p.add_argument("--no-f",action="store_true",
                   help="Disable the exact Agent F speed-ups that --fast-cut enables (chunk-parallel INT8 fc2, global ROI, lean decode)")
    p.add_argument("--compare-projections",action="store_true",help="Compare global INT8 policies with fresh FP32/current controls; stdout only")
    p.add_argument("--projection-variants",nargs="+",choices=("none","patch_qkv","image_fc1","patch_qkv_image_fc1","patch_qkv_proj_image_fc1"),
                   default=["none","patch_qkv","image_fc1","patch_qkv_image_fc1"])
    p.add_argument("--projection-reference",choices=("none","patch_qkv","image_fc1","patch_qkv_image_fc1","patch_qkv_proj_image_fc1"),
                   default="none",help="Global reference policy for projection comparisons; must occur in projection-variants")
    p.add_argument("--compare-mlp-precision",action="store_true",help="Compare FP32 and INT8 at the same patch batch, stdout only")
    p.add_argument("--patch-execution",choices=("reference","selected","compile"),default="selected",
                   help="Default selected preserves exact outputs with less copying; compile is an opt-in FP32-tail optimization")
    p.add_argument("--compare-execution",action="store_true",help="Compare original scheduling, reduced copying and compiled float tails; stdout only")
    p.add_argument("--execution-variants",nargs="+",choices=("reference","selected","compile"),default=["reference","selected","compile"])
    p.add_argument("--compiler-cache",help="Temporary directory for native compiler kernels, not result files")
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--checkpoint")
    p.add_argument("--depth-pro-repo")
    p.add_argument("--dependency-dir")
    p.add_argument("--baseline-reports",nargs="*",default=[])
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.fast_cut:
        if args.patch_cover or args.patch_k0 is not None or args.patch_k1 is not None or args.image_skip_blocks or args.tome_ratio:
            p.error("fast-cut fixes its own patch/image cuts; token merging with it failed validation (d6 (9) +42 m)")
        # One global policy for every frame; selected on d6 (1)-(6), confirmed on the other 10 images.
        args.fast_fc2=True
        args.patch_cover,args.patch_k0,args.patch_k1=True,0,2
        args.image_skip_blocks=list(range(2,22))
        args.resident_fp32=not args.low_memory
    elif args.low_memory:
        p.error("--low-memory only modifies --fast-cut")
    # Agent F exact speed-ups, part of fast-cut: chunk-parallel INT8 fc2, global-feature ROI, lean JPEG decode.
    # Identical depths on all 16 images (x86); --no-f is the fallback if chunk-parallel INT8 misbehaves elsewhere.
    args.f_opts={"chunk_pool":args.threads,"roi_global":True,"lean_io":True} if args.fast_cut and not args.no_f else {}
    if args.patch_batch is None:
        args.patch_batch=8 if args.fast_fc2 else 4
    if args.fast_fc2:
        if (args.patch_batch!=8 or args.patch_fc2_int8_blocks or args.fc2_chunk_rows or args.image_int8_projections or args.fc2_float_kernel!="dense"
                or args.mlp_precision!="int8" or args.int8_mlp_scope!="fc1" or args.patch_execution!="selected"
                or args.extra_int8 not in (None,"patch_qkv_proj_image_fc1")
                or any((args.compare_batches,args.compare_mlp_precision,args.compare_execution,args.compare_projections))):
            p.error("fast-fc2 requires selected INT8 fc1/current projections and no conflicting experiment options")
        # Fixed trained architecture, common to every frame. Explicit options
        # below reproduce this policy without any preset or dataset names.
        args.patch_fc2_int8_blocks=list(range(24))
        args.fc2_chunk_rows=64
    if args.extra_int8 is None:
        comparison=any((args.compare_batches,args.compare_mlp_precision,args.compare_execution,args.compare_projections))
        args.extra_int8=("patch_qkv_proj_image_fc1" if args.mlp_precision=="int8" and args.int8_mlp_scope=="fc1"
                         and args.patch_execution=="selected" and not comparison else "none")
    if args.repeat<1 or args.threads<1 or args.patch_batch<1:p.error("repeat/threads/patch-batch must be positive")
    fc2_experiment=bool(args.patch_fc2_int8_blocks or args.fc2_chunk_rows or args.fc2_float_kernel!="dense" or args.image_int8_projections)
    if args.fc2_chunk_rows<0 or (args.fc2_chunk_rows and not (args.patch_fc2_int8_blocks or args.int8_mlp_scope in ("both","fc2") or "fc2" in args.image_int8_projections)):
        p.error("FC2 chunk rows must be nonnegative and require an INT8 FC2 policy")
    if fc2_experiment and ((args.mlp_precision!="int8" and (args.patch_fc2_int8_blocks or args.fc2_chunk_rows or args.image_int8_projections)) or args.patch_execution=="compile" or
                          any((args.compare_batches,args.compare_mlp_precision,args.compare_execution,args.compare_projections))):
        p.error("FC2 experiments require a direct noncompiled INT8 run; compare independent workers externally")
    if args.extra_int8!="none" and (args.mlp_precision!="int8" or args.compare_batches or args.compare_mlp_precision or args.compare_execution or args.compare_projections):
        p.error("Extra INT8 requires a direct INT8 worker run; compare independent workers externally")
    if args.profile_stages and (args.patch_execution=="compile" or args.compare_batches or args.compare_mlp_precision or args.compare_execution):
        p.error("Stage profiling requires a direct non-compiled worker run")
    if (args.focal_px is None)!=(args.reference_size is None):
        p.error("--focal-px and --reference-size must be given together")
    if args.focal_px is not None:
        scaled_focal(args.focal_px,args.reference_size,args.reference_size)
    elif any((args.compare_batches,args.compare_mlp_precision,args.compare_execution,args.compare_projections)):
        p.error("Comparison experiments require --focal-px and --reference-size")
    if args.patch_execution=="compile" and (args.mlp_precision!="int8" or args.int8_mlp_scope!="fc1" or args.compare_mlp_precision):
        p.error("Compiled execution requires fixed INT8 fc1; use reference/selected for the MLP-precision comparison")
    if args.compare_projections and (args.patch_execution=="compile" or args.mlp_precision!="int8"):
        p.error("Projection comparison requires noncompiled CPU INT8 execution")
    if sum(bool(x) for x in (args.compare_batches,args.compare_mlp_precision,args.compare_execution,args.compare_projections))>1:p.error("Choose one comparison experiment")
    if args.compare_projections and not args.worker:
        benchmark_projections(args)
    elif args.compare_execution and not args.worker:
        benchmark_execution(args)
    elif args.compare_mlp_precision and not args.worker:
        benchmark_mlp(args)
    elif args.compare_batches and not args.worker:
        benchmark(args)
    else:
        worker(args)


if __name__=="__main__":
    main()
