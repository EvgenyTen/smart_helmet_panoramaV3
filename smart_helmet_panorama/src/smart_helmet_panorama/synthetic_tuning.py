"""Validation-only post-training tuning and one locked held-out test evaluation."""
from __future__ import annotations
import json
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import load_yaml,save_yaml
from .dataset import discover_captures
from .reconstruction import reconstruct
from .synthetic_experiment import METHOD_LABELS,_masked_quality,_reference


def candidates(base: dict) -> list[tuple[str,dict]]:
    values=[
      ("V0 original proposed",1.5,None,1.0,"multiband",4,True,(.5,2.0),0),
      ("V1 conservative feather",2.0,3.0,.25,"feather",1,False,(.98,1.02),9),
      ("V2 higher threshold feather",3.0,3.0,.25,"feather",1,False,(.98,1.02),15),
      ("V3 maximum threshold feather",5.0,2.0,.20,"feather",1,False,(.98,1.02),21),
      ("V4 limited multiband L1",3.0,3.0,.25,"multiband",1,False,(.98,1.02),9),
      ("V5 limited multiband L2",3.0,3.0,.25,"multiband",2,False,(.98,1.02),15),
      ("V6 limited gain multiband",3.0,3.0,.25,"multiband",1,True,(.98,1.02),9),
    ]
    result=[]
    for name,threshold,maximum,strength,blend,levels,photo,gains,seam in values:
        cfg=deepcopy(base); cfg.update({"residual_threshold_px":threshold,"maximum_correction_magnitude_px":maximum,
            "local_warp_strength":strength,"blend":blend,"multiband_levels":levels,"seam_width_px":seam})
        cfg["photometric"]={"enabled":photo,"per_channel":True,"gain_limits":list(gains)}
        result.append((name,cfg))
    return result


def _captures_for(split_name: str):
    frame=pd.read_csv("artifacts/synthetic/metrics/dataset_split.csv"); ids=set(frame.loc[frame.split==split_name,"capture_id"])
    return [c for c in discover_captures("data/synthetic") if c.capture_id in ids]


def tune_on_validation(force: bool=False) -> tuple[dict,pd.DataFrame]:
    out=Path("artifacts/synthetic/tuning"); out.mkdir(parents=True,exist_ok=True); raw_path=out/"validation_candidate_raw.csv"
    checkpoint=torch.load("artifacts/synthetic/checkpoints/best_model.pt",map_location="cpu",weights_only=False)
    if int(checkpoint["epoch"])!=13: raise RuntimeError(f"Expected locked best checkpoint epoch 13, found {checkpoint['epoch']}")
    base=load_yaml("configs/synthetic_reconstruction.yaml"); captures=_captures_for("validation")
    if raw_path.exists() and not force: raw=pd.read_csv(raw_path)
    else:
        rows=[]
        for ci,(name,cfg) in enumerate(candidates(base),1):
            print(f"Validation candidate {ci}/7: {name}",flush=True)
            for capture in captures:
                ref,mask=_reference(capture,cfg); result=reconstruct(capture.path,cfg,"proposed",ref); ssim,psnr=_masked_quality(result.panorama,ref,mask)
                rows.append({"candidate":name,"scene_id":capture.metadata["scene_id"],"capture_id":capture.capture_id,
                    "ssim":ssim,"psnr_db":psnr,"runtime_ms":result.metrics["runtime_ms"],"alignment_error_px":result.metrics["alignment_error_px"],
                    "ai_activation_rate":result.metrics["ai_activation_rate"],"seam_error":result.metrics["seam_photometric_difference"]})
            pd.DataFrame(rows).to_csv(raw_path,index=False)
        raw=pd.DataFrame(rows)
    summary=raw.groupby("candidate").agg(ssim_mean=("ssim","mean"),ssim_std=("ssim","std"),psnr_db_mean=("psnr_db","mean"),
        alignment_error_px_mean=("alignment_error_px","mean"),runtime_ms_mean=("runtime_ms","mean"),ai_activation_rate_mean=("ai_activation_rate","mean"),validation_captures=("capture_id","nunique")).reset_index()
    order={name:i for i,(name,_) in enumerate(candidates(base))}; summary["candidate_order"]=summary.candidate.map(order); summary=summary.sort_values("candidate_order")
    # Selection criterion is fixed before looking at the held-out test set.
    selected=summary.sort_values(["ssim_mean","psnr_db_mean"],ascending=False).iloc[0]
    locked=deepcopy(dict(candidates(base)[order[selected.candidate]][1])); locked["selection"]={"split":"validation","criterion":"highest mean SSIM, PSNR tie-break","candidate":selected.candidate,"best_checkpoint_epoch":13,"test_used_for_selection":False}
    save_yaml(locked,out/"locked_reconstruction_config.yaml"); summary["selected"]=summary.candidate.eq(selected.candidate); summary.to_csv(out/"validation_candidate_summary.csv",index=False)
    _validation_figure(summary,out/"validation_tuning_comparison.png")
    return locked,summary


def _validation_figure(frame,path):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8)); x=np.arange(len(frame)); labels=[v.split()[0] for v in frame.candidate]
    axes[0].bar(x,frame.ssim_mean,color=np.where(frame.selected,"#2d8a55","#3976a8")); axes[0].set(xticks=x,xticklabels=labels,ylabel="Mean validation SSIM",title="Validation-only parameter selection"); axes[0].grid(axis="y",alpha=.25)
    axes[1].bar(x,frame.psnr_db_mean,color=np.where(frame.selected,"#2d8a55","#3976a8")); axes[1].set(xticks=x,xticklabels=labels,ylabel="Mean validation PSNR (dB)",title="Synthetic reference quality"); axes[1].grid(axis="y",alpha=.25)
    fig.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)


def locked_test_evaluation(locked: dict, force: bool=False) -> pd.DataFrame:
    out=Path("artifacts/synthetic/tuning"); raw_path=out/"balanced_test_raw.csv"
    if raw_path.exists() and not force: return pd.read_csv(raw_path)
    base=load_yaml("configs/synthetic_reconstruction.yaml"); validation=_captures_for("validation"); tests=_captures_for("test")
    methods=["mapping","orb","pretrained_ai","proposed"]
    print("Balanced timing warm-up on one validation capture (excluded from statistics)",flush=True)
    warm=validation[0]
    for method in methods:
        cfg=locked if method=="proposed" else base; ref,_=_reference(warm,cfg); reconstruct(warm.path,cfg,method,ref)
    rows=[]
    for index,capture in enumerate(tests):
        order=methods[index%len(methods):]+methods[:index%len(methods)]
        print(f"Locked test {index+1}/{len(tests)}; order={','.join(order)}",flush=True)
        for order_index,method in enumerate(order):
            cfg=locked if method=="proposed" else base; ref,mask=_reference(capture,cfg); result=reconstruct(capture.path,cfg,method,ref); ssim,psnr=_masked_quality(result.panorama,ref,mask)
            rows.append({"scene_id":capture.metadata["scene_id"],"capture_id":capture.capture_id,"method":method,"execution_order":order_index+1,
                "ssim":ssim,"psnr_db":psnr,"alignment_error_px":result.metrics["alignment_error_px"],"seam_error":result.metrics["seam_photometric_difference"],
                "runtime_ms":result.metrics["runtime_ms"],"ai_activation_rate":result.metrics["ai_activation_rate"],
                **{k:v for k,v in result.metrics.items() if k.endswith("_time_ms")}})
    raw=pd.DataFrame(rows); raw.to_csv(raw_path,index=False)
    summary=raw.groupby("method").agg(ssim_mean=("ssim","mean"),ssim_std=("ssim","std"),psnr_db_mean=("psnr_db","mean"),psnr_db_std=("psnr_db","std"),alignment_error_px_mean=("alignment_error_px","mean"),runtime_ms_mean=("runtime_ms","mean"),runtime_ms_median=("runtime_ms","median"),runtime_ms_std=("runtime_ms","std"),ai_activation_rate_mean=("ai_activation_rate","mean"),test_captures=("capture_id","nunique")).reset_index(); summary["Method"]=summary.method.map(METHOD_LABELS); summary.to_csv(out/"balanced_test_summary.csv",index=False)
    original=pd.read_csv("artifacts/synthetic/metrics/quality_comparison.csv"); tuned=summary[summary.method=="proposed"].iloc[0]
    comparison=pd.DataFrame([{"result":"Original Proposed","ssim":original.loc[original.method=="proposed","ssim_mean"].iloc[0],"psnr_db":original.loc[original.method=="proposed","psnr_db_mean"].iloc[0],"alignment_error_px":original.loc[original.method=="proposed","alignment_error_px_mean"].iloc[0],"runtime_ms":original.loc[original.method=="proposed","runtime_ms_mean"].iloc[0],"ai_activation_rate":original.loc[original.method=="proposed","ai_activation_rate_mean"].iloc[0]},
        {"result":"Validation-tuned Proposed","ssim":tuned.ssim_mean,"psnr_db":tuned.psnr_db_mean,"alignment_error_px":tuned.alignment_error_px_mean,"runtime_ms":tuned.runtime_ms_mean,"ai_activation_rate":tuned.ai_activation_rate_mean}]); comparison.to_csv(out/"original_vs_tuned.csv",index=False)
    _test_figures(summary,comparison,out); _write_report(summary,comparison,out); return raw


def _test_figures(summary,comparison,out):
    fig,axes=plt.subplots(1,2,figsize=(10,4.5)); axes[0].bar(comparison.result,comparison.ssim,color=["#a85555","#2d8a55"]); axes[0].set(ylabel="SSIM",title="Original and validation-tuned Proposed"); axes[1].bar(comparison.result,comparison.psnr_db,color=["#a85555","#2d8a55"]); axes[1].set(ylabel="PSNR (dB)",title="Locked held-out test result"); [a.tick_params(axis="x",rotation=12) for a in axes]; fig.tight_layout(); fig.savefig(out/"original_vs_tuned.png",dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(summary.Method,summary.runtime_ms_mean,yerr=summary.runtime_ms_std,capsize=4); ax.set(ylabel="Total reconstruction time (ms)",title="Balanced, warmed-up, interleaved timing"); ax.tick_params(axis="x",rotation=15); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(out/"balanced_runtime_comparison.png",dpi=300); plt.close(fig)


def _write_report(summary,comparison,out):
    overlap=pd.read_csv("artifacts/synthetic/metrics/overlap_statistics.csv"); side=overlap[overlap.pair.str.match(r"C[1-7]-C[1-7]")].iloc[0]; rig=load_yaml("configs/synthetic_camera_rig.yaml"); yaw_step=rig["cameras"]["C2"]["yaw"]-rig["cameras"]["C1"]["yaw"]; angular=(rig["cameras"]["C1"]["hfov"]-yaw_step)/rig["cameras"]["C1"]["hfov"]*100; camera_fraction=side.overlap_pixels/side.camera_a_valid_pixels*100
    lines=["# Validation-Only Tuning and Locked Test Report","","The dataset, scene-level split, and epoch-13 checkpoint were unchanged. Candidate selection used only 20 validation captures. The 25 held-out test captures were evaluated only after the configuration was locked.","","## Locked test results","","```csv",summary.to_csv(index=False).strip(),"```","","## Original versus tuned Proposed","","```csv",comparison.to_csv(index=False).strip(),"```","","## Timing methodology","","Each method received one warm-up run on a validation capture; warm-up was excluded. On test captures, the execution order was rotated so every method appeared in each order position. Every method used identical input resolution, LUT loading, undistortion, panorama size, and total-timer boundaries. Mean, median, and standard deviation are calculated across all 25 held-out captures.","","## Overlap definitions","",f"For C1-C2, the overlap mask occupies {side.panorama_percentage:.4f}% of the complete 1400×700 equirectangular panorama. The same mask is {camera_fraction:.2f}% of C1's projected valid area. A one-dimensional angular interpretation from HFOV 141° and yaw spacing {yaw_step:.6f}° is {angular:.2f}% of one camera's horizontal FOV. These are different denominators. The approximate 30% physical-design statement is not imposed on this synthetic rig and must not be equated with the 7.93% whole-panorama mask value.","","All results remain synthetic and are not physical smart-helmet measurements."]
    (out/"validation_tuning_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run(force_validation=False,force_test=False):
    locked,summary=tune_on_validation(force_validation); raw=locked_test_evaluation(locked,force_test)
    return {"selected":locked["selection"]["candidate"],"validation_candidates":len(summary),"test_rows":len(raw)}
