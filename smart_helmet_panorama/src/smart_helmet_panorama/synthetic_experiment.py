"""Held-out synthetic experiment, aggregation, figures, and auditable reports."""
from __future__ import annotations
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .config import load_yaml, resolve_device
from .dataset import discover_captures, read_image, write_image
from .reconstruction import reconstruct
from .residual_model import ResidualAlignmentNet
from .spherical_mapping import load_camera_map
from .training import SyntheticResidualDataset

METHOD_LABELS={"mapping":"Mapping","orb":"ORB","pretrained_ai":"Pretrained LoFTR","proposed":"Proposed"}


def _reference(capture, config):
    w,h=config["panorama"]["width"],config["panorama"]["height"]
    source=read_image(capture.metadata["source_panorama"]); reference=cv2.resize(source,(w,h),interpolation=cv2.INTER_AREA)
    mask=np.zeros((h,w),np.uint8)
    for camera in capture.images:
        mapping=load_camera_map(Path(config["maps_dir"])/f"{camera}_map.npz"); mask=np.maximum(mask,(mapping["coverage"]>0).astype(np.uint8))
    reference[mask==0]=0
    return reference,mask


def _masked_quality(image,reference,mask):
    # SSIM is evaluated on the bounding rectangle containing valid synthetic reference pixels;
    # PSNR uses only valid pixels.
    ys,xs=np.where(mask>0); crop=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1))
    im=image[crop].copy(); ref=reference[crop].copy(); local=mask[crop]>0; im[~local]=0; ref[~local]=0
    mse=float(np.mean((image[mask>0].astype(float)-reference[mask>0].astype(float))**2))
    return float(structural_similarity(ref,im,channel_axis=2,data_range=255)), (float("inf") if mse==0 else float(10*np.log10(255**2/mse)))


def evaluate_synthetic(config_path: str|Path, force: bool=False) -> dict:
    ecfg=load_yaml(config_path); rcfg=load_yaml(ecfg["reconstruction_config"]); root=Path(ecfg["artifact_dir"])
    metrics_dir=root/"metrics"; panorama_dir=root/"panoramas"; figure_dir=root/"figures"
    for p in (metrics_dir,panorama_dir,figure_dir,root/"reports"): p.mkdir(parents=True,exist_ok=True)
    raw_path=metrics_dir/"quality_raw.csv"
    if raw_path.exists() and not force: raw=pd.read_csv(raw_path)
    else:
        split=pd.read_csv(ecfg["split_csv"]); test_ids=set(split.loc[split.split=="test","capture_id"]); captures=[c for c in discover_captures(ecfg["dataset"]) if c.capture_id in test_ids]
        raw_rows=[]; pair_rows=[]; runtime_rows=[]
        representative=set(c.capture_id for c in captures[:2])
        for method in ecfg["methods"]:
            for capture in captures:
                reference,mask=_reference(capture,rcfg); result=reconstruct(capture.path,rcfg,method,reference)
                ssim,psnr=_masked_quality(result.panorama,reference,mask); row=dict(result.metrics); row.update({"scene_id":capture.metadata["scene_id"],"ssim":ssim,"psnr_db":psnr,"dataset_type":"SYNTHETIC"}); raw_rows.append(row)
                for pair in result.pair_metrics: pair_rows.append({"scene_id":capture.metadata["scene_id"],"capture_id":capture.capture_id,"method":method,**pair})
                runtime_rows.append({k:v for k,v in row.items() if k.endswith("_time_ms") or k in {"scene_id","capture_id","method","runtime_ms","compute_device"}})
                if capture.capture_id in representative:
                    write_image(panorama_dir/f"{capture.capture_id}_{method}.png",result.panorama)
                    write_image(panorama_dir/f"{capture.capture_id}_ground_truth_reference.png",reference)
                    for name,image in result.diagnostics.items(): write_image(panorama_dir/f"{capture.capture_id}_{name}.png",image)
        raw=pd.DataFrame(raw_rows); raw.to_csv(raw_path,index=False); pd.DataFrame(pair_rows).to_csv(metrics_dir/"pair_metrics.csv",index=False); pd.DataFrame(runtime_rows).to_csv(metrics_dir/"runtime_raw.csv",index=False)
    numeric=["alignment_error_px","median_overlap_error_px","seam_photometric_difference","ssim","psnr_db","runtime_ms","ai_activation_rate"]
    quality=raw.groupby("method")[numeric].agg(["mean","median","std"]); quality.columns=[f"{a}_{b}" for a,b in quality.columns]; quality=quality.reset_index(); quality["Method"]=quality.method.map(METHOD_LABELS); quality.to_csv(metrics_dir/"quality_comparison.csv",index=False)
    runtime_cols=[c for c in raw.columns if c.endswith("_time_ms") or c=="runtime_ms"]
    runtime=raw.groupby("method")[runtime_cols].agg(["mean","median","std"]); runtime.columns=[f"{a}_{b}" for a,b in runtime.columns]; runtime=runtime.reset_index(); runtime["Method"]=runtime.method.map(METHOD_LABELS); runtime.to_csv(metrics_dir/"runtime_comparison.csv",index=False)
    matching=pd.read_csv(metrics_dir/"pair_metrics.csv").groupby("method").agg(matches_mean=("matches","mean"),inlier_ratio_mean=("inlier_ratio","mean"),median_residual_error_px=("median_residual_error_px","median")).reset_index(); matching.to_csv(metrics_dir/"matching_comparison.csv",index=False)
    ablation=run_ablation(ecfg,rcfg)
    residual=evaluate_residual(ecfg,rcfg)
    training_report=root/"reports"/"training_results.csv"
    if training_report.exists():
        tr=pd.read_csv(training_report); tr["held_out_endpoint_error_px"]=residual["mean_endpoint_error_px"]; tr.to_csv(metrics_dir/"training_results.csv",index=False)
    _figures(raw,quality,runtime,matching,ablation,figure_dir)
    summary=quality.copy(); summary["dataset_type"]="SYNTHETIC"; summary.to_csv(metrics_dir/"final_summary.csv",index=False)
    _reports(ecfg,rcfg,quality,runtime,ablation,residual,root)
    return {"test_captures":int(raw.capture_id.nunique()),"methods":len(quality),"quality":quality.to_dict("records"),"residual":residual}


def evaluate_residual(ecfg,rcfg):
    training=load_yaml("configs/synthetic_training.yaml"); split=pd.read_csv(ecfg["split_csv"]); ids=set(split.loc[split.split=="test","capture_id"]); captures=[c for c in discover_captures(ecfg["dataset"]) if c.capture_id in ids]
    dataset=SyntheticResidualDataset(captures,tuple(training["image_size"]),tuple(training["grid_size"]),1,training["max_translation_px"],training["seed"]+20000,training["maps_dir"],tuple(training["panorama_size"]),training["max_rotation_deg"],training["max_perspective_fraction"],training["elastic_amplitude_px"],training["blur_probability"])
    checkpoint=Path(training["best_checkpoint"])
    if not checkpoint.exists(): return {"mean_endpoint_error_px":None,"median_endpoint_error_px":None,"samples":0}
    state=torch.load(checkpoint,map_location="cpu",weights_only=False); model=ResidualAlignmentNet(tuple(training["grid_size"]),training["max_output_displacement_px"]); model.load_state_dict(state["model"]); model.eval(); errors=[]
    with torch.inference_mode():
        for i in range(len(dataset)):
            a,b,target=dataset[i]; pred=model(a[None],b[None])[0]; errors.extend(torch.linalg.vector_norm(pred-target,dim=0).flatten().tolist())
    return {"mean_endpoint_error_px":float(np.mean(errors)),"median_endpoint_error_px":float(np.median(errors)),"samples":len(dataset)}


def run_ablation(ecfg,base):
    path=Path(ecfg["artifact_dir"])/"metrics"/"ablation_study.csv"
    main_raw=pd.read_csv(Path(ecfg["artifact_dir"])/"metrics"/"quality_raw.csv")
    split=pd.read_csv(ecfg["split_csv"]); test_ids=set(split.loc[split.split=="test","capture_id"]); captures=[c for c in discover_captures(ecfg["dataset"]) if c.capture_id in test_ids]
    stages=[("A: spherical mapping","mapping",{},"mapping"),("B: + local alignment","orb",{},"orb"),("C: + ResidualAlignmentNet","proposed",{"adaptive_seam":False,"photometric":{"enabled":False},"blend":"feather"},None),("D: + adaptive seam","proposed",{"adaptive_seam":True,"photometric":{"enabled":False},"blend":"feather"},None),("E: + photometric correction and multiband blending","proposed",{},"proposed")]
    rows=[]
    for label,mode,changes,reuse_method in stages:
        if reuse_method is not None:
            subset=main_raw[main_raw.method==reuse_method]
            rows.append({"stage":label,"ssim_mean":subset.ssim.mean(),"psnr_db_mean":subset.psnr_db.mean(),"runtime_ms_mean":subset.runtime_ms.mean(),"ai_activation_rate_mean":subset.ai_activation_rate.mean(),"test_captures":subset.capture_id.nunique()}); continue
        values=[]
        for capture in captures:
            cfg={**base,**changes}; ref,mask=_reference(capture,cfg); result=reconstruct(capture.path,cfg,mode,ref); ssim,psnr=_masked_quality(result.panorama,ref,mask); values.append((ssim,psnr,result.metrics["runtime_ms"],result.metrics["ai_activation_rate"]))
        a=np.asarray(values,float); rows.append({"stage":label,"ssim_mean":a[:,0].mean(),"psnr_db_mean":a[:,1].mean(),"runtime_ms_mean":a[:,2].mean(),"ai_activation_rate_mean":a[:,3].mean(),"test_captures":len(values)})
    pd.DataFrame(rows).to_csv(path,index=False); return pd.DataFrame(rows)


def _bar(frame,x,y,path,ylabel,title):
    fig,ax=plt.subplots(figsize=(7.5,4.6)); ax.bar(frame[x],frame[y],color="#3976a8"); ax.set(ylabel=ylabel,title=title); ax.tick_params(axis="x",rotation=18); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(path,dpi=300); plt.close(fig)


def _figures(raw,quality,runtime,matching,ablation,out):
    q=quality.copy(); q["label"]=q.method.map(METHOD_LABELS)
    _bar(matching.assign(label=matching.method.map(METHOD_LABELS)),"label","median_residual_error_px",out/"matching_comparison.png","Median residual error (px)","Feature matching comparison")
    _bar(q,"label","alignment_error_px_mean",out/"alignment_error_comparison.png","Alignment error (px)","Overlap alignment error")
    _bar(q,"label","ssim_mean",out/"ssim_comparison.png","SSIM","Synthetic reference comparison")
    _bar(q,"label","psnr_db_mean",out/"psnr_comparison.png","PSNR (dB)","Synthetic reference comparison")
    _bar(q,"label","seam_photometric_difference_mean",out/"seam_error_comparison.png","Photometric difference","Seam-region consistency")
    _bar(q,"label","runtime_ms_mean",out/"runtime_comparison.png","Runtime (ms)","Reconstruction runtime")
    _bar(q,"label","ai_activation_rate_mean",out/"ai_activation_rate.png","Activation rate","ResidualAlignmentNet trigger rate")
    _bar(ablation,"stage","ssim_mean",out/"ablation_study.png","SSIM","Ablation study")
    cols=[c for c in raw.columns if c.endswith("_time_ms") and c!="total_reconstruction_time_ms"]
    means=raw.groupby("method")[cols].mean(); fig,ax=plt.subplots(figsize=(9,5)); means.plot.bar(stacked=True,ax=ax); ax.set(xlabel="Method",ylabel="Runtime (ms)",title="Measured runtime breakdown"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/"runtime_breakdown.png",dpi=300); plt.close(fig)


def _reports(ecfg,rcfg,quality,runtime,ablation,residual,root):
    split=pd.read_csv(ecfg["split_csv"]); history=pd.read_csv(root/"logs"/"training_history.csv"); best=history.loc[history.val_loss.idxmin()]; overlaps=pd.read_csv(root/"metrics"/"overlap_statistics.csv")
    lines=["# Synthetic Experimental Evaluation of the Proposed Method","","**Dataset type: SYNTHETIC — the reported values are not measurements from a real helmet.**","",f"Source scenes: {split.scene_id.nunique()}; captures: {len(split)}; images: {len(split)*8}.",f"Scene-level split: {split.groupby('split').capture_id.count().to_dict()}.",f"Training completed {int(history.epoch.max())} epochs; best epoch {int(best.epoch)}, validation loss {best.val_loss:.6f}, validation alignment error {best.validation_alignment_error_px:.4f} px.",f"Held-out residual endpoint error: {residual['mean_endpoint_error_px']:.4f} px (mean).","","## Method results",""]
    for _,r in quality.iterrows(): lines.append(f"- {METHOD_LABELS[r.method]}: SSIM {r.ssim_mean:.4f}, PSNR {r.psnr_db_mean:.3f} dB, runtime {r.runtime_ms_mean:.1f} ms.")
    lines += ["","## Synthetic camera configuration","","Seven cameras are evenly distributed around the horizontal ring (51.428571° yaw interval), with 141° horizontal and 81° vertical FOV. C8 has 80° upward pitch. The explicit values are synthetic assumptions, not measured calibration.","",f"Derived overlap regions: {', '.join(overlaps.pair)}.","","## Limitations","","The dataset is synthetic. It models the camera configuration and controlled image degradations of the investigated smart helmet system and enables known geometric ground truth. It does not fully reproduce real optical manufacturing differences, true physical multi-centre parallax, rolling shutter, real sensor noise, uncontrolled dynamic objects, or all real-world lighting conditions. The parallax term is a simulated parallax-like local displacement and is not measured physical parallax."]
    (root/"reports"/"final_synthetic_experiment_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    write_synthetic_captions(root)


def write_synthetic_captions(root: str|Path):
    root=Path(root); artifacts=sorted((root/"figures").glob("*.png"))+sorted((root/"screenshots").glob("*.png")); captions=["# Chapter 3 Thesis Captions",""]
    for i,p in enumerate(artifacts,1): captions += [f"Figure 3.{i}. {p.stem.replace('_',' ').capitalize()} from the synthetic experimental evaluation.","","Source: developed by the author.",""]
    (root/"reports"/"thesis_captions.md").write_text("\n".join(captions),encoding="utf-8")


def write_final_report_from_artifacts(root: str|Path="artifacts/synthetic"):
    root=Path(root); split=pd.read_csv(root/"metrics/dataset_split.csv"); history=pd.read_csv(root/"logs/training_history.csv"); quality=pd.read_csv(root/"metrics/quality_comparison.csv"); runtime=pd.read_csv(root/"metrics/runtime_comparison.csv"); ablation=pd.read_csv(root/"metrics/ablation_study.csv"); overlap=pd.read_csv(root/"metrics/overlap_statistics.csv"); training=pd.read_csv(root/"metrics/training_results.csv").iloc[0]; best=history.loc[history.val_loss.idxmin()]; dcfg=load_yaml("configs/synthetic_dataset.yaml"); tcfg=load_yaml("configs/synthetic_training.yaml"); rig=load_yaml("configs/synthetic_camera_rig.yaml")
    lines=["# Synthetic Experimental Evaluation of the Proposed Method","","**Dataset type: SYNTHETIC — these values are not measurements from a real helmet.**","","## Dataset and split","",f"- Source scenes: {split.scene_id.nunique()}",f"- Captures: {len(split)}",f"- Camera images: {len(split)*8}",f"- Scene-level split: {split.groupby('split').capture_id.count().to_dict()}","","## Synthetic camera model","",f"- Side cameras: yaw interval 51.428571°, pitch 0°, horizontal FOV 141°, vertical FOV 81°.",f"- C8: upward pitch {rig['cameras']['C8']['pitch']}°, horizontal FOV {rig['cameras']['C8']['hfov']}°, vertical FOV {rig['cameras']['C8']['vfov']}°.",f"- Synthetic OpenCV distortion parameters: {rig['distortion']}.","- These values are explicit synthetic assumptions and are not measured calibration parameters.","","## Measured synthetic overlap regions","","```csv",overlap.to_csv(index=False).strip(),"```","","## Controlled augmentation configuration","","```json",json.dumps(dcfg['augmentation'],indent=2),"```","","## ResidualAlignmentNet training","",f"- Configuration: AdamW, batch size {tcfg['batch_size']}, learning rate {tcfg['learning_rate']}, maximum {tcfg['epochs']} epochs, minimum {tcfg['min_epochs']} epochs, patience {tcfg['early_stopping_patience']}, seed {tcfg['seed']}.",f"- Epochs completed: {int(history.epoch.max())}; best epoch: {int(best.epoch)}.",f"- Best validation loss: {best.val_loss:.6f}; validation alignment error at best epoch: {best.validation_alignment_error_px:.4f} px.",f"- Held-out residual endpoint error: {training.held_out_endpoint_error_px:.4f} px.","","## Held-out method comparison","",quality[['Method','alignment_error_px_mean','ssim_mean','psnr_db_mean','seam_photometric_difference_mean','runtime_ms_mean','ai_activation_rate_mean']].to_csv(index=False).strip(),"","All values above are aggregate measurements over all 25 held-out captures. Mapping has no correspondence-derived alignment error, so that field is N/A.","","## Runtime statistics","","The runtime table contains measured mean, median, and standard deviation for each recorded stage:","","```csv",runtime.to_csv(index=False).strip(),"```","","## Ablation study","","```csv",ablation.to_csv(index=False).strip(),"```","",f"The Proposed method activated ResidualAlignmentNet for {quality.loc[quality.method=='proposed','ai_activation_rate_mean'].iloc[0]*100:.2f}% of evaluated overlap pairs.","","The controlled results do not show a quality improvement over static mapping: the Proposed configuration has lower reference SSIM/PSNR in this experiment. This negative result is retained rather than hidden; it indicates that the current residual model and blending configuration require further validation on physical smart-helmet data.","","## Scientific limitations","","The dataset is synthetic. The images model the camera configuration and controlled image degradations of the investigated smart helmet system. The experiment allows known geometric ground truth and controlled evaluation. However, it does not fully reproduce real optical manufacturing differences, true physical multi-centre parallax, rolling shutter, real sensor noise, uncontrolled dynamic objects, or all real-world lighting conditions. The parallax term is a **simulated parallax-like local displacement**, not measured physical parallax."]
    (root/"reports"/"final_synthetic_experiment_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
