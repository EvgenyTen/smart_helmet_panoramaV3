"""Reproducible synthetic C1-C8 data generation with preserved geometric ground truth.

The generated data model an assumed camera rig.  Nothing in this module represents
measurements from a physical helmet.
"""
from __future__ import annotations

import json
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_yaml
from .dataset import CAMERA_IDS, SIDE_PAIRS, discover_captures, read_image, write_image
from .distortion import build_undistort_lut, save_lut
from .spherical_mapping import camera_to_panorama_map, save_camera_map, load_camera_map
from .config import save_yaml


def rotation_from_yaw_pitch_roll(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Camera-to-world rotation; x right, y up, z forward, degrees."""
    y, p, r = np.deg2rad([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def equirectangular_projection_map(source_size: tuple[int, int], output_size: tuple[int, int],
                                   yaw: float, pitch: float, roll: float,
                                   hfov: float, vfov: float) -> tuple[np.ndarray, np.ndarray]:
    """Return panorama sampling maps for a rectilinear wide-angle camera."""
    sw, sh = source_size; ow, oh = output_size
    if min(sw, sh, ow, oh) <= 0 or not (0 < hfov < 180 and 0 < vfov < 180):
        raise ValueError("Invalid projection dimensions or field of view")
    x = (2 * (np.arange(ow, dtype=np.float32) + .5) / ow - 1) * np.tan(np.deg2rad(hfov / 2))
    y = (1 - 2 * (np.arange(oh, dtype=np.float32) + .5) / oh) * np.tan(np.deg2rad(vfov / 2))
    xx, yy = np.meshgrid(x, y)
    rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    world = rays @ rotation_from_yaw_pitch_roll(yaw, pitch, roll).T
    lon = np.arctan2(world[..., 0], world[..., 2])
    lat = np.arcsin(np.clip(world[..., 1], -1, 1))
    return (((lon + np.pi) / (2 * np.pi) * sw) % sw).astype(np.float32), ((np.pi / 2 - lat) / np.pi * sh).astype(np.float32)


def project_equirectangular(source: np.ndarray, output_size: tuple[int, int], pose: dict,
                            return_maps: bool = False):
    mx, my = equirectangular_projection_map((source.shape[1], source.shape[0]), output_size,
                                             pose["yaw"], pose["pitch"], pose["roll"],
                                             pose["hfov"], pose["vfov"])
    view = cv2.remap(source, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return (view, mx, my) if return_maps else view


def synthetic_intrinsics(width: int, height: int, hfov: float, vfov: float) -> np.ndarray:
    return np.array([[width / (2 * np.tan(np.deg2rad(hfov / 2))), 0, (width - 1) / 2],
                     [0, height / (2 * np.tan(np.deg2rad(vfov / 2))), (height - 1) / 2],
                     [0, 0, 1]], dtype=np.float64)


@lru_cache(maxsize=8)
def _distortion_lookup(width: int, height: int, k_tuple: tuple[float, ...], d_tuple: tuple[float, ...]):
    K=np.asarray(k_tuple,dtype=np.float64).reshape(3,3); coefficients=np.asarray(d_tuple,dtype=np.float64)
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    points = np.stack([x, y], axis=-1).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(points, K, coefficients, P=K).reshape(height, width, 2)
    return undistorted[...,0],undistorted[...,1]


def apply_distortion(ideal: np.ndarray, K: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Forward-looking synthetic OpenCV distortion using inverse pixel lookup."""
    h, w = ideal.shape[:2]; mx,my=_distortion_lookup(w,h,tuple(K.ravel()),tuple(coefficients.ravel()))
    return cv2.remap(ideal, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT101)


def residual_field(width: int, height: int, rng: np.random.Generator, aug: dict,
                   camera_index: int) -> tuple[np.ndarray, dict]:
    dx = float(rng.uniform(*aug["residual_translation_px"])); dy = float(rng.uniform(*aug["residual_translation_px"]))
    theta = np.deg2rad(float(rng.uniform(*aug["residual_rotation_deg"])))
    gx, gy = np.meshgrid(np.linspace(-1, 1, 32, dtype=np.float32), np.linspace(-1, 1, 18, dtype=np.float32))
    elastic = float(aug["residual_elastic_px"])
    fx = dx - theta * gy * height / 2 + elastic * np.sin((gx + camera_index / 7) * np.pi) * np.cos(gy * np.pi)
    fy = dy + theta * gx * width / 2 + elastic * np.cos(gx * np.pi) * np.sin((gy + camera_index / 8) * np.pi)
    parallax = float(aug["simulated_parallax_px"])
    layer = np.exp(-((gx - .25 * np.sin(camera_index)) ** 2 + (gy + .15) ** 2) / .22)
    fx += parallax * np.sin(camera_index * .8) * layer; fy += parallax * .35 * np.cos(camera_index) * layer
    return np.stack([fx, fy]).astype(np.float32), {"translation_px": [dx, dy], "rotation_deg": float(np.rad2deg(theta)),
        "elastic_amplitude_px": elastic, "simulated_parallax_like_displacement_px": parallax}


def apply_residual(image: np.ndarray, field: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]; dense_x = cv2.resize(field[0], (w, h)); dense_y = cv2.resize(field[1], (w, h))
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, x - dense_x, y - dense_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def _procedural_panorama(category: str, seed: int, size: tuple[int, int]) -> np.ndarray:
    """Create a clean 2:1 scene without labels, diagrams, people, or external assets."""
    w, h = size; rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]; image = np.empty((h, w, 3), np.float32)
    outdoor = category == "outdoor"
    if outdoor:
        horizon = int(h * rng.uniform(.46, .58)); sky = np.array([205, 170, 120], np.float32)
        image[:] = sky; image[:horizon] += ((horizon - yy[:horizon])[..., None] / horizon) * np.array([35, 45, 55])
        image[horizon:] = np.array([80, 100, 92]) + ((yy[horizon:] - horizon)[..., None] / (h-horizon)) * np.array([-30, -35, -25])
        for i in range(20):
            x0 = int((i * w / 20 + rng.integers(-30, 30)) % w); bw = int(rng.integers(70, 170)); bh = int(rng.integers(100, 280))
            colour = tuple(int(v) for v in rng.integers([70, 80, 90], [150, 160, 170]))
            cv2.rectangle(image, (x0, horizon-bh), (min(w-1, x0+bw), horizon), colour, -1)
            for wx in range(x0+12, min(w, x0+bw-8), 25):
                for wy in range(horizon-bh+15, horizon-10, 32): cv2.rectangle(image, (wx, wy), (wx+11, wy+15), (185,175,130), -1)
        cv2.line(image, (0, int(h*.82)), (w, int(h*.72)), (170,170,165), 18)
    else:
        palette = {"indoor": ([168,160,150], [92,98,105]), "laboratory": ([190,190,182], [105,110,112]), "industrial": ([145,150,152], [75,82,86])}
        wall, floor = palette[category]; horizon = int(h*.58)
        image[:horizon] = np.array(wall); image[horizon:] = np.array(floor)
        image += (np.sin(xx / w * np.pi * 10 + seed) * 5)[..., None]
        for i in range(18):
            x0 = int((i*w/18 + rng.integers(-35,35)) % w); bw=int(rng.integers(65,145)); bh=int(rng.integers(90,260))
            colour=tuple(int(v) for v in rng.integers([45,55,60],[135,145,150]))
            cv2.rectangle(image,(x0,horizon-bh),(min(w-1,x0+bw),horizon),colour,-1)
            for shelf in range(3): cv2.line(image,(x0,horizon-bh+(shelf+1)*bh//4),(min(w-1,x0+bw),horizon-bh+(shelf+1)*bh//4),(190,190,185),4)
        if category in {"laboratory","industrial"}:
            for i in range(9):
                y0=int(h*.18+i*37); colour=(75+10*(i%2),100,115)
                cv2.line(image,(0,y0),(w,y0+int(20*np.sin(i))),colour,10)
                for x0 in range((i*91)%180,w,360): cv2.circle(image,(x0,y0),17,(110,120,125),-1)
        for x0 in range(100,w,420): cv2.rectangle(image,(x0,40),(x0+180,70),(235,235,220),-1)
    noise = rng.normal(0, 2.5, image.shape).astype(np.float32)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def ensure_source_scenes(root: Path, count: int, size: tuple[int, int], seed: int) -> list[Path]:
    categories = ("indoor", "laboratory", "industrial", "outdoor")
    for category in categories: (root / category).mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    for index in range(len(existing), count):
        category = categories[index % len(categories)]; path = root / category / f"scene_{index+1:03d}.jpg"
        write_image(path, _procedural_panorama(category, seed + index, size), [cv2.IMWRITE_JPEG_QUALITY, 96]); existing.append(path)
    return existing[:count]


def scene_split(scene_ids: list[str], ratios=(.70, .15, .15), seed: int = 42) -> dict[str, str]:
    unique = sorted(set(scene_ids)); rng = np.random.default_rng(seed); order = list(np.asarray(unique)[rng.permutation(len(unique))])
    n = len(unique); n_train = round(n*ratios[0]); n_val = round(n*ratios[1])
    return {scene: ("train" if i < n_train else "validation" if i < n_train+n_val else "test") for i, scene in enumerate(order)}


def _coverage_mask(pose: dict, panorama_size=(1400, 700)) -> np.ndarray:
    pw, ph = panorama_size; lon = (np.arange(pw)+.5)/pw*360-180; lat = 90-(np.arange(ph)+.5)/ph*180
    lo, la = np.meshgrid(lon, lat); rays=np.stack([np.cos(np.deg2rad(la))*np.sin(np.deg2rad(lo)),np.sin(np.deg2rad(la)),np.cos(np.deg2rad(la))*np.cos(np.deg2rad(lo))],-1)
    cam=rays@rotation_from_yaw_pitch_roll(pose["yaw"],pose["pitch"],pose["roll"])
    x=np.rad2deg(np.arctan2(cam[...,0],cam[...,2])); y=np.rad2deg(np.arctan2(cam[...,1],cam[...,2])); return ((cam[...,2]>0)&(abs(x)<=pose["hfov"]/2)&(abs(y)<=pose["vfov"]/2)).astype(np.uint8)


def derive_overlaps(rig: dict, artifact_dir: Path, panorama_size=(1400,700), threshold=.0005) -> tuple[list[tuple[str,str]], pd.DataFrame]:
    masks={c:_coverage_mask(rig["cameras"][c],panorama_size) for c in CAMERA_IDS}; pairs=list(SIDE_PAIRS)
    for c in CAMERA_IDS[:-1]:
        fraction=float(np.mean((masks[c]>0)&(masks["C8"]>0)))
        if fraction >= threshold: pairs.append((c,"C8"))
    rows=[]; union=np.zeros_like(next(iter(masks.values())),np.uint8)
    maps=artifact_dir/"maps"; maps.mkdir(parents=True,exist_ok=True)
    for a,b in pairs:
        ov=((masks[a]>0)&(masks[b]>0)).astype(np.uint8)*255; write_image(maps/f"overlap_{a}_{b}.png",ov)
        rows.append({"pair":f"{a}-{b}","overlap_pixels":int(np.count_nonzero(ov)),"panorama_percentage":100*np.mean(ov>0),"camera_a_valid_pixels":int(masks[a].sum()),"camera_b_valid_pixels":int(masks[b].sum())}); union=np.maximum(union,ov)
    pd.DataFrame(rows).to_csv(artifact_dir/"metrics"/"overlap_statistics.csv",index=False)
    fig,ax=plt.subplots(figsize=(12,5)); ax.imshow(union,cmap="viridis"); ax.set(title="Synthetic camera overlap regions",xlabel="Equirectangular longitude coordinate",ylabel="Equirectangular latitude coordinate"); fig.tight_layout(); fig.savefig(artifact_dir/"figures"/"camera_overlap_map.png",dpi=300); plt.close(fig)
    return pairs,pd.DataFrame(rows)


def generate_base_luts(rig: dict, artifact_dir: Path, image_size: tuple[int,int], panorama_size=(1400,700)) -> None:
    """Generate reusable, exact LUTs from the explicitly assumed synthetic rig."""
    width,height=image_size; dist=rig["distortion"]; coefficients=np.array([dist["k1"],dist["k2"],dist["p1"],dist["p2"],dist["k3"]],float)
    rows=[]
    for camera in CAMERA_IDS:
        pose=rig["cameras"][camera]; K=synthetic_intrinsics(width,height,pose["hfov"],pose["vfov"])
        # The common spherical mapper uses positive camera y downward; convert to the
        # generator's positive-up convention through the intrinsic y axis.
        K_map=K.copy(); K_map[1,1]*=-1
        started=perf_counter(); mapping=camera_to_panorama_map(K_map,rotation_from_yaw_pitch_roll(pose["yaw"],pose["pitch"],pose["roll"]),(width,height),panorama_size); direct_ms=(perf_counter()-started)*1000
        save_camera_map(artifact_dir/"maps"/f"{camera}_map.npz",mapping,{"dataset_type":"SYNTHETIC","image_size":image_size,"panorama_size":panorama_size})
        started=perf_counter(); load_camera_map(artifact_dir/"maps"/f"{camera}_map.npz"); cached_ms=(perf_counter()-started)*1000; rows.append({"camera_id":camera,"direct_geometry_calculation_ms":direct_ms,"cached_lut_load_ms":cached_ms,"speedup_ratio":direct_ms/max(cached_ms,1e-9)})
        mx,my=build_undistort_lut(K,coefficients,(width,height),"radial_tangential"); save_lut(artifact_dir/"maps"/f"{camera}_undistort.npz",mx,my)
    pd.DataFrame(rows).to_csv(artifact_dir/"metrics"/"lut_runtime_comparison.csv",index=False)


def generate_dataset(config_path: str | Path, force: bool=False) -> dict:
    cfg=load_yaml(config_path); ds=cfg["dataset"]; aug=cfg["augmentation"]; gt_cfg=cfg["ground_truth"]
    root=Path(ds["output_dir"]); gt_root=Path(ds["ground_truth_dir"]); artifacts=Path(ds["artifact_dir"])
    for sub in ("metrics","figures","reports","maps","logs","checkpoints","panoramas","screenshots"): (artifacts/sub).mkdir(parents=True,exist_ok=True)
    rig=load_yaml(ds["camera_rig"]); seed=int(ds["seed"]); n=int(ds["number_of_captures"]); scenes_n=int(ds["number_of_scenes"])
    sources=ensure_source_scenes(Path(ds["source_dir"]),scenes_n,(int(ds["source_width"]),int(ds["source_height"])),seed)
    width,height=int(ds["output_width"]),int(ds["output_height"]); dist=rig["distortion"]; coeff=np.array([dist["k1"],dist["k2"],dist["p1"],dist["p2"],dist["k3"]],float)
    started=perf_counter(); cv2.setNumThreads(1)
    for idx in range(n):
        capture_id=f"capture_{idx+1:04d}"; cdir=root/capture_id; gdir=gt_root/capture_id
        if not force and (cdir/"metadata.json").exists() and all((cdir/f"{c}.jpg").exists() for c in CAMERA_IDS): continue
        scene_index=idx % scenes_n; scene_id=f"scene_{scene_index+1:03d}"; source=read_image(sources[scene_index])
        metadata={"dataset_name":ds["name"],"dataset_type":"SYNTHETIC","capture_id":capture_id,"scene_id":scene_id,"source_panorama":sources[scene_index].as_posix(),"seed":seed+idx*1009,"cameras":{},"scientific_label":"synthetic experiment; not real helmet measurements"}
        def make_camera(item):
            ci,camera=item; rng=np.random.default_rng(seed+idx*1009+ci*1000003)
            base=rig["cameras"][camera]; pose=dict(base); pose["yaw"]+=float(rng.uniform(*aug["yaw_perturbation_deg"])); pose["pitch"]+=float(rng.uniform(*aug["pitch_perturbation_deg"])); pose["roll"]+=float(rng.uniform(*aug["roll_perturbation_deg"]))
            ideal,mx,my=project_equirectangular(source,(width,height),pose,True); K=synthetic_intrinsics(width,height,pose["hfov"],pose["vfov"])
            distorted=apply_distortion(ideal,K,coeff); field,geometric=residual_field(width,height,rng,aug,ci); image=apply_residual(distorted,field)
            gamma=float(rng.uniform(*aug["gamma"])); contrast=float(rng.uniform(*aug["contrast"])); brightness=float(rng.uniform(*aug["brightness"])); gains=rng.uniform(*aug["rgb_gain"],3)
            image=np.clip(((image.astype(np.float32)/255)**gamma*contrast*255+brightness)*gains.reshape(1,1,3)+rng.normal(0,rng.uniform(*aug["gaussian_noise_sigma"]),image.shape),0,255).astype(np.uint8)
            blur="none"
            if rng.random()<aug["blur_kernel_probability"]: image=cv2.GaussianBlur(image,(3,3),.65); blur="gaussian_3x3"
            quality=int(rng.integers(aug["jpeg_quality"][0],aug["jpeg_quality"][1]+1)); write_image(cdir/f"{camera}.jpg",image,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if gt_cfg["save_clean_images"]: write_image(gdir/"ideal"/f"{camera}.jpg",ideal,[cv2.IMWRITE_JPEG_QUALITY,98])
            if gt_cfg["save_displacement_fields"]: (gdir/"displacement").mkdir(parents=True,exist_ok=True); np.savez_compressed(gdir/"displacement"/f"{camera}.npz",correction=-field,applied=field)
            if gt_cfg["save_projection_maps"]:
                scale=float(gt_cfg["projection_map_scale"]); mw,mh=max(1,round(width*scale)),max(1,round(height*scale)); (gdir/"projection_maps").mkdir(parents=True,exist_ok=True)
                np.savez_compressed(gdir/"projection_maps"/f"{camera}.npz",map_x=cv2.resize(mx,(mw,mh)).astype(np.float32),map_y=cv2.resize(my,(mw,mh)).astype(np.float32),scale=scale)
            return camera,{"yaw":pose["yaw"],"pitch":pose["pitch"],"roll":pose["roll"],"FOV_h":pose["hfov"],"FOV_v":pose["vfov"],"synthetic_camera_center":pose["center"],"intrinsic_matrix":K.tolist(),"synthetic_distortion_parameters":dist,"augmentation":{"gamma":gamma,"contrast":contrast,"brightness":brightness,"rgb_gains_bgr":gains.tolist(),"blur":blur,"jpeg_quality":quality,**geometric},"projection_map":(gdir/"projection_maps"/f"{camera}.npz").as_posix(),"known_residual_displacement":(gdir/"displacement"/f"{camera}.npz").as_posix()}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for camera,camera_metadata in pool.map(make_camera,enumerate(CAMERA_IDS,1)): metadata["cameras"][camera]=camera_metadata
        cdir.mkdir(parents=True,exist_ok=True); (cdir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    captures=discover_captures(root); mapping=scene_split([c.metadata["scene_id"] for c in captures],(cfg["splitting"]["train"],cfg["splitting"]["validation"],cfg["splitting"]["test"]),seed)
    rows=[{"scene_id":c.metadata["scene_id"],"capture_id":c.capture_id,"split":mapping[c.metadata["scene_id"]],"path":c.path.as_posix(),"seed":seed} for c in captures]
    split=pd.DataFrame(rows).sort_values("capture_id"); split.to_csv(artifacts/"metrics"/"dataset_split.csv",index=False)
    generate_base_luts(rig,artifacts,(width,height))
    pairs,overlaps=derive_overlaps(rig,artifacts)
    save_yaml({"schema_version":1,"dataset_type":"SYNTHETIC","description":"derived from synthetic projection masks, not measured calibration","side_ring_pairs":[list(p) for p in SIDE_PAIRS],"zenith_pairs":[list(p) for p in pairs if "C8" in p]},"configs/synthetic_runtime_cameras.yaml")
    _dataset_artifacts(captures,split,pairs,overlaps,cfg,artifacts)
    result=validate_synthetic_dataset(config_path)
    result["generation_time_sec"]=perf_counter()-started; return result


def validate_synthetic_dataset(config_path: str | Path) -> dict:
    cfg=load_yaml(config_path); ds=cfg["dataset"]; captures=discover_captures(ds["output_dir"]); errors=[]
    if len(captures)!=int(ds["number_of_captures"]): errors.append(f"expected {ds['number_of_captures']} captures, found {len(captures)}")
    for c in captures:
        if c.metadata.get("dataset_type")!="SYNTHETIC" or not c.metadata.get("scene_id"): errors.append(f"{c.capture_id}: invalid synthetic metadata")
        for cam in CAMERA_IDS:
            meta=c.metadata.get("cameras",{}).get(cam,{})
            for key in ("projection_map","known_residual_displacement"):
                if not Path(meta.get(key,"")).exists(): errors.append(f"{c.capture_id}/{cam}: missing {key}")
    split_path=Path(ds["artifact_dir"])/"metrics"/"dataset_split.csv"
    if split_path.exists():
        frame=pd.read_csv(split_path); leakage=frame.groupby("scene_id")["split"].nunique().gt(1)
        if leakage.any(): errors.append("source-scene leakage detected")
    else: errors.append("dataset split is missing")
    if errors: raise RuntimeError("Synthetic dataset validation failed:\n"+"\n".join(errors[:30]))
    return {"scenes":len({c.metadata['scene_id'] for c in captures}),"captures":len(captures),"images":len(captures)*8,"valid":True}


def _dataset_artifacts(captures,split,pairs,overlaps,cfg,artifacts):
    image=read_image(captures[0].images["C1"]); counts=split["split"].value_counts(); rows=[{"dataset_name":cfg["dataset"]["name"],"dataset_type":"SYNTHETIC","scenes":split.scene_id.nunique(),"captures":len(captures),"camera_images":len(captures)*8,"width":image.shape[1],"height":image.shape[0],"train_captures":int(counts.get("train",0)),"validation_captures":int(counts.get("validation",0)),"test_captures":int(counts.get("test",0)),"overlap_pairs":len(pairs)}]
    pd.DataFrame(rows).to_csv(artifacts/"metrics"/"dataset_summary.csv",index=False)
    fig,axes=plt.subplots(2,4,figsize=(14,7),facecolor="white")
    for ax,cam in zip(axes.ravel(),CAMERA_IDS): ax.imshow(cv2.cvtColor(read_image(captures[0].images[cam]),cv2.COLOR_BGR2RGB)); ax.set_title(cam); ax.axis("off")
    fig.suptitle("Synthetic Smart Helmet Multi-Camera Dataset — one eight-camera capture"); fig.tight_layout(); fig.savefig(artifacts/"figures"/"dataset_example.png",dpi=300); fig.savefig(artifacts/"figures"/"synthetic_dataset_example.png",dpi=300); plt.close(fig)
    rig=load_yaml(cfg["dataset"]["camera_rig"]); fig=plt.figure(figsize=(9,6)); ax=fig.add_subplot(111,projection="3d")
    for camera in CAMERA_IDS:
        pose=rig["cameras"][camera]; center=np.asarray(pose["center"],float); direction=rotation_from_yaw_pitch_roll(pose["yaw"],pose["pitch"],pose["roll"])@np.array([0,0,1.0]); ax.quiver(*center,*direction,length=.18,normalize=True); ax.text(*(center+direction*.2),camera)
    ax.set(xlabel="Helmet x axis (m)",ylabel="Helmet y axis (m)",zlabel="Helmet z axis (m)",title="Explicit synthetic camera configuration (not measured calibration)"); fig.tight_layout(); fig.savefig(artifacts/"figures"/"camera_configuration.png",dpi=300); plt.close(fig)
    lines=["# Synthetic Smart Helmet Multi-Camera Dataset Report","","**Dataset type: SYNTHETIC. These are not real helmet measurements.**","",f"- Source scenes: {split.scene_id.nunique()}",f"- Captures: {len(captures)}",f"- Camera images: {len(captures)*8}",f"- Resolution: {image.shape[1]} × {image.shape[0]}",f"- Split: train {counts.get('train',0)}, validation {counts.get('validation',0)}, test {counts.get('test',0)}",f"- Derived overlap pairs: {', '.join(a+'-'+b for a,b in pairs)}",f"- Training overlap pairs: {int(counts.get('train',0))*len(pairs)}",f"- Validation overlap pairs: {int(counts.get('validation',0))*len(pairs)}",f"- Test overlap pairs: {int(counts.get('test',0))*len(pairs)}","","## Measured synthetic overlap areas","","```csv",overlaps.to_csv(index=False).strip(),"```","","## Configured augmentation ranges","","```json",json.dumps(cfg["augmentation"],indent=2),"```","","Projection, synthetic distortion, photometric changes, and simulated residual displacement are preserved in per-capture metadata and ground-truth files."]
    (artifacts/"reports"/"dataset_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
