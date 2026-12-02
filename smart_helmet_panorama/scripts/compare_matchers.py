from __future__ import annotations
import argparse,sys,time
from pathlib import Path
import cv2,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from smart_helmet_panorama.ai_matching import AvailableAIMatcher
from smart_helmet_panorama.classical_matching import ClassicalMatcher,draw_matches
from smart_helmet_panorama.config import load_yaml,resolve_device
from smart_helmet_panorama.dataset import discover_captures,SIDE_PAIRS,write_image
from smart_helmet_panorama.local_warp import overlap_roi
from smart_helmet_panorama.overlap import overlap_mask
from smart_helmet_panorama.spherical_mapping import load_camera_map,splat_to_panorama

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset"); p.add_argument("--demo",action="store_true"); p.add_argument("--config",default="configs/evaluation.yaml"); args=p.parse_args(); ecfg=load_yaml(args.config); rcfg=load_yaml(ecfg["reconstruction_config"]); root=ecfg["demo_root"] if args.demo else (args.dataset or ecfg["dataset_root"]); captures=discover_captures(root)
    if not captures: raise SystemExit(f"No captures in {root}")
    capture=captures[0]; images=capture.load_images(); pano_size=(rcfg["panorama"]["width"],rcfg["panorama"]["height"]); maps=Path(rcfg["maps_dir"]); warped={}; masks={}
    for camera,image in images.items(): warped[camera],masks[camera]=splat_to_panorama(image,load_camera_map(maps/f"{camera}_map.npz"),pano_size)
    a,b=SIDE_PAIRS[0]; overlap=overlap_mask(masks[a],masks[b]); x,y,w,h=overlap_roi(overlap); image_a=warped[a][y:y+h,x:x+w]; image_b=warped[b][y:y+h,x:x+w]; rows=[]
    for name in ["ORB","SIFT"]:
        matcher=ClassicalMatcher(name.lower()); started=time.perf_counter(); result=matcher.match(image_a,image_b); elapsed=(time.perf_counter()-started)*1000
        rows.append({"Matcher":name,"Features A":result["detected_features_a"],"Features B":result["detected_features_b"],"Candidate Matches":result["candidate_matches"],"Inliers":result["inlier_count"],"Inlier Ratio":result["inlier_ratio"],"Mean Residual Error (px)":result["mean_residual_error_px"],"Median Residual Error (px)":result["median_residual_error_px"],"Runtime (ms)":elapsed,"Status":"completed","Data Mode":"DEMO" if args.demo else "RESEARCH"})
        if name=="ORB": write_image(Path(ecfg["runtime_figure"]).parent/"orb_feature_matches.png",draw_matches(image_a,image_b,result))
    ai=AvailableAIMatcher(str(resolve_device("auto")))
    if ai.available:
        started=time.perf_counter(); result=ai.match(image_a,image_b); elapsed=(time.perf_counter()-started)*1000; H,mask=cv2.findHomography(result["points_a"],result["points_b"],cv2.USAC_MAGSAC,3.0) if len(result["points_a"])>=4 else (None,None); residual=None
        visual=np.hstack([image_a,image_b]); selected_indices=np.argsort(-result["confidence"])[:80]
        for index in selected_indices:
            pa=tuple(np.rint(result["points_a"][index]).astype(int)); pb_array=np.rint(result["points_b"][index]).astype(int); pb=(int(pb_array[0]+image_a.shape[1]),int(pb_array[1])); confidence=float(result["confidence"][index]); colour=(0,int(120+135*confidence),255-int(155*confidence)); cv2.line(visual,pa,pb,colour,1,cv2.LINE_AA); cv2.circle(visual,pa,2,colour,-1); cv2.circle(visual,pb,2,colour,-1)
        write_image(Path(ecfg["runtime_figure"]).parent/"ai_feature_matches.png",visual)
        if H is not None and mask is not None:
            selected=mask.ravel().astype(bool); projected=cv2.perspectiveTransform(result["points_a"][:,None],H)[:,0]; residual=np.linalg.norm(projected[selected]-result["points_b"][selected],axis=1)
        rows.append({"Matcher":"LoFTR outdoor (MegaDepth weights)","Features A":"N/A","Features B":"N/A","Candidate Matches":len(result["points_a"]),"Inliers":int(mask.sum()) if mask is not None else 0,"Inlier Ratio":float(mask.mean()) if mask is not None else "N/A","Mean Residual Error (px)":float(residual.mean()) if residual is not None and len(residual) else "N/A","Median Residual Error (px)":float(np.median(residual)) if residual is not None and len(residual) else "N/A","Runtime (ms)":elapsed,"Status":"completed","Data Mode":"DEMO" if args.demo else "RESEARCH"})
    else: rows.append({"Matcher":"LoFTR outdoor (MegaDepth weights)","Status":ai.reason,"Data Mode":"DEMO" if args.demo else "RESEARCH"})
    out=Path(ecfg["output"]).parent/"matching_comparison.csv"; out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False); print(f"Saved {out}")
if __name__=="__main__": main()
