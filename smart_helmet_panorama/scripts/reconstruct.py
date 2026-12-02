from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from smart_helmet_panorama.config import load_yaml
from smart_helmet_panorama.reconstruction import reconstruct, save_result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--mode",default="proposed",choices=["mapping","orb","pretrained_ai","proposed"]); p.add_argument("--config",default="configs/reconstruction.yaml"); p.add_argument("--reference"); args=p.parse_args()
    reference=cv2.imread(args.reference) if args.reference else None; cfg=load_yaml(args.config); result=reconstruct(args.input,cfg,args.mode,reference)
    artifact_root=Path(cfg.get("artifact_root","artifacts")); save_result(result,artifact_root/"figures"/f"panorama_{args.mode}.png",artifact_root/"metrics"/f"reconstruction_{args.mode}.csv"); print(result.metrics)
if __name__=="__main__": main()
