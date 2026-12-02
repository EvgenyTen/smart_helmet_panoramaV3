from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from smart_helmet_panorama.config import load_yaml
from smart_helmet_panorama.dataset import discover_captures, split_captures
from smart_helmet_panorama.training import train_model
from smart_helmet_panorama.reporting import reproducibility_report

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/training.yaml"); p.add_argument("--dataset"); p.add_argument("--demo",action="store_true"); p.add_argument("--resume",action="store_true"); args=p.parse_args(); cfg=load_yaml(args.config)
    dataset_root=cfg.get("demo_root","data/demo") if args.demo else (args.dataset or cfg.get("dataset_root",cfg.get("dataset"))); mode="DEMO" if args.demo else "SYNTHETIC" if "synthetic" in str(dataset_root).lower() else "RESEARCH"; captures=discover_captures(dataset_root)
    if not captures: raise SystemExit(f"No valid {mode.lower()} captures found in {dataset_root}.")
    split_path=Path(cfg.get("split_csv","artifacts/metrics/dataset_split.csv"))
    if split_path.exists() and mode=="SYNTHETIC": split=pd.read_csv(split_path)
    else:
        ratios=cfg["split"]; split=split_captures(captures,cfg["seed"],(ratios["train"],ratios["val"],ratios["test"])); split_path.parent.mkdir(parents=True,exist_ok=True); split.to_csv(split_path,index=False)
    by_id={c.capture_id:c for c in captures}; train=[by_id[x] for x in split.loc[split.split=="train","capture_id"]]; val_name="validation" if "validation" in set(split.split) else "val"; val=[by_id[x] for x in split.loc[split.split==val_name,"capture_id"]]
    history=train_model(train,val,cfg,args.resume); reproducibility_report(Path(cfg.get("reports_dir","artifacts/reports"))/"reproducibility.json",cfg["seed"],split_path,cfg,cfg["best_checkpoint"]); print(f"Completed {len(history)} epochs on {mode} data; best val loss={history.val_loss.min():.6f}")
if __name__=="__main__": main()
