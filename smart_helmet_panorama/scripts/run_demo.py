from __future__ import annotations
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(*args):
    print("+",sys.executable,*args,flush=True)
    subprocess.run([sys.executable,*args],check=True,cwd=ROOT)
def main():
    run("scripts/prepare_dataset.py","--config","configs/demo_training.yaml","--demo")
    run("scripts/benchmark_demo_cache.py","--repeats","3")
    run("scripts/train.py","--config","configs/demo_training.yaml","--demo")
    run("scripts/reconstruct.py","--input","data/demo/capture_demo_0001","--mode","mapping","--config","configs/demo_reconstruction.yaml")
    run("scripts/reconstruct.py","--input","data/demo/capture_demo_0001","--mode","orb","--config","configs/demo_reconstruction.yaml")
    run("scripts/reconstruct.py","--input","data/demo/capture_demo_0001","--mode","proposed","--config","configs/demo_reconstruction.yaml")
    run("scripts/evaluate.py","--config","configs/demo_evaluation.yaml","--demo")
    run("scripts/compare_matchers.py","--config","configs/demo_evaluation.yaml","--demo")
    run("scripts/ablation.py","--config","configs/demo_evaluation.yaml","--demo")
    run("scripts/export_thesis_artifacts.py","--artifact-root","artifacts/demo","--training-config","configs/demo_training.yaml")
if __name__=="__main__": main()
