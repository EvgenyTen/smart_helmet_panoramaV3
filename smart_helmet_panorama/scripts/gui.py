from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from smart_helmet_panorama.gui.main_window import run
if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--demo",action="store_true",help="Use explicitly generated test data instead of research data"); parser.add_argument("--synthetic",action="store_true",help="Load synthetic research data"); args=parser.parse_args(); raise SystemExit(run(args.demo,args.synthetic,ROOT))
