from pathlib import Path
import csv
import json
import re
import shutil
from PySide6.QtCore import QProcess,Qt,Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QComboBox,QFileDialog,QGridLayout,QHeaderView,QHBoxLayout,QLabel,QLineEdit,
                               QMessageBox,QProgressBar,QPushButton,QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)
from .. import DEMO_NOTICE
from ..config import load_yaml
from ..dataset import discover_captures,validate_capture
from .process_runner import start_package_module

ANSI_ESCAPE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

def clean_process_output(text: str) -> str:
    return ANSI_ESCAPE.sub("", text).replace("\x00", "")

def failure_summary(text: str, code: int) -> str:
    lines=[line.strip() for line in clean_process_output(text).splitlines() if line.strip()]
    preferred=[line for line in lines if any(token in line.lower() for token in ("error", "exception", "failed", "no such file", "not found"))]
    return (preferred[-1] if preferred else lines[-1]) if lines else f"exit code {code}"

class ReconstructionTab(QWidget):
    evaluation_started=Signal(int,int)
    evaluation_finished=Signal(bool)
    MODE_KEYS=["mapping","orb","pretrained_ai","proposed"]
    def __init__(self,root:Path,demo_mode:bool=False,synthetic_mode:bool=False):
        super().__init__(); self.root=root; self.demo_mode=demo_mode; self.synthetic_mode=synthetic_mode; self.process=QProcess(self); self.output_buffer=""; self.line_buffer=""; layout=QVBoxLayout(self)
        mode_label=QLabel(DEMO_NOTICE if demo_mode else "RESEARCH MODE"); mode_label.setObjectName("demoNotice" if demo_mode else "researchNotice"); mode_label.setAlignment(Qt.AlignCenter); layout.addWidget(mode_label)
        if demo_mode: default=Path("data/demo/capture_demo_0001")
        elif synthetic_mode: default=next(iter(sorted((root/"data/synthetic").glob("capture_*"))),root/"data/synthetic")
        else: default=Path("data/raw")
        self.capture_path=QLineEdit(str(default)); row=QHBoxLayout(); browse=QPushButton("Browse capture..."); load=QPushButton("Load Images / Validate"); browse.clicked.connect(self.browse); load.clicked.connect(self.load_capture); row.addWidget(QLabel("Capture")); row.addWidget(self.capture_path,1); row.addWidget(browse); row.addWidget(load); layout.addLayout(row)
        controls=QHBoxLayout(); self.mode=QComboBox(); self.mode.addItems(["Mode A - Mapping only","Mode B - Mapping + ORB","Mode C - Pretrained LoFTR","Mode D - Proposed full method"]); self.mode.setCurrentIndex(3); self.seam_checkbox=QCheckBox("Adaptive seam"); self.seam_checkbox.setChecked(True); self.seam_checkbox.setToolTip("Applied to Mode D. Clear to run the same Proposed pipeline with adaptive seam disabled."); self.mode.currentIndexChanged.connect(lambda index:self.seam_checkbox.setEnabled(index==3)); self.reconstruct_button=QPushButton("Reconstruct"); self.ai_button=QPushButton("Apply AI Correction"); self.evaluate_button=QPushButton("Evaluate selected capture"); self.cache_button=QPushButton("Benchmark LUT cache"); self.stop_button=QPushButton("Stop"); self.stop_button.setEnabled(False); self.export_button=QPushButton("Export Panorama"); self.reconstruct_button.clicked.connect(self.reconstruct); self.ai_button.clicked.connect(self.apply_ai); self.evaluate_button.clicked.connect(self.evaluate); self.cache_button.clicked.connect(self.benchmark_cache); self.stop_button.clicked.connect(self.stop_operation); self.export_button.clicked.connect(self.export); controls.addWidget(self.mode,1); controls.addWidget(self.seam_checkbox); controls.addWidget(self.reconstruct_button); controls.addWidget(self.ai_button); controls.addWidget(self.evaluate_button); controls.addWidget(self.cache_button); controls.addWidget(self.stop_button); controls.addWidget(self.export_button); layout.addLayout(controls)
        grid=QGridLayout(); self.previews=[]
        for i in range(8): label=QLabel(f"C{i+1}"); label.setAlignment(Qt.AlignCenter); label.setMinimumSize(150,85); self.previews.append(label); grid.addWidget(label,i//4,i%4)
        layout.addLayout(grid); self.panorama=QLabel("No panorama reconstructed"); self.panorama.setAlignment(Qt.AlignCenter); layout.addWidget(self.panorama,1)
        self.coverage_note=QLabel("Black or transparent pixels indicate directions not covered by any camera. They are preserved for scientific integrity."); self.coverage_note.setAlignment(Qt.AlignCenter); self.coverage_note.setWordWrap(True); layout.addWidget(self.coverage_note)
        self.metric_columns=[("Method","method"),("Seam mode","adaptive_seam_enabled"),("Align. px","alignment_error_px"),("Median px","median_overlap_error_px"),("Inlier","inlier_ratio"),("SSIM","ssim"),("PSNR dB","psnr_db"),("Seam diff.","seam_photometric_difference"),("Runtime ms","runtime_ms"),("Map ms","spherical_remapping_time_ms"),("AI overlap pairs","ai_activation_summary")]
        self.metrics_table=QTableWidget(0,len(self.metric_columns)); self.metrics_table.setHorizontalHeaderLabels([name for name,_ in self.metric_columns]); self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.metrics_table.setSelectionMode(QAbstractItemView.NoSelection); self.metrics_table.verticalHeader().setVisible(False); self.metrics_table.setFixedHeight(86); self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents); self.metrics_table.horizontalHeader().setStretchLastSection(True); layout.addWidget(self.metrics_table)
        self.cache_result=QLabel("LUT benchmark: not run for this capture. Each strategy is measured the same number of times."); self.cache_result.setWordWrap(True); layout.addWidget(self.cache_result)
        self.progress=QProgressBar(); self.progress.setRange(0,0); self.progress.setTextVisible(True); self.progress.setFormat("Processing..."); self.progress.hide(); layout.addWidget(self.progress)
        self.status=QLabel("Ready"); self.status.setWordWrap(True); layout.addWidget(self.status); self.process.finished.connect(self.finished); self.process.errorOccurred.connect(self.process_error); self.process.readyReadStandardOutput.connect(self.read_process_output); self.process.readyReadStandardError.connect(self.read_process_output)
        if demo_mode and (root/default).exists(): self.load_capture()
    def browse(self):
        selected=QFileDialog.getExistingDirectory(self,"Select C1-C8 capture",self.capture_path.text())
        if selected: self.capture_path.setText(selected); self.load_capture()
    def load_capture(self):
        capture_path=Path(self.capture_path.text()); capture_path=capture_path if capture_path.is_absolute() else self.root/capture_path
        try: capture=validate_capture(capture_path)
        except Exception as exc: QMessageBox.critical(self,"Capture validation",str(exc)); return
        for i,label in enumerate(self.previews,1): label.setPixmap(QPixmap(str(capture.images[f"C{i}"])).scaled(150,85,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.status.setText(f"Validated capture: {capture.capture_id}")
    def reconstruct(self):
        if self.process.state()!=QProcess.NotRunning: return
        key=self.MODE_KEYS[self.mode.currentIndex()]; seam_value="on" if self.seam_checkbox.isChecked() else "off"; result_key=f"proposed_seam_{seam_value}" if key=="proposed" else key; self.output_buffer=""; self.line_buffer=""; self._set_busy(True,f"Reconstructing with {key}"+(f" (adaptive seam {seam_value})" if key=="proposed" else "")+". Please wait..."); self.process.setProperty("action","reconstruct"); self.process.setProperty("mode",key); self.process.setProperty("result_key",result_key)
        config=self._config_path()
        args=["--input",self.capture_path.text(),"--mode",key,"--config",str(config)]
        if key=="proposed": args.extend(["--adaptive-seam",seam_value])
        start_package_module(self.process,self.root,"smart_helmet_panorama.cli.reconstruct",args)
    def apply_ai(self): self.mode.setCurrentIndex(3); self.reconstruct()
    def _artifact_root(self) -> Path:
        if self.demo_mode: return self.root/"artifacts/demo"
        if self.synthetic_mode: return self.root/"artifacts/synthetic"
        return self.root/"artifacts"
    def _config_path(self) -> Path:
        return self.root/("configs/demo_reconstruction.yaml" if self.demo_mode else "configs/synthetic_reconstruction.yaml" if self.synthetic_mode else "configs/reconstruction.yaml")
    def benchmark_cache(self):
        if self.process.state()!=QProcess.NotRunning: return
        capture_path=Path(self.capture_path.text()); capture_path=capture_path if capture_path.is_absolute() else self.root/capture_path
        try: validate_capture(capture_path)
        except Exception as exc: QMessageBox.critical(self,"LUT benchmark",str(exc)); return
        self.output_buffer=""; self.line_buffer=""; self.process.setProperty("action","cache_benchmark"); self._set_busy(True,"Measuring direct mapping and cached LUT mapping (5 measurements per strategy)...")
        start_package_module(self.process,self.root,"smart_helmet_panorama.cli.benchmark_cache",["--input",str(capture_path),"--config",str(self._config_path()),"--repeats","5"])
    def evaluate(self):
        if self.process.state()!=QProcess.NotRunning: return
        capture_path=Path(self.capture_path.text()); capture_path=capture_path if capture_path.is_absolute() else self.root/capture_path
        dataset=capture_path
        captures=discover_captures(dataset)
        if not captures:
            QMessageBox.warning(self,"Evaluation","No valid C1-C8 captures were found in the selected dataset folder."); return
        evaluation_config_path=self.root/("configs/demo_evaluation.yaml" if self.demo_mode else "configs/synthetic_evaluation.yaml" if self.synthetic_mode else "configs/evaluation.yaml")
        evaluation_config=load_yaml(evaluation_config_path)
        method_count=len(evaluation_config.get("modes",evaluation_config.get("methods",self.MODE_KEYS)))
        total_jobs=len(captures)*method_count
        self.output_buffer=""; self.line_buffer=""; args=["--config",str(evaluation_config_path),"--dataset",str(dataset)]+(["--demo"] if self.demo_mode else []); self.process.setProperty("action","evaluate"); self.process.setProperty("evaluation_captures",len(captures)); self.process.setProperty("evaluation_jobs",total_jobs); self.process.setProperty("evaluation_failed_jobs",0); self.process.setProperty("evaluation_failed_methods",[]); self._set_busy(True,f"Evaluating {len(captures)} captures with {method_count} methods (0/{total_jobs}).")
        self.progress.setRange(0,total_jobs); self.progress.setValue(0); self.progress.setFormat("0 / %m jobs")
        self.evaluation_started.emit(len(captures),method_count)
        start_package_module(self.process,self.root,"smart_helmet_panorama.cli.evaluate",args)
    def export(self):
        key=self.MODE_KEYS[self.mode.currentIndex()]; key=f"proposed_seam_{'on' if self.seam_checkbox.isChecked() else 'off'}" if key=="proposed" else key; source=self._artifact_root()/"figures"/f"panorama_{key}.png"
        if not source.exists(): QMessageBox.warning(self,"Export","Reconstruct this mode first."); return
        destination,_=QFileDialog.getSaveFileName(self,"Export panorama",f"panorama_{key}.png","PNG (*.png)")
        if destination: shutil.copyfile(source,destination); self.status.setText(f"Exported panorama to {Path(destination).name}")
    def finished(self,code,status):
        self.read_process_output(); self._set_busy(False); output=clean_process_output(self.output_buffer); self.status.setToolTip(output)
        action=self.process.property("action")
        if code==0 and action=="reconstruct": self.status.setText("Reconstruction completed. Panorama and measured metrics have been updated.")
        elif code==0 and action=="cache_benchmark": self.status.setText("LUT benchmark completed. Results are shown below and saved to artifacts/metrics.")
        elif code==0 and action=="evaluate":
            failed=int(self.process.property("evaluation_failed_jobs") or 0); methods=self.process.property("evaluation_failed_methods") or []
            if failed:
                self.status.setText(f"Evaluation finished with {failed} unavailable or failed jobs ({', '.join(methods)}). See details in the Evaluation tab.")
            else:
                self.status.setText(f"Evaluation completed for {self.process.property('evaluation_captures')} captures. Results are available in the Evaluation tab.")
        else: self.status.setText("Operation failed: "+failure_summary(output,code))
        if action=="evaluate": self.evaluation_finished.emit(code==0)
        if code==0 and self.process.property("action")=="reconstruct":
            key=self.process.property("result_key") or self.process.property("mode"); image=self._artifact_root()/"figures"/f"panorama_{key}.png"
            if image.exists(): self.panorama.setPixmap(QPixmap(str(image)).scaled(1200,430,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            self._load_reconstruction_metrics(key)
        elif code==0 and action=="cache_benchmark":
            self._load_cache_metrics()
    def _format_metric(self,value:str,field:str|None=None) -> str:
        if value in ("",None,"None","nan","NaN"): return "N/A"
        if field=="adaptive_seam_enabled": return "ON" if str(value).lower() in {"true","1","on"} else "OFF"
        if field=="ai_activation_rate":
            try: return f"{float(value)*100:.2f}%"
            except (TypeError,ValueError): return str(value)
        try: return f"{float(value):.4f}"
        except (TypeError,ValueError): return str(value)
    def _load_reconstruction_metrics(self,key:str):
        path=self._artifact_root()/"metrics"/f"reconstruction_{key}.csv"
        if not path.is_file(): return
        with path.open("r",encoding="utf-8-sig",newline="") as stream: row=next(csv.DictReader(stream),None)
        if not row: return
        self.metrics_table.setRowCount(1)
        for column,(_,field) in enumerate(self.metric_columns):
            if field=="ai_activation_summary":
                try:
                    activated=int(float(row.get("ai_activated_pairs",0))); evaluated=int(float(row.get("evaluated_overlap_pairs",0)))
                    value=f"{activated}/{evaluated} ({100*activated/evaluated:.2f}%)" if evaluated else "0/0 (0.00%)"
                except (TypeError,ValueError,ZeroDivisionError):
                    value="N/A"
            else:
                value=self._format_metric(row.get(field,"N/A"),field)
            self.metrics_table.setItem(0,column,QTableWidgetItem(value))
    def _load_cache_metrics(self):
        path=self._artifact_root()/"metrics"/"lut_runtime_comparison.csv"
        if not path.is_file(): return
        with path.open("r",encoding="utf-8-sig",newline="") as stream: rows=list(csv.DictReader(stream))
        by_method={row.get("method"):row for row in rows}; direct=by_method.get("Direct calculation"); cached=by_method.get("Pre-calculated LUT")
        if not direct or not cached: return
        n=direct.get("measurements_per_strategy",direct.get("repeats","N/A")); speed=cached.get("speedup_vs_direct","N/A")
        self.cache_result.setText(f"LUT benchmark: direct {self._format_metric(direct.get('mean'))} ms | cached {self._format_metric(cached.get('mean'))} ms | speed-up {self._format_metric(speed)}x | {n} measurements per strategy ({int(float(n))*2 if str(n).replace('.','',1).isdigit() else 'N/A'} total).")
    def _set_busy(self,busy:bool,message:str|None=None):
        self.progress.setVisible(busy)
        for button in (self.reconstruct_button,self.ai_button,self.evaluate_button,self.cache_button,self.export_button): button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.mode.setEnabled(not busy)
        self.seam_checkbox.setEnabled(not busy and self.mode.currentIndex()==3)
        if message: self.status.setText(message)
    def stop_operation(self):
        if self.process.state()!=QProcess.NotRunning:
            self.status.setText("Stopping the current operation...")
            self.process.terminate()
    def read_process_output(self):
        chunks=[]
        stdout=bytes(self.process.readAllStandardOutput()).decode("utf-8",errors="replace")
        stderr=bytes(self.process.readAllStandardError()).decode("utf-8",errors="replace")
        if stdout: chunks.append(stdout)
        if stderr: chunks.append(stderr)
        if not chunks: return
        text="".join(chunks); self.output_buffer+=text
        if self.process.property("action")!="evaluate": return
        self.line_buffer+=text
        lines=self.line_buffer.splitlines(keepends=True); self.line_buffer=""
        if lines and not lines[-1].endswith(("\n","\r")): self.line_buffer=lines.pop()
        for line in lines:
            line=line.strip()
            if line.startswith("EVALUATION_ITEM "):
                try:
                    item=json.loads(line.partition(" ")[2]); current=int(item["current"]); total=int(item["total"]); method=item["method"]; capture=item["capture_id"]
                except (ValueError,KeyError,json.JSONDecodeError):
                    continue
                self.progress.setRange(0,total); self.progress.setValue(max(0,current-1)); self.progress.setFormat(f"%v / %m jobs - {method} - {capture}"); self.status.setText(f"Evaluating job {current}/{total}: {method} on {capture}")
            elif line.startswith("EVALUATION_PROGRESS "):
                try:
                    item=json.loads(line.partition(" ")[2]); completed=int(item["completed"]); total=int(item["total"])
                except (ValueError,KeyError,json.JSONDecodeError):
                    continue
                self.progress.setRange(0,total); self.progress.setValue(completed)
            elif line.startswith("EVALUATION_COMPLETE "):
                try:
                    item=json.loads(line.partition(" ")[2]); failed=int(item.get("failed_jobs",0)); methods=list(item.get("methods_with_failures",[]))
                except (ValueError,TypeError,json.JSONDecodeError):
                    continue
                self.process.setProperty("evaluation_failed_jobs",failed); self.process.setProperty("evaluation_failed_methods",methods)
    def process_error(self,error):
        if error==QProcess.FailedToStart:
            action=self.process.property("action"); self._set_busy(False); self.status.setText("Operation failed to start. Verify the Python environment and installed dependencies.")
            if action=="evaluate": self.evaluation_finished.emit(False)
