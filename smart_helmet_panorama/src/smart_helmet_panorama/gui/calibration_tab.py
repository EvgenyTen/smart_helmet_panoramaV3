from pathlib import Path
import yaml
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (QComboBox,QFileDialog,QFormLayout,QHBoxLayout,QLabel,QLineEdit,
                               QMessageBox,QPlainTextEdit,QPushButton,QVBoxLayout,QWidget)
from .process_runner import start_package_module

class CalibrationTab(QWidget):
    def __init__(self,root:Path):
        super().__init__(); self.root=root; self.process=QProcess(self); layout=QVBoxLayout(self)
        row=QHBoxLayout(); self.path=QLineEdit(str(root/"configs/cameras_calibrated.yaml")); browse=QPushButton("Browse calibration..."); load=QPushButton("Load calibration"); run=QPushButton("Run checkerboard calibration"); browse.clicked.connect(self.browse); load.clicked.connect(self.load); run.clicked.connect(self.run_calibration); row.addWidget(QLabel("Calibration")); row.addWidget(self.path,1); row.addWidget(browse); row.addWidget(load); row.addWidget(run); layout.addLayout(row)
        form=QFormLayout(); self.camera=QComboBox(); self.camera.addItems([f"C{i}" for i in range(1,9)]); self.camera.currentTextChanged.connect(self.show_camera); self.matrix=QPlainTextEdit(); self.matrix.setReadOnly(True); form.addRow("Camera",self.camera); form.addRow("Parameters",self.matrix); layout.addLayout(form)
        self.status=QLabel("Load calibrated intrinsics/extrinsics or run calibration."); layout.addWidget(self.status); self.process.finished.connect(self.process_finished)
        if Path(self.path.text()).exists(): self.load()
    def browse(self):
        selected,_=QFileDialog.getOpenFileName(self,"Select calibration YAML",self.path.text(),"YAML (*.yaml *.yml)")
        if selected: self.path.setText(selected); self.load()
    def load(self):
        try:
            self.data=yaml.safe_load(Path(self.path.text()).read_text(encoding="utf-8")); self.status.setText(f"Loaded; extrinsics: {self.data.get('extrinsics_status','unknown')}"); self.show_camera()
        except Exception as exc: QMessageBox.critical(self,"Calibration",str(exc))
    def show_camera(self):
        item=getattr(self,"data",{}).get("cameras",{}).get(self.camera.currentText())
        self.matrix.setPlainText(yaml.safe_dump(item,sort_keys=False) if item else "No calibrated values available. Parameters are not fabricated.")
    def run_calibration(self):
        self.status.setText("Calibration running...")
        start_package_module(self.process,self.root,"smart_helmet_panorama.cli.calibrate",["--config","configs/cameras.yaml"])
    def process_finished(self,code,status):
        output=bytes(self.process.readAllStandardOutput()).decode(errors="replace")+bytes(self.process.readAllStandardError()).decode(errors="replace"); self.status.setText(output.strip() or f"Calibration exited with code {code}")
        if code==0: self.load()
