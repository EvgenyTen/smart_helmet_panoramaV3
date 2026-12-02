from pathlib import Path
import pandas as pd
from PySide6.QtCore import QProcess,Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFileDialog,QGridLayout,QHBoxLayout,QLabel,QLineEdit,QProgressBar,QPushButton,QVBoxLayout,QWidget
from .. import DEMO_NOTICE
from .process_runner import start_package_module

class TrainingTab(QWidget):
    def __init__(self,root:Path,demo_mode:bool=False,synthetic_mode:bool=False):
        super().__init__(); self.root=root; self.demo_mode=demo_mode; self.synthetic_mode=synthetic_mode; self.process=QProcess(self); layout=QVBoxLayout(self)
        mode=QLabel(DEMO_NOTICE if demo_mode else "RESEARCH MODE - ResidualAlignmentNet training"); mode.setObjectName("demoNotice" if demo_mode else "researchNotice"); mode.setAlignment(Qt.AlignCenter); layout.addWidget(mode)
        dataset_path="data/demo" if demo_mode else "data/synthetic" if synthetic_mode else "data/raw"
        row=QHBoxLayout(); self.dataset=QLineEdit(dataset_path); browse=QPushButton("Browse..."); browse.clicked.connect(self.browse); row.addWidget(QLabel("Research dataset")); row.addWidget(self.dataset,1); row.addWidget(browse); layout.addLayout(row)
        self.summary=QLabel("Model: ResidualAlignmentNet | Device: auto | Status: ready"); self.progress=QProgressBar(); self.progress.setRange(0,100); layout.addWidget(self.summary); layout.addWidget(self.progress)
        buttons=QGridLayout(); self.start_button=QPushButton("Start"); self.stop_button=QPushButton("Stop"); self.resume_button=QPushButton("Resume"); self.start_button.clicked.connect(lambda:self.start(False)); self.stop_button.clicked.connect(self.stop); self.resume_button.clicked.connect(lambda:self.start(True)); buttons.addWidget(self.start_button,0,0); buttons.addWidget(self.stop_button,0,1); buttons.addWidget(self.resume_button,0,2); layout.addLayout(buttons)
        self.plot=QLabel(); self.plot.setAlignment(Qt.AlignCenter); layout.addWidget(self.plot,1); self.process.finished.connect(self.finished); self.refresh()
    def browse(self):
        selected=QFileDialog.getExistingDirectory(self,"Select training dataset",self.dataset.text())
        if selected: self.dataset.setText(selected)
    def start(self,resume):
        config=self.root/("configs/demo_training.yaml" if self.demo_mode else "configs/synthetic_training.yaml" if self.synthetic_mode else "configs/training.yaml")
        args=["--config",str(config)]
        if self.demo_mode: args.append("--demo")
        else: args += ["--dataset",self.dataset.text()]
        if resume: args.append("--resume")
        self.progress.setRange(0,0); self.summary.setText("Training in progress...")
        start_package_module(self.process,self.root,"smart_helmet_panorama.cli.train",args)
    def stop(self):
        if self.process.state()!=QProcess.NotRunning: self.process.terminate(); self.summary.setText("Training stop requested")
    def finished(self,code,status): self.progress.setRange(0,100); self.progress.setValue(100 if code==0 else 0); self.refresh()
    def refresh(self):
        artifact_root=self.root/("artifacts/demo" if self.demo_mode else "artifacts/synthetic" if self.synthetic_mode else "artifacts")
        history=artifact_root/"logs/training_history.csv"
        if history.exists():
            frame=pd.read_csv(history); history_is_demo=str(frame.iloc[-1].get("data_mode","RESEARCH"))=="DEMO"
            if history_is_demo != self.demo_mode:
                self.summary.setText("No training history for the current mode."); self.plot.clear(); return
            last=frame.iloc[-1]; self.summary.setText(f"Model: ResidualAlignmentNet | Device: {last.device} | Epoch: {int(last.epoch)} | Train loss: {last.train_loss:.5f} | Validation loss: {last.val_loss:.5f}")
        image=artifact_root/"figures/training_loss.png"
        if image.exists(): self.plot.setPixmap(QPixmap(str(image)).scaled(1000,520,Qt.KeepAspectRatio,Qt.SmoothTransformation))
