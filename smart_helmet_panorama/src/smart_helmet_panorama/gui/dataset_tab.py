from pathlib import Path
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox,QFileDialog,QGridLayout,QGroupBox,QHBoxLayout,QLabel,QLineEdit,
                               QMessageBox,QPushButton,QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)
from .. import DEMO_NOTICE
from ..dataset import discover_captures, split_captures

class DatasetTab(QWidget):
    def __init__(self, root: Path, demo_mode: bool=False, synthetic_mode: bool=False):
        super().__init__(); self.root=root; self.demo_mode=demo_mode; self.synthetic_mode=synthetic_mode; self.captures=[]; layout=QVBoxLayout(self)
        mode_text="SYNTHETIC RESEARCH DATA" if synthetic_mode else DEMO_NOTICE if demo_mode else "PRODUCTION / RESEARCH MODE"
        self.mode=QLabel(mode_text); self.mode.setObjectName("demoNotice" if demo_mode else "researchNotice"); self.mode.setAlignment(Qt.AlignCenter); layout.addWidget(self.mode)
        initial_path="data/synthetic" if synthetic_mode else "data/demo" if demo_mode else "data/raw"
        row=QHBoxLayout(); self.path=QLineEdit(initial_path); browse=QPushButton("Browse..."); validate=QPushButton("Validate dataset"); browse.clicked.connect(self.browse); validate.clicked.connect(self.validate_dataset); row.addWidget(QLabel("Dataset")); row.addWidget(self.path,1); row.addWidget(browse); row.addWidget(validate); layout.addLayout(row)
        select=QHBoxLayout(); self.capture=QComboBox(); self.capture.currentIndexChanged.connect(self.show_capture); select.addWidget(QLabel("Capture")); select.addWidget(self.capture,1); self.status=QLabel("Not validated"); select.addWidget(self.status); layout.addLayout(select)
        self.grid=QGridLayout(); box=QGroupBox("Eight-camera input preview"); box.setLayout(self.grid); self.previews=[]
        for i in range(8):
            label=QLabel(f"C{i+1}"); label.setAlignment(Qt.AlignCenter); label.setMinimumSize(180,110); self.previews.append(label); self.grid.addWidget(QLabel(f"C{i+1}"),0 if i<4 else 2,i%4); self.grid.addWidget(label,1 if i<4 else 3,i%4)
        layout.addWidget(box); self.table=QTableWidget(); layout.addWidget(self.table)
        if (root/self.path.text()).exists(): self.validate_dataset(silent=True)
    def browse(self):
        selected=QFileDialog.getExistingDirectory(self,"Select Smart Helmet dataset",self.path.text())
        if selected: self.path.setText(selected)
    def validate_dataset(self,checked=False,silent=False):
        dataset_path=Path(self.path.text()); dataset_path=dataset_path if dataset_path.is_absolute() else self.root/dataset_path
        try: self.captures=discover_captures(dataset_path)
        except Exception as exc:
            self.status.setText(f"Validation failed: {exc}")
            if not silent: QMessageBox.critical(self,"Dataset validation",str(exc))
            return
        if not self.captures:
            self.status.setText("No captures found"); return
        self.capture.clear(); self.capture.addItems([item.capture_id for item in self.captures]); scenes=len({c.metadata.get("scene_id") for c in self.captures if c.metadata.get("scene_id")}); self.status.setText(f"Valid captures: {len(self.captures)}"+(f"; scenes: {scenes}" if scenes else ""))
        split_path=self.root/"artifacts/synthetic/metrics/dataset_split.csv"
        self.set_frame(pd.read_csv(split_path) if self.synthetic_mode and split_path.exists() else split_captures(self.captures,42)); self.show_capture()
    def show_capture(self):
        index=self.capture.currentIndex()
        if index<0 or index>=len(self.captures): return
        item=self.captures[index]
        for i,label in enumerate(self.previews,1): label.setPixmap(QPixmap(str(item.images[f"C{i}"])).scaled(180,105,Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def set_frame(self,frame):
        columns=[c for c in ["scene_id","capture_id","category","split","seed"] if c in frame.columns]; frame=frame[columns]; self.table.setRowCount(len(frame)); self.table.setColumnCount(len(columns)); self.table.setHorizontalHeaderLabels(columns)
        for r,row in frame.iterrows():
            for c,value in enumerate(row): self.table.setItem(r,c,QTableWidgetItem(str(value)))
        self.table.horizontalHeader().setStretchLastSection(True)
