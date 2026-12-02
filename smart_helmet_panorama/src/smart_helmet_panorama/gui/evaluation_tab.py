from pathlib import Path

import pandas as pd
from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import DEMO_NOTICE
from .process_runner import start_package_module


class EvaluationTab(QWidget):
    DISPLAY_COLUMNS = [
        "Method",
        "Adaptive Seam",
        "Alignment Error",
        "Median Overlap Error",
        "Inlier Ratio",
        "SSIM",
        "PSNR",
        "Seam Error",
        "Runtime",
        "Total Runtime",
        "AI Activated Pairs",
        "Evaluated Overlap Pairs",
        "AI Activation Rate",
        "Evaluated Captures",
        "Completed Captures",
        "Failed Captures",
        "Status",
        "Failure Details",
    ]
    COLUMN_NAMES = {
        "Alignment Error": "Align. error (px)",
        "Median Overlap Error": "Median error (px)",
        "Inlier Ratio": "Inlier ratio",
        "PSNR": "PSNR (dB)",
        "Seam Error": "Seam error",
        "Runtime": "Mean runtime (ms)",
        "Total Runtime": "Total runtime (ms)",
        "AI Activated Pairs": "AI activated pairs",
        "Evaluated Overlap Pairs": "Overlap pairs checked",
        "AI Activation Rate": "AI pair activation (%)",
        "Evaluated Captures": "Captures",
        "Completed Captures": "Completed",
        "Failed Captures": "Failed",
        "Failure Details": "Failure / unavailable reason",
    }
    NUMERIC_COLUMNS = {
        "Align. error (px)",
        "Median error (px)",
        "Inlier ratio",
        "SSIM",
        "PSNR (dB)",
        "Seam error",
        "Mean runtime (ms)",
        "Total runtime (ms)",
    }

    def __init__(self, root: Path, demo_mode: bool = False):
        super().__init__()
        self.root = root
        self.demo_mode = demo_mode
        self.process = QProcess(self)
        layout = QVBoxLayout(self)

        note = QLabel(DEMO_NOTICE if demo_mode else "RESEARCH MODE")
        note.setObjectName("demoNotice" if demo_mode else "researchNotice")
        note.setAlignment(Qt.AlignCenter)
        layout.addWidget(note)

        controls = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh metrics")
        self.export_button = QPushButton("Export tables / reports")
        self.refresh_button.clicked.connect(self.refresh)
        self.export_button.clicked.connect(self.export)
        controls.addWidget(self.refresh_button)
        controls.addWidget(self.export_button)
        controls.addStretch()
        layout.addLayout(controls)

        self.run_notice = QLabel("")
        self.run_notice.setWordWrap(True)
        self.run_notice.setAlignment(Qt.AlignCenter)
        self.run_notice.hide()
        layout.addWidget(self.run_notice)

        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setMinimumHeight(235)
        layout.addWidget(self.table)

        self.metric_note = QLabel(
            "N/A means that a metric is scientifically unavailable for this run. "
            "SSIM and PSNR require a valid reference panorama; they are not calculated against an unrelated image. "
            "AI pair activation is calculated as activated overlap pairs / checked overlap pairs. "
            "A single-capture percentage and a dataset aggregate therefore describe different scopes. "
            "Proposed seam OFF and ON are evaluated separately with all other settings unchanged."
        )
        self.metric_note.setWordWrap(True)
        self.metric_note.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.metric_note)

        self.charts = QLabel()
        self.charts.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.charts, 1)
        self.runtime_note = QLabel(
            "Runtime chart: mean total reconstruction time per method. "
            "Stage-by-stage Runtime Breakdown is exported from the latest completed Proposed run."
        )
        self.runtime_note.setWordWrap(True)
        self.runtime_note.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.runtime_note)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)

        if self._summary_path().exists():
            self.refresh()
        else:
            self.status.setText("No evaluation results yet. Run Evaluate selected capture in the Reconstruction tab first.")

    def _summary_path(self) -> Path:
        return self.root / ("artifacts/demo/metrics/evaluation_summary.csv" if self.demo_mode else "artifacts/metrics/evaluation_summary.csv")

    def _read_frame(self) -> pd.DataFrame:
        csv = self._summary_path()
        if not csv.exists():
            return pd.DataFrame()
        frame = pd.read_csv(csv, keep_default_na=False)
        is_demo = frame["Data Mode"].eq("DEMO").all() if "Data Mode" in frame else False
        if is_demo != self.demo_mode:
            return pd.DataFrame()
        selected = [column for column in self.DISPLAY_COLUMNS if column in frame]
        frame = frame[selected].rename(columns=self.COLUMN_NAMES)
        if "Method" in frame:
            frame["Method"] = frame["Method"].replace({
                "proposed_seam_off": "Proposed seam OFF",
                "proposed_seam_on": "Proposed seam ON",
            })
        for column in self.NUMERIC_COLUMNS.intersection(frame.columns):
            frame[column] = frame[column].map(self._format_metric)
        if "AI pair activation (%)" in frame:
            frame["AI pair activation (%)"] = frame["AI pair activation (%)"].map(self._format_percentage)
        return frame

    @staticmethod
    def _format_metric(value) -> str:
        if str(value).strip() in {"", "N/A", "nan", "None"}:
            return "N/A"
        try:
            return f"{float(value):.3f}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _format_percentage(value) -> str:
        if str(value).strip() in {"", "N/A", "nan", "None"}:
            return "N/A"
        try:
            return f"{float(value) * 100:.1f}%"
        except (TypeError, ValueError):
            return str(value)

    def refresh(self):
        if not self._summary_path().exists():
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.charts.clear()
            self.status.setText("No evaluation results found. Run Evaluate selected capture in the Reconstruction tab first.")
            return
        frame = self._read_frame()
        if frame.empty:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.charts.clear()
            self.status.setText("Results exist for a different data mode or contain no displayable rows.")
            return
        self.set_frame(frame)
        image = self.root / ("artifacts/demo/figures/lut_runtime_comparison.png" if self.demo_mode else "artifacts/figures/runtime_comparison.png")
        if image.exists():
            self.charts.setPixmap(QPixmap(str(image)).scaled(950, 390, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if self.demo_mode:
            self.runtime_note.setText(
                "Demo cache benchmark: direct geometry and spherical-map calculation versus reuse of the pre-calculated LUT. "
                "The method runtime values remain available in the table above."
            )
        failed = 0
        if "Failed" in frame:
            failed = int(pd.to_numeric(frame["Failed"], errors="coerce").fillna(0).sum())
        if failed:
            self.run_notice.setText(
                f"Evaluation finished with {failed} failed or unavailable capture-method jobs. "
                "See the Status and Failure / unavailable reason columns."
            )
            self.run_notice.setStyleSheet(
                "background:#fff0c2;color:#6d4b00;padding:8px;font-weight:600;border:1px solid #d7b24e"
            )
            self.run_notice.show()
            self.status.setText(f"Loaded {len(frame)} method results; some results are unavailable.")
        else:
            self.run_notice.hide()
            self.status.setText(f"Loaded {len(frame)} complete method results from evaluation_summary.csv.")

    def evaluation_started(self, captures: int, methods: int):
        self.table.setRowCount(0)
        self.table.setColumnCount(0)
        self.charts.clear()
        self.refresh_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.run_notice.setText(
            f"Evaluation is running: {captures} captures x {methods} methods. "
            "Previous results are hidden until the new run completes."
        )
        self.run_notice.setStyleSheet(
            "background:#fff0c2;color:#6d4b00;padding:8px;font-weight:600;border:1px solid #d7b24e"
        )
        self.run_notice.show()
        self.status.setText("Waiting for the evaluation run to complete...")

    def evaluation_finished(self, success: bool):
        self.refresh_button.setEnabled(True)
        self.export_button.setEnabled(True)
        if success:
            self.refresh()
        else:
            self.run_notice.setText("Evaluation did not complete. Previous saved metrics were not overwritten.")
            self.run_notice.setStyleSheet(
                "background:#fde7e7;color:#7a1f1f;padding:8px;font-weight:600;border:1px solid #c77"
            )
            self.run_notice.show()
            self.status.setText("Evaluation failed or was stopped. See the Reconstruction status for details.")

    def export(self):
        if self.process.state() != QProcess.NotRunning:
            return
        self.status.setText("Exporting tables and reports...")
        self.refresh_button.setEnabled(False)
        self.export_button.setEnabled(False)
        args = (["--artifact-root", "artifacts/demo", "--training-config", "configs/demo_training.yaml"]
                if self.demo_mode else [])
        start_package_module(self.process, self.root, "smart_helmet_panorama.cli.export_thesis_artifacts", args)

    def process_finished(self, code, status):
        output = bytes(self.process.readAllStandardOutput()).decode(errors="replace") + bytes(
            self.process.readAllStandardError()
        ).decode(errors="replace")
        self.refresh_button.setEnabled(True)
        self.export_button.setEnabled(True)
        if code == 0:
            self.refresh()
            self.status.setText("Tables and reports exported successfully.")
        else:
            self.status.setText(
                "Export failed: " + (output.strip().splitlines()[-1] if output.strip() else f"exit code {code}")
            )
        self.status.setToolTip(output)

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.refresh_button.setEnabled(True)
            self.export_button.setEnabled(True)
            self.status.setText("Export failed to start. Verify the Python environment and installed dependencies.")

    def set_frame(self, frame: pd.DataFrame):
        self.table.setRowCount(len(frame))
        self.table.setColumnCount(len(frame.columns))
        self.table.setHorizontalHeaderLabels(list(frame.columns))
        for row_index, row in frame.iterrows():
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                self.table.setItem(row_index, column_index, item)
        widths = {
            "Method": 165,
            "Adaptive Seam": 115,
            "Align. error (px)": 125,
            "Median error (px)": 125,
            "Inlier ratio": 100,
            "SSIM": 85,
            "PSNR (dB)": 95,
            "Seam error": 105,
            "Mean runtime (ms)": 135,
            "Total runtime (ms)": 135,
            "AI activated pairs": 125,
            "Overlap pairs checked": 145,
            "AI pair activation (%)": 145,
            "Captures": 80,
            "Completed": 90,
            "Failed": 75,
            "Status": 245,
            "Failure / unavailable reason": 420,
        }
        for index, column in enumerate(frame.columns):
            self.table.setColumnWidth(index, widths.get(column, 110))
        self.table.horizontalHeader().setStretchLastSection(False)
