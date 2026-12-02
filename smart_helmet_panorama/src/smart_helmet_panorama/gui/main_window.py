from pathlib import Path
from PySide6.QtWidgets import QApplication,QMainWindow,QTabWidget
from PySide6.QtGui import QFont,QFontDatabase
from .training_tab import TrainingTab
from .reconstruction_tab import ReconstructionTab
from .evaluation_tab import EvaluationTab

STYLE="""QMainWindow,QWidget{background:#f7f9fb;color:#16212b;font-family:'Segoe UI';font-size:11pt} QTabWidget::pane{border:1px solid #b9c6d0} QTabBar::tab{background:#dfe8ef;padding:10px 22px} QTabBar::tab:selected{background:#fff;color:#15557a} QGroupBox{font-weight:600;border:1px solid #bbc8d1;margin-top:12px;padding:12px} #demoNotice{background:#fff0c2;color:#6d4b00;padding:8px;font-weight:700;border:1px solid #d7b24e} #researchNotice{background:#e4f3ea;color:#174f2c;padding:8px;font-weight:700;border:1px solid #75ad89} QPushButton{background:#2b6f96;color:white;padding:7px 18px;border-radius:3px} QHeaderView::section{background:#dfe8ef;padding:6px;font-weight:600}"""

def project_root() -> Path:
    """Locate the source distribution independently of the IDE working directory."""
    packaged_root=Path(__file__).resolve().parents[3]
    if (packaged_root/"configs"/"reconstruction.yaml").exists():
        return packaged_root
    return Path.cwd().resolve()

class MainWindow(QMainWindow):
    def __init__(self,root:Path|None=None,demo_mode:bool=False,synthetic_mode:bool=False):
        super().__init__(); self.root=Path(root).resolve() if root else project_root(); self.demo_mode=demo_mode; self.synthetic_mode=synthetic_mode
        mode="Explicit Test Data" if demo_mode else "Synthetic Research Data" if synthetic_mode else "Research Mode"
        self.setWindowTitle("Smart Helmet Spherical Panorama Research System - "+mode); self.resize(1400,900); self.setStyleSheet(STYLE)
        self.tabs=QTabWidget(); self.training_tab=TrainingTab(self.root,demo_mode,synthetic_mode); self.reconstruction_tab=ReconstructionTab(self.root,demo_mode,synthetic_mode); self.evaluation_tab=EvaluationTab(self.root,demo_mode)
        self.tabs.addTab(self.training_tab,"Training"); self.tabs.addTab(self.reconstruction_tab,"Reconstruction"); self.tabs.addTab(self.evaluation_tab,"Evaluation")
        self.reconstruction_tab.evaluation_started.connect(self.evaluation_tab.evaluation_started); self.reconstruction_tab.evaluation_finished.connect(self.evaluation_tab.evaluation_finished)
        self.setCentralWidget(self.tabs); self.statusBar().showMessage("RESEARCH MODE" if not demo_mode else "EXPLICIT TEST DATA")

def configure_application_font(app):
    font_dir=Path("C:/Windows/Fonts")
    for name in ("segoeui.ttf","segoeuib.ttf","arial.ttf"):
        path=font_dir/name
        if path.exists(): QFontDatabase.addApplicationFont(str(path))
    app.setFont(QFont("Segoe UI",10))

def run(demo_mode:bool=False,synthetic_mode:bool=False,root:Path|None=None):
    app=QApplication.instance() or QApplication([]); configure_application_font(app); window=MainWindow(root=root,demo_mode=demo_mode,synthetic_mode=synthetic_mode); window.show(); return app.exec()
if __name__=="__main__": raise SystemExit(run())
