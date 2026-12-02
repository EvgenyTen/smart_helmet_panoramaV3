from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_metric(frame: pd.DataFrame, column: str, ylabel: str, output: str | Path, title: str) -> bool:
    numeric = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(dtype=float)
    valid = frame.loc[numeric.notna()].copy()
    if valid.empty: return False
    valid[column] = numeric[numeric.notna()]
    fig, ax = plt.subplots(figsize=(7.4, 4.3)); ax.bar(valid["Method"], valid[column], color="#3478a8")
    ax.set(xlabel="Method", ylabel=ylabel, title=title); ax.grid(axis="y", alpha=.25); ax.tick_params(axis="x", rotation=18)
    fig.tight_layout(); Path(output).parent.mkdir(parents=True, exist_ok=True); fig.savefig(output, dpi=300); plt.close(fig); return True
