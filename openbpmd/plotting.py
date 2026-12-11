"""Matplotlib plotting utilities for OpenBPMD score trajectories."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from openbpmd.analysis import BPM_RESULTS_FILENAME, find_replica_dirs

logger = logging.getLogger(__name__)


def single_rep_plot(
    bpm_results_f: str | Path,
    sim_time: float = 10.0,
    *,
    save_fig: str | Path | bool = False,
    show: bool = True,
) -> Figure:
    """Plot time-resolved OpenBPMD scores from a single replica.

    Parameters
    ----------
    bpm_results_f : str or Path
        Path to a replica's ``bpm_results.csv`` file.
    sim_time : float, optional
        Total simulation length in ns for the x-axis (default: ``10.0``).
    save_fig : str, Path, or bool, optional
        Destination path to save the figure, or ``False`` to skip saving.
    show : bool, optional
        Whether to call ``plt.show()`` (default: ``True``). Set to ``False``
        in headless/batch environments.

    Returns
    -------
    matplotlib.figure.Figure
        The generated matplotlib Figure.
    """
    csv_path = Path(bpm_results_f)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Replica results file not found: '{csv_path}'")

    parts = csv_path.parts
    rep_id = parts[-2] if len(parts) >= 2 else ""
    pose_name = parts[-3] if len(parts) >= 3 else ""

    df = pd.read_csv(csv_path)
    time_sequence = np.linspace(0, sim_time, df.shape[0])

    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3, figsize=(13, 4))
    fig.suptitle(f"Results for {pose_name}, {rep_id}")

    ax1.set_title("CompScore")
    ax1.plot(time_sequence, df["CompScore"], color="blue")
    ax1.set_xlabel("time(ns)")
    ax1.set_ylabel("CompScore")
    ax1.set_ylim(-6, 6)

    ax2.set_title("PoseScore")
    ax2.plot(time_sequence, df["PoseScore"], color="darkorange")
    ax2.set_xlabel("time(ns)")
    ax2.set_ylabel("PoseScore")
    ax2.set_ylim(0, 5)

    ax3.set_title("ContactScore")
    ax3.plot(time_sequence, df["ContactScore"], color="green")
    ax3.set_xlabel("time(ns)")
    ax3.set_ylabel("ContactScore")
    ax3.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    if save_fig:
        out_path = Path(save_fig)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        logger.info("Saved single-replica plot to '%s'", out_path)
    if show:
        plt.show()
    return fig


def plot_all_reps(
    run_dir: str | Path,
    save_fig: str | Path | bool = False,
    sim_time: float = 10.0,
    *,
    show: bool = True,
) -> Figure:
    """Plot mean +/- SD OpenBPMD scores across all replicas in ``run_dir``.

    Parameters
    ----------
    run_dir : str or Path
        Directory containing ``rep_*`` subdirectories from an OpenBPMD run.
    save_fig : str, Path, or bool, optional
        Destination path to save the figure, or ``False`` to skip saving.
    sim_time : float, optional
        Total simulation length in ns for the x-axis (default: ``10.0``).
    show : bool, optional
        Whether to call ``plt.show()`` (default: ``True``). Set to ``False``
        in headless/batch environments.

    Returns
    -------
    matplotlib.figure.Figure
        The generated matplotlib Figure.
    """
    run_path = Path(run_dir)
    pose_name = run_path.resolve().name if run_path.name == "" else run_path.name
    rep_dirs = find_replica_dirs(run_path)

    dfs = [pd.read_csv(rep_dir / BPM_RESULTS_FILENAME) for rep_dir in rep_dirs]
    n_reps = len(dfs)
    n_frames = min(len(df) for df in dfs)

    comp_scores = np.vstack([df["CompScore"].values[:n_frames] for df in dfs])
    pose_scores = np.vstack([df["PoseScore"].values[:n_frames] for df in dfs])
    contact_scores = np.vstack([df["ContactScore"].values[:n_frames] for df in dfs])

    avg_comp = np.mean(comp_scores, axis=0)
    avg_pose = np.mean(pose_scores, axis=0)
    avg_contact = np.mean(contact_scores, axis=0)

    std_comp = np.std(comp_scores, axis=0)
    std_pose = np.std(pose_scores, axis=0)
    std_contact = np.std(contact_scores, axis=0)

    time_sequence = np.linspace(0, sim_time, n_frames)

    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3, figsize=(13, 4))
    fig.suptitle(f"Results for {pose_name}, {n_reps} repeats")

    ax1.set_title("CompScore")
    ax1.plot(time_sequence, avg_comp, color="blue")
    ax1.fill_between(
        time_sequence,
        avg_comp - std_comp,
        avg_comp + std_comp,
        color="blue",
        alpha=0.3,
        lw=0,
    )
    ax1.set_xlabel("time(ns)")
    ax1.set_ylabel("CompScore")
    ax1.set_ylim(-6, 6)

    ax2.set_title("PoseScore")
    ax2.plot(time_sequence, avg_pose, color="darkorange")
    ax2.fill_between(
        time_sequence,
        avg_pose - std_pose,
        avg_pose + std_pose,
        color="darkorange",
        alpha=0.3,
        lw=0,
    )
    ax2.set_xlabel("time(ns)")
    ax2.set_ylabel("PoseScore")
    ax2.set_ylim(0, 5)

    ax3.set_title("ContactScore")
    ax3.plot(time_sequence, avg_contact, color="green")
    ax3.fill_between(
        time_sequence,
        avg_contact - std_contact,
        avg_contact + std_contact,
        color="green",
        alpha=0.3,
        lw=0,
    )
    ax3.set_xlabel("time(ns)")
    ax3.set_ylabel("ContactScore")
    ax3.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    if save_fig:
        out_path = Path(save_fig)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        logger.info("Saved multi-replica plot to '%s'", out_path)
    if show:
        plt.show()
    return fig
