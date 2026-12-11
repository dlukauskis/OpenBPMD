"""Trajectory scoring and result aggregation for OpenBPMD."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.analysis import contacts, rms
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

BPM_RESULTS_FILENAME = "bpm_results.csv"
SUMMARY_RESULTS_FILENAME = "results.csv"
_REP_DIR_PATTERN = re.compile(r"^rep_(\d+)$")


def _require_file(path: str | Path, label: str) -> Path:
    """Validate that a required file exists and return its Path."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: '{resolved}'")
    return resolved


def find_replica_dirs(in_dir: str | Path) -> list[Path]:
    """Find ``rep_*`` subdirectories inside ``in_dir``, sorted numerically by index.

    Parameters
    ----------
    in_dir : str or Path
        Directory containing ``rep_<idx>`` subdirectories.

    Returns
    -------
    list of Path
        Replica directories ordered by integer replica index.

    Raises
    ------
    FileNotFoundError
        If ``in_dir`` does not exist or contains no ``rep_*`` directories.
    """
    base = Path(in_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Run directory not found: '{base}'")

    matched: list[tuple[int, Path]] = []
    other: list[Path] = []
    for entry in base.iterdir():
        if entry.is_dir() and entry.name.startswith("rep_"):
            m = _REP_DIR_PATTERN.match(entry.name)
            if m:
                matched.append((int(m.group(1)), entry))
            else:
                other.append(entry)

    rep_dirs = [p for _, p in sorted(matched, key=lambda item: item[0])] + sorted(other)
    if not rep_dirs:
        raise FileNotFoundError(f"No rep_* directories found in '{base}'")
    return rep_dirs


def compute_comp_score(
    pose_scores: NDArray[np.floating],
    contact_scores: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Compute per-frame composite BPMD score (``PoseScore - 5 * ContactScore``).

    Parameters
    ----------
    pose_scores : ndarray
        Per-frame ligand heavy-atom RMSD values in Angstroms.
    contact_scores : ndarray
        Per-frame normalized contact persistence scores in ``[0, 1]``.

    Returns
    -------
    ndarray
        Per-frame composite scores.
    """
    pose_arr = np.asarray(pose_scores, dtype=float)
    contact_arr = np.asarray(contact_scores, dtype=float)
    if pose_arr.shape != contact_arr.shape:
        raise ValueError(
            f"PoseScore shape {pose_arr.shape} does not match "
            f"ContactScore shape {contact_arr.shape}."
        )
    return pose_arr - 5.0 * contact_arr


def get_contact_score(
    structure_file: str | Path,
    trajectory_file: str | Path,
    lig_resname: str,
) -> NDArray[np.floating]:
    """Compute the per-frame ContactScore from an OpenBPMD trajectory.

    Counts native heavy-atom contacts within ``3.5 A`` between the ligand and
    protein atoms initially within ``5.0 A`` of the ligand, normalized by the
    mean contact count over the first tenth of the trajectory and capped at 1.0.

    Parameters
    ----------
    structure_file : str or Path
        Centered equilibrated system PDB file used to start the simulation.
    trajectory_file : str or Path
        OpenBPMD trajectory file (e.g. ``trj.dcd``).
    lig_resname : str
        Residue name of the biased ligand.

    Returns
    -------
    ndarray
        ContactScore for every frame after frame 0.
    """
    struct_path = _require_file(structure_file, "Structure file")
    traj_path = _require_file(trajectory_file, "Trajectory file")

    u = mda.Universe(str(struct_path), str(traj_path))

    sel_donor = f"resname {lig_resname} and not name *H*"
    sel_acceptor = f"protein and not name H* and around 5 resname {lig_resname}"

    a_donors = u.select_atoms(sel_donor)
    if len(a_donors) == 0:
        raise ValueError(
            f"No ligand heavy atoms found for resname '{lig_resname}' "
            f"in '{struct_path}'."
        )
    a_acceptors = u.select_atoms(sel_acceptor)

    cont_analysis = contacts.Contacts(
        u,
        select=(sel_donor, sel_acceptor),
        refgroup=(a_donors, a_acceptors),
        radius=3.5,
    )
    cont_analysis.run()

    timeseries = (
        cont_analysis.results.timeseries
        if hasattr(cont_analysis, "results")
        else cont_analysis.timeseries
    )
    # Normalize by average contacts in the first tenth of the trajectory.
    frame_idx_first_tenth = max(2, int(len(timeseries) / 10))
    first_tenth_mean = np.mean(timeseries[1:frame_idx_first_tenth, 1])
    if first_tenth_mean == 0:
        normed_contacts = timeseries[1:, 1]
    else:
        normed_contacts = timeseries[1:, 1] / first_tenth_mean
    contact_scores = np.where(normed_contacts > 1, 1, normed_contacts)
    return contact_scores


def get_pose_score(
    structure_file: str | Path,
    trajectory_file: str | Path,
    lig_resname: str,
) -> NDArray[np.floating]:
    """Compute the per-frame PoseScore (backbone-aligned ligand RMSD in Angstroms).

    Parameters
    ----------
    structure_file : str or Path
        Centered equilibrated system PDB file used to start the simulation.
    trajectory_file : str or Path
        OpenBPMD trajectory file (e.g. ``trj.dcd``).
    lig_resname : str
        Residue name of the biased ligand.

    Returns
    -------
    ndarray
        PoseScore (in Angstroms) for every frame after frame 0.
    """
    struct_path = _require_file(structure_file, "Structure file")
    traj_path = _require_file(trajectory_file, "Trajectory file")

    u = mda.Universe(str(struct_path), str(traj_path))
    lig_sel = f"resname {lig_resname} and not name H*"
    if len(u.select_atoms(lig_sel)) == 0:
        raise ValueError(
            f"No ligand heavy atoms found for resname '{lig_resname}' "
            f"in '{struct_path}'."
        )

    r = rms.RMSD(
        u,
        select="backbone",
        groupselections=[lig_sel],
        ref_frame=0,
    ).run()

    rmsd_results = r.results.rmsd if hasattr(r, "results") else r.rmsd
    return rmsd_results[1:, -1]


def analyze_replica(
    structure_file: str | Path,
    trajectory_file: str | Path,
    lig_resname: str,
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute per-frame PoseScore, ContactScore, and CompScore for one replica.

    Parameters
    ----------
    structure_file : str or Path
        Centered equilibrated PDB file.
    trajectory_file : str or Path
        Production trajectory file (``trj.dcd``).
    lig_resname : str
        Ligand residue name.
    out_csv : str or Path, optional
        If provided, write the scores DataFrame to this CSV path.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``['CompScore', 'PoseScore', 'ContactScore']``.
    """
    pose_scores = get_pose_score(structure_file, trajectory_file, lig_resname)
    contact_scores = get_contact_score(structure_file, trajectory_file, lig_resname)
    comp_scores = compute_comp_score(pose_scores, contact_scores)

    df = pd.DataFrame(
        {
            "CompScore": comp_scores,
            "PoseScore": pose_scores,
            "ContactScore": contact_scores,
        }
    )
    if out_csv is not None:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("Wrote per-replica scores to '%s'", out_path)
    return df


def collect_results(in_dir: str | Path, out_dir: str | Path) -> pd.DataFrame:
    """Aggregate time-resolved replica scores over the final fifth of each trajectory.

    Reads ``rep_*/bpm_results.csv`` under ``in_dir``, takes the final 20% of frames
    from each replica, computes the overall mean and standard deviation, and writes
    ``results.csv`` into ``out_dir``.

    Parameters
    ----------
    in_dir : str or Path
        Directory containing ``rep_*`` subdirectories.
    out_dir : str or Path
        Directory where ``results.csv`` will be written.

    Returns
    -------
    pandas.DataFrame
        Single-row summary DataFrame rounded to 3 decimal places.
    """
    rep_dirs = find_replica_dirs(in_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    comp_list: list[NDArray[np.floating]] = []
    contact_list: list[NDArray[np.floating]] = []
    pose_list: list[NDArray[np.floating]] = []

    for rep_dir in rep_dirs:
        csv_path = _require_file(
            rep_dir / BPM_RESULTS_FILENAME, f"Replica results CSV in '{rep_dir}'"
        )
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError(f"Replica results CSV is empty: '{csv_path}'")
        final_fifth = max(1, round(len(df["CompScore"].values) / 5))
        comp_list.append(df["CompScore"].values[-final_fifth:])
        contact_list.append(df["ContactScore"].values[-final_fifth:])
        pose_list.append(df["PoseScore"].values[-final_fifth:])

    comp_vals = np.concatenate(comp_list)
    pose_vals = np.concatenate(pose_list)
    contact_vals = np.concatenate(contact_list)

    summary = {
        "CompScore": [float(np.mean(comp_vals))],
        "CompScoreSD": [float(np.std(comp_vals))],
        "PoseScore": [float(np.mean(pose_vals))],
        "PoseScoreSD": [float(np.std(pose_vals))],
        "ContactScore": [float(np.mean(contact_vals))],
        "ContactScoreSD": [float(np.std(contact_vals))],
    }

    results_df = pd.DataFrame(data=summary).round(3)
    results_csv = out_path / SUMMARY_RESULTS_FILENAME
    results_df.to_csv(results_csv, index=False)
    logger.info("Wrote pose summary scores to '%s'", results_csv)
    return results_df


# Backward-compatible re-exports for callers importing plotting helpers from analysis.
from openbpmd.plotting import plot_all_reps, single_rep_plot  # noqa: E402, F401
