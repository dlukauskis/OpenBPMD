"""End-to-end OpenBPMD workflow orchestration."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from openbpmd.analysis import BPM_RESULTS_FILENAME, analyze_replica, collect_results
from openbpmd.simulation import (
    DEFAULT_PLATFORM,
    center_structure,
    equilibrate,
    minimize,
    produce,
)

logger = logging.getLogger(__name__)


def run_bpmd(
    structure: str | Path,
    parameters: str | Path,
    output: str | Path = ".",
    *,
    lig_resname: str = "MOL",
    nreps: int = 10,
    hill_height: float = 0.3,
    sim_time: float = 10,
    platform: str = DEFAULT_PLATFORM,
) -> pd.DataFrame:
    """Run the complete OpenBPMD pipeline for a protein-ligand pose.

    Steps executed (skipping stages whose outputs already exist):
    1. Energy minimization (``minimized_system.pdb``).
    2. 500 ps restrained NVT equilibration (``equil_system.pdb``).
    3. PBC imaging/centering of the equilibrated PDB (``centred_equil_system.pdb``).
    4. ``nreps`` independent well-tempered metadynamics production replicas and
       per-replica scoring (``rep_<idx>/bpm_results.csv``).
    5. Final-fifth aggregation across all replicas (``results.csv``).

    Parameters
    ----------
    structure : str or Path
        Input coordinate file (Amber ``.rst7`` or GROMACS ``.gro``).
    parameters : str or Path
        Input parameter/topology file (Amber ``.prm7`` or GROMACS ``.top``).
    output : str or Path, optional
        Output directory (default: ``'.'``).
    lig_resname : str, optional
        Residue name of the ligand (default: ``'MOL'``).
    nreps : int, optional
        Number of repeat metadynamics simulations (default: ``10``).
    hill_height : float, optional
        Metadynamics hill height in kcal/mol (default: ``0.3``).
    sim_time : float, optional
        Length of each production simulation in ns (default: ``10``).
    platform : str, optional
        OpenMM platform name (default: ``'CUDA'``).

    Returns
    -------
    pandas.DataFrame
        Pose-level summary scores written to ``<output>/results.csv``.
    """
    if nreps < 1:
        raise ValueError(f"nreps must be at least 1, got {nreps}.")

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    min_file_name = "minimized_system.pdb"
    min_pdb = out_dir / min_file_name
    if not min_pdb.is_file():
        logger.info("Minimizing system...")
        minimize(
            parameters,
            structure,
            out_dir,
            min_file_name,
            platform_name=platform,
        )

    eq_file_name = "equil_system.pdb"
    eq_pdb = out_dir / eq_file_name
    if not eq_pdb.is_file():
        logger.info("Equilibrating system...")
        equilibrate(
            min_pdb,
            parameters,
            structure,
            out_dir,
            eq_file_name,
            platform_name=platform,
        )

    cent_eq_pdb = out_dir / f"centred_{eq_file_name}"
    if eq_pdb.is_file() and not cent_eq_pdb.is_file():
        center_structure(eq_pdb, parameters, structure, cent_eq_pdb)

    for idx in range(nreps):
        rep_dir = out_dir / f"rep_{idx}"
        rep_dir.mkdir(parents=True, exist_ok=True)

        rep_csv = rep_dir / BPM_RESULTS_FILENAME
        if rep_csv.is_file():
            logger.info("Skipping replica %d ('%s' already exists)", idx, rep_csv)
            continue

        trj_path = produce(
            out_dir,
            idx,
            lig_resname,
            eq_pdb,
            parameters,
            structure,
            hill_height,
            sim_time,
            platform_name=platform,
        )
        analyze_replica(cent_eq_pdb, trj_path, lig_resname, out_csv=rep_csv)

    return collect_results(out_dir, out_dir)
