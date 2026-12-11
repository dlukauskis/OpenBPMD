"""Command-line interfaces for OpenBPMD (`openbpmd` and `openbpmd-analyze`)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from openbpmd import __version__
from openbpmd.analysis import collect_results
from openbpmd.plotting import plot_all_reps
from openbpmd.simulation import DEFAULT_PLATFORM
from openbpmd.workflow import run_bpmd

DESCRIPTION = """\
OpenBPMD - an open source implementation of Binding Pose Metadynamics
(BPMD) with OpenMM. Replicates the protocol as described by
Clark et al. 2016 (DOI: 10.1021/acs.jctc.6b00201).

Runs ten 10 ns metadynamics simulations that bias the RMSD of the ligand.

The stability of the ligand is calculated using the ligand RMSD (PoseScore)
and the persistence of the original noncovalent interactions between the
protein and the ligand (ContactScore). Stable poses have a low RMSD and
a high fraction of the native contacts preserved until the end of the
simulation.

A composite score is calculated using the following formula:
CompScore = PoseScore - 5 * ContactScore
"""

ANALYZE_DESCRIPTION = """\
Analyses OpenBPMD simulations, generates time-resolved plots of CompScore,
PoseScore, and ContactScore, and calculates the final pose stability score
over the final fifth of each replica trajectory.
"""


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``openbpmd`` CLI."""
    parser = argparse.ArgumentParser(
        prog="openbpmd",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=DESCRIPTION,
    )
    parser.add_argument(
        "-s",
        "--structure",
        type=str,
        default="solvated.rst7",
        help="input structure file name (default: %(default)s)",
    )
    parser.add_argument(
        "-p",
        "--parameters",
        type=str,
        default="solvated.prm7",
        help="input topology file name (default: %(default)s)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=".",
        help="output location (default: %(default)s)",
    )
    parser.add_argument(
        "-lig_resname",
        "--lig-resname",
        dest="lig_resname",
        type=str,
        default="MOL",
        help="residue name of the ligand (default: %(default)s)",
    )
    parser.add_argument(
        "-nreps",
        "--nreps",
        dest="nreps",
        type=int,
        default=10,
        help="number of OpenBPMD repeats (default: %(default)i)",
    )
    parser.add_argument(
        "-hill_height",
        "--hill-height",
        dest="hill_height",
        type=float,
        default=0.3,
        help="metadynamics hill height in kcal/mol (default: %(default)f)",
    )
    parser.add_argument(
        "--sim-time",
        dest="sim_time",
        type=float,
        default=10.0,
        help="production simulation length per replica in ns (default: %(default)g)",
    )
    parser.add_argument(
        "--platform",
        type=str,
        default=DEFAULT_PLATFORM,
        help="OpenMM platform name (default: %(default)s)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="enable verbose debug logging",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | argparse.Namespace | None = None) -> int:
    """Entry point for the ``openbpmd`` CLI.

    Accepts either a CLI argument list (``Sequence[str]``), ``None`` (reads
    ``sys.argv``), or a pre-parsed ``argparse.Namespace`` (for legacy callers).
    """
    if isinstance(argv, argparse.Namespace):
        args = argv
    else:
        parser = build_parser()
        args = parser.parse_args(argv)

    _configure_logging(getattr(args, "verbose", False))
    run_bpmd(
        structure=args.structure,
        parameters=args.parameters,
        output=args.output,
        lig_resname=args.lig_resname,
        nreps=args.nreps,
        hill_height=args.hill_height,
        sim_time=getattr(args, "sim_time", 10.0),
        platform=getattr(args, "platform", DEFAULT_PLATFORM),
    )
    return 0


def build_analyze_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``openbpmd-analyze`` CLI."""
    parser = argparse.ArgumentParser(
        prog="openbpmd-analyze",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=ANALYZE_DESCRIPTION,
    )
    parser.add_argument(
        "-i",
        "--dir",
        type=str,
        required=True,
        help="directory where OpenBPMD simulations were run",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="output directory for plots and results.csv (default: '<dir>_results')",
    )
    parser.add_argument(
        "--sim-time",
        dest="sim_time",
        type=float,
        default=10.0,
        help="total simulation length in ns for plot x-axis (default: %(default)g)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="display plots interactively in addition to saving plots.png",
    )
    parser.add_argument(
        "-v",
        "--v",
        "--verbose",
        dest="verbose",
        action="store_true",
        default=False,
        help="enable verbose logging (default: %(default)s)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def analyze_main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``openbpmd-analyze`` CLI."""
    parser = build_analyze_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    input_dir = Path(args.dir)
    if args.output is not None:
        res_dir = Path(args.output)
    else:
        base_name = input_dir.name or input_dir.resolve().name
        res_dir = input_dir.parent / f"{base_name}_results"
    res_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.info("Reading '%s', writing to '%s'", input_dir, res_dir)

    plot_all_reps(
        input_dir,
        save_fig=res_dir / "plots.png",
        sim_time=args.sim_time,
        show=args.show,
    )
    collect_results(input_dir, res_dir)
    logger.info("Done")
    return 0
