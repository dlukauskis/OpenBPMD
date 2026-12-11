"""Unit and integration tests for OpenBPMD."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openbpmd import analysis, cli, plotting, simulation, workflow

FILES_DIR = Path(__file__).parent / "files"
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def test_get_pose_score() -> None:
    """Verify get_pose_score() reproduces the reference score array."""
    pose_score_arr = analysis.get_pose_score(
        FILES_DIR / "solute.pdb",
        FILES_DIR / "solute.dcd",
        "MOL",
    )
    known_pose_score_arr = np.load(FILES_DIR / "reference_score_arrs.npy")[0]
    assert np.all(pose_score_arr == known_pose_score_arr)


def test_get_contact_score() -> None:
    """Verify get_contact_score() reproduces the reference score array."""
    contact_score_arr = analysis.get_contact_score(
        FILES_DIR / "solute.pdb",
        FILES_DIR / "solute.dcd",
        "MOL",
    )
    known_contact_score_arr = np.load(FILES_DIR / "reference_score_arrs.npy")[1]
    assert np.all(contact_score_arr == known_contact_score_arr)


def test_get_scores_validation() -> None:
    """Verify missing files and invalid ligand names raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        analysis.get_pose_score(FILES_DIR / "missing.pdb", FILES_DIR / "solute.dcd", "MOL")

    with pytest.raises(ValueError, match="No ligand heavy atoms"):
        analysis.get_pose_score(FILES_DIR / "solute.pdb", FILES_DIR / "solute.dcd", "NOPE")

    with pytest.raises(ValueError, match="No ligand heavy atoms"):
        analysis.get_contact_score(
            FILES_DIR / "solute.pdb", FILES_DIR / "solute.dcd", "NOPE"
        )


def test_analyze_replica(tmp_path: Path) -> None:
    """Verify analyze_replica() computes CompScore = PoseScore - 5 * ContactScore."""
    out_csv = tmp_path / "rep_0" / analysis.BPM_RESULTS_FILENAME
    df = analysis.analyze_replica(
        FILES_DIR / "solute.pdb",
        FILES_DIR / "solute.dcd",
        "MOL",
        out_csv=out_csv,
    )
    assert out_csv.is_file()
    assert list(df.columns) == ["CompScore", "PoseScore", "ContactScore"]
    ref = np.load(FILES_DIR / "reference_score_arrs.npy")
    np.testing.assert_allclose(df["PoseScore"].values, ref[0])
    np.testing.assert_allclose(df["ContactScore"].values, ref[1])
    np.testing.assert_allclose(df["CompScore"].values, ref[0] - 5.0 * ref[1])


def test_compute_comp_score_shape_mismatch() -> None:
    """Verify compute_comp_score() rejects mismatched array shapes."""
    with pytest.raises(ValueError, match="does not match"):
        analysis.compute_comp_score(np.zeros(5), np.zeros(4))


def test_collect_results(tmp_path: Path) -> None:
    """Verify collect_results() writes results.csv from reference replica fixtures."""
    summary_df = analysis.collect_results(FILES_DIR, tmp_path)
    out_csv = tmp_path / analysis.SUMMARY_RESULTS_FILENAME
    assert out_csv.is_file()
    loaded = pd.read_csv(out_csv)
    pd.testing.assert_frame_equal(summary_df, loaded)
    assert list(loaded.columns) == [
        "CompScore",
        "CompScoreSD",
        "PoseScore",
        "PoseScoreSD",
        "ContactScore",
        "ContactScoreSD",
    ]


def test_collect_results_variable_frames_final_fifth(tmp_path: Path) -> None:
    """Verify collect_results() scores only the final fifth regardless of frame count."""
    for rep_idx in range(3):
        rep_dir = tmp_path / f"rep_{rep_idx}"
        rep_dir.mkdir()
        # 50 frames total -> final fifth is last 10 frames.
        df = pd.DataFrame(
            {
                "CompScore": np.concatenate([np.full(40, 99.0), np.full(10, -3.0)]),
                "PoseScore": np.concatenate([np.full(40, 50.0), np.full(10, 2.0)]),
                "ContactScore": np.concatenate([np.zeros(40), np.ones(10)]),
            }
        )
        df.to_csv(rep_dir / analysis.BPM_RESULTS_FILENAME, index=False)

    res = analysis.collect_results(tmp_path, tmp_path)
    assert res["CompScore"].iloc[0] == -3.0
    assert res["PoseScore"].iloc[0] == 2.0
    assert res["ContactScore"].iloc[0] == 1.0
    assert res["CompScoreSD"].iloc[0] == 0.0


def test_find_replica_dirs_numeric_order(tmp_path: Path) -> None:
    """Verify rep_* directories are sorted numerically (rep_2 before rep_10)."""
    for idx in [0, 1, 2, 10, 11]:
        (tmp_path / f"rep_{idx}").mkdir()
    dirs = analysis.find_replica_dirs(tmp_path)
    assert [d.name for d in dirs] == ["rep_0", "rep_1", "rep_2", "rep_10", "rep_11"]


def test_find_replica_dirs_missing(tmp_path: Path) -> None:
    """Verify missing or empty run directories raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        analysis.find_replica_dirs(tmp_path)

    with pytest.raises(FileNotFoundError):
        analysis.find_replica_dirs(tmp_path / "does_not_exist")


def test_plotting_headless_and_variable_frames(tmp_path: Path) -> None:
    """Verify plotting works headlessly with arbitrary frame counts and trailing slashes."""
    run_dir = tmp_path / "pose_a"
    for rep_idx in range(2):
        rep_dir = run_dir / f"rep_{rep_idx}"
        rep_dir.mkdir(parents=True)
        n_frames = 40
        df = pd.DataFrame(
            {
                "CompScore": np.linspace(-2.0, -1.0, n_frames),
                "PoseScore": np.linspace(0.5, 1.5, n_frames),
                "ContactScore": np.linspace(0.9, 0.7, n_frames),
            }
        )
        df.to_csv(rep_dir / analysis.BPM_RESULTS_FILENAME, index=False)

    all_png = tmp_path / "all_reps.png"
    fig_all = plotting.plot_all_reps(f"{run_dir}/", save_fig=all_png, sim_time=5.0, show=False)
    assert all_png.is_file()
    assert "pose_a" in fig_all._suptitle.get_text()
    plt.close(fig_all)

    single_png = tmp_path / "single_rep.png"
    fig_single = plotting.single_rep_plot(
        run_dir / "rep_0" / analysis.BPM_RESULTS_FILENAME,
        sim_time=5.0,
        save_fig=single_png,
        show=False,
    )
    assert single_png.is_file()
    plt.close(fig_single)


def test_cli_parsers_and_analyze_main(tmp_path: Path) -> None:
    """Verify CLI flag parsing (including legacy flags) and openbpmd-analyze CLI."""
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "-s",
            "in.gro",
            "-p",
            "in.top",
            "-o",
            "out",
            "-lig_resname",
            "LIG",
            "-nreps",
            "5",
            "-hill_height",
            "0.4",
        ]
    )
    assert args.structure == "in.gro"
    assert args.parameters == "in.top"
    assert args.output == "out"
    assert args.lig_resname == "LIG"
    assert args.nreps == 5
    assert args.hill_height == pytest.approx(0.4)
    assert args.platform == "CUDA"

    # Also test modern double-dash flags.
    args_modern = parser.parse_args(
        ["--lig-resname", "DRG", "--nreps", "3", "--hill-height", "0.25", "--sim-time", "4"]
    )
    assert args_modern.lig_resname == "DRG"
    assert args_modern.nreps == 3
    assert args_modern.hill_height == pytest.approx(0.25)
    assert args_modern.sim_time == pytest.approx(4.0)

    # End-to-end openbpmd-analyze test with trailing slash.
    unstable_src = EXAMPLES_DIR / "unstable_pose"
    if unstable_src.is_dir():
        pose_copy = tmp_path / "unstable_pose"
        shutil.copytree(unstable_src, pose_copy)
        rc = cli.analyze_main(["-i", f"{pose_copy}/"])
        assert rc == 0
        res_dir = tmp_path / "unstable_pose_results"
        assert (res_dir / "plots.png").is_file()
        assert (res_dir / "results.csv").is_file()
        got = pd.read_csv(res_dir / "results.csv")
        expected = pd.read_csv(unstable_src / "results.csv")
        pd.testing.assert_frame_equal(got, expected)
        plt.close("all")


def test_simulation_input_validation(tmp_path: Path) -> None:
    """Verify simulation functions validate inputs and default to CUDA."""
    assert simulation.DEFAULT_PLATFORM == "CUDA"

    with pytest.raises(FileNotFoundError):
        simulation.minimize(tmp_path / "missing.prm7", tmp_path / "missing.rst7", tmp_path)

    with pytest.raises(ValueError, match="set_hill_height"):
        simulation.produce(
            tmp_path,
            0,
            "MOL",
            FILES_DIR / "equil_system.pdb",
            FILES_DIR / "solvated.prm7",
            FILES_DIR / "solvated.rst7",
            set_hill_height=0.0,
        )

    with pytest.raises(ValueError, match="set_sim_time"):
        simulation.produce(
            tmp_path,
            0,
            "MOL",
            FILES_DIR / "equil_system.pdb",
            FILES_DIR / "solvated.prm7",
            FILES_DIR / "solvated.rst7",
            set_sim_time=-1,
        )


def test_workflow_resume_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_bpmd() validates nreps and skips already-completed stages."""
    with pytest.raises(ValueError, match="nreps"):
        workflow.run_bpmd(
            FILES_DIR / "solvated.rst7",
            FILES_DIR / "solvated.prm7",
            tmp_path,
            nreps=0,
        )

    # Pre-populate stage outputs so run_bpmd() skips MD and only collects results.
    (tmp_path / "minimized_system.pdb").write_text("END\n")
    (tmp_path / "equil_system.pdb").write_text("END\n")
    (tmp_path / "centred_equil_system.pdb").write_text("END\n")
    for rep_idx in range(2):
        rep_dir = tmp_path / f"rep_{rep_idx}"
        rep_dir.mkdir()
        pd.DataFrame(
            {
                "CompScore": [-2.0] * 10,
                "PoseScore": [1.5] * 10,
                "ContactScore": [0.7] * 10,
            }
        ).to_csv(rep_dir / analysis.BPM_RESULTS_FILENAME, index=False)

    def _should_not_run(*args, **kwargs):
        raise AssertionError("MD stage should have been skipped on resume")

    monkeypatch.setattr(workflow, "minimize", _should_not_run)
    monkeypatch.setattr(workflow, "equilibrate", _should_not_run)
    monkeypatch.setattr(workflow, "center_structure", _should_not_run)
    monkeypatch.setattr(workflow, "produce", _should_not_run)

    res = workflow.run_bpmd(
        FILES_DIR / "solvated.rst7",
        FILES_DIR / "solvated.prm7",
        tmp_path,
        nreps=2,
    )
    assert (tmp_path / analysis.SUMMARY_RESULTS_FILENAME).is_file()
    assert res["CompScore"].iloc[0] == -2.0


@pytest.mark.gpu
def test_minimize(tmp_path: Path) -> None:
    """Test whether we can read, minimize, and write an output structure on CUDA.

    NOTE - takes about 10-20s on 1 CPU and 1 2080Ti GPU.
    """
    out_file = simulation.minimize(
        FILES_DIR / "solvated.prm7",
        FILES_DIR / "solvated.rst7",
        tmp_path,
        "min.pdb",
    )
    assert out_file.is_file()


@pytest.mark.gpu
def test_equilibrate(tmp_path: Path) -> None:
    """Test the equilibrate() function of openbpmd on CUDA.

    NOTE - takes about 1-2 min on 1 CPU and 1 2080Ti GPU.
    """
    out_file = simulation.equilibrate(
        FILES_DIR / "minimized_system.pdb",
        FILES_DIR / "solvated.prm7",
        FILES_DIR / "solvated.rst7",
        tmp_path,
        "eq.pdb",
    )
    assert out_file.is_file()


@pytest.mark.gpu
def test_produce(tmp_path: Path) -> None:
    """Test the produce() function, checking all output files are written on CUDA.

    NOTE - takes about 30 min on 1 CPU and 1 2080Ti GPU.
    """
    rep_idx = 0
    trj_path = simulation.produce(
        tmp_path,
        rep_idx,
        "MOL",
        FILES_DIR / "equil_system.pdb",
        FILES_DIR / "solvated.prm7",
        FILES_DIR / "solvated.rst7",
        set_hill_height=0.3,
        set_sim_time=1,
    )
    rep_dir = tmp_path / f"rep_{rep_idx}"
    assert trj_path.is_file()
    assert (rep_dir / "COLVAR.npy").is_file()
    assert (rep_dir / "sim_log.csv").is_file()
