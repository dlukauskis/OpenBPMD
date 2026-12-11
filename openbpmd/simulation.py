"""OpenMM simulation routines for OpenBPMD (minimization, equilibration, production)."""

from __future__ import annotations

import logging
from pathlib import Path

try:
    from openmm import (
        CustomCentroidBondForce,
        HarmonicBondForce,
        LangevinIntegrator,
        NonbondedForce,
        Platform,
        RMSDForce,
        unit,
    )
    from openmm.app import (
        PME,
        AmberInpcrdFile,
        AmberPrmtopFile,
        DCDReporter,
        GromacsGroFile,
        GromacsTopFile,
        HBonds,
        PDBFile,
        Simulation,
        StateDataReporter,
    )
    from openmm.app.metadynamics import BiasVariable, Metadynamics
except ImportError:
    from simtk import unit
    from simtk.openmm import (
        CustomCentroidBondForce,
        HarmonicBondForce,
        LangevinIntegrator,
        NonbondedForce,
        Platform,
        RMSDForce,
    )
    from simtk.openmm.app import (
        PME,
        AmberInpcrdFile,
        AmberPrmtopFile,
        DCDReporter,
        GromacsGroFile,
        GromacsTopFile,
        HBonds,
        PDBFile,
        Simulation,
        StateDataReporter,
    )
    from simtk.openmm.app.metadynamics import BiasVariable, Metadynamics

import MDAnalysis as mda
import mdtraj as md
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PLATFORM = "CUDA"
SOLUTE_HEAVY_ATOM_SELECTION = (
    "not resname WAT and not resname SOL and not resname HOH "
    "and not resname CL and not resname NA and not name H*"
)


def _require_file(path: str | Path, label: str) -> Path:
    """Validate that a required input file exists and return its Path."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: '{resolved}'")
    return resolved


def _load_topology_and_coords(
    parm_file: str | Path,
    structure_file: str | Path,
) -> tuple[AmberPrmtopFile | GromacsTopFile, AmberInpcrdFile | GromacsGroFile]:
    """Load OpenMM topology and coordinate objects for Amber or GROMACS inputs.

    Parameters
    ----------
    parm_file : str or Path
        Amber parameter/topology (`.prm7`/`.prmtop`) or GROMACS topology (`.top`).
    structure_file : str or Path
        Amber coordinates (`.rst7`/`.inpcrd`) or GROMACS coordinates (`.gro`).

    Returns
    -------
    tuple
        ``(parm, coords)`` OpenMM topology and coordinate reader objects.
    """
    parm_path = _require_file(parm_file, "Parameter/topology file")
    struct_path = _require_file(structure_file, "Structure/coordinate file")

    if struct_path.suffix == ".gro":
        coords = GromacsGroFile(str(struct_path))
        box_vectors = coords.getPeriodicBoxVectors()
        parm = GromacsTopFile(str(parm_path), periodicBoxVectors=box_vectors)
    else:
        coords = AmberInpcrdFile(str(struct_path))
        parm = AmberPrmtopFile(str(parm_path))
    return parm, coords


def _get_platform_and_properties(
    platform_name: str = DEFAULT_PLATFORM,
) -> tuple[Platform, dict[str, str] | None]:
    """Return an OpenMM Platform and its default precision properties."""
    platform = Platform.getPlatformByName(platform_name)
    properties = {"CudaPrecision": "mixed"} if platform_name == "CUDA" else None
    return platform, properties


def _mdtraj_topology_path(parm_file: str | Path, structure_file: str | Path) -> str:
    """Return the topology path accepted by MDTraj (`.gro` for GROMACS, parm otherwise)."""
    struct_path = Path(structure_file)
    if struct_path.suffix == ".gro":
        return str(struct_path)
    return str(parm_file)


def center_structure(
    eq_pdb: str | Path,
    parm_file: str | Path,
    structure_file: str | Path,
    out_pdb: str | Path,
) -> Path:
    """Image and center a PDB structure using MDTraj to resolve PBC wrapping.

    Parameters
    ----------
    eq_pdb : str or Path
        Input equilibrated PDB file.
    parm_file : str or Path
        Parameter/topology file (used as MDTraj topology for non-GROMACS inputs).
    structure_file : str or Path
        Original input structure file (used as MDTraj topology if `.gro`).
    out_pdb : str or Path
        Destination path for the centered PDB file.

    Returns
    -------
    Path
        Path to the written centered PDB file.
    """
    eq_path = _require_file(eq_pdb, "Equilibrated PDB file")
    out_path = Path(out_pdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mdtraj_top = _mdtraj_topology_path(parm_file, structure_file)
    traj = md.load(str(eq_path), top=mdtraj_top)
    traj.image_molecules()
    traj.save_pdb(str(out_path))
    logger.info("Wrote centered structure to '%s'", out_path)
    return out_path


def minimize(
    parm_file: str | Path,
    structure_file: str | Path,
    out_dir: str | Path,
    min_file_name: str = "minimized_system.pdb",
    *,
    platform_name: str = DEFAULT_PLATFORM,
) -> Path:
    """Energy-minimize a solvated protein-ligand system (10 kJ/mol tolerance).

    Uses PME with a 1.0 nm cutoff and ``HBonds`` constraints.

    Parameters
    ----------
    parm_file : str or Path
        Path to the Amber or GROMACS parameter/topology file.
    structure_file : str or Path
        Path to the Amber or GROMACS coordinate file.
    out_dir : str or Path
        Directory where the minimized PDB file will be written.
    min_file_name : str, optional
        Output PDB filename (default: ``'minimized_system.pdb'``).
    platform_name : str, optional
        OpenMM platform name (default: ``'CUDA'``).

    Returns
    -------
    Path
        Path to the minimized PDB file.
    """
    parm, coords = _load_topology_and_coords(parm_file, structure_file)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1.0 * unit.nanometers,
        constraints=HBonds,
    )

    platform, properties = _get_platform_and_properties(platform_name)

    # Integrator is required to build the OpenMM Simulation context (no MD run here).
    integrator = LangevinIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
    )
    simulation = Simulation(parm.topology, system, integrator, platform, properties)
    simulation.context.setPositions(coords.positions)

    logger.info("Running energy minimization on platform '%s'", platform_name)
    simulation.minimizeEnergy()

    positions = simulation.context.getState(getPositions=True).getPositions()
    out_file = out_path / min_file_name
    with open(out_file, "w") as handle:
        PDBFile.writeFile(simulation.topology, positions, handle)
    logger.info("Wrote minimized structure to '%s'", out_file)
    return out_file


def equilibrate(
    min_pdb: str | Path,
    parm_file: str | Path,
    structure_file: str | Path,
    out_dir: str | Path,
    eq_file_name: str = "equil_system.pdb",
    *,
    platform_name: str = DEFAULT_PLATFORM,
) -> Path:
    """Run a 500 ps NVT equilibration at 300 K with solute heavy-atom restraints.

    Applies a ``5 kcal/mol/A^2`` harmonic position restraint on solute heavy atoms
    using zero-mass dummy particles, integrated with a 2 fs Langevin timestep.

    Parameters
    ----------
    min_pdb : str or Path
        Path to the minimized PDB file.
    parm_file : str or Path
        Path to the parameter/topology file.
    structure_file : str or Path
        Path to the coordinate file.
    out_dir : str or Path
        Directory where the equilibrated PDB file will be written.
    eq_file_name : str, optional
        Output PDB filename (default: ``'equil_system.pdb'``).
    platform_name : str, optional
        OpenMM platform name (default: ``'CUDA'``).

    Returns
    -------
    Path
        Path to the equilibrated PDB file.
    """
    min_path = _require_file(min_pdb, "Minimized PDB file")
    parm, _ = _load_topology_and_coords(parm_file, structure_file)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    universe = mda.Universe(str(min_path), format="XPDB", in_memory=True)
    # Convert numpy.int64 indices to native Python int for OpenMM C++ bindings.
    solute_heavy_atom_idx = [
        int(idx) for idx in universe.select_atoms(SOLUTE_HEAVY_ATOM_SELECTION).indices
    ]
    if not solute_heavy_atom_idx:
        raise ValueError(
            f"No solute heavy atoms found in '{min_path}' using selection "
            f"'{SOLUTE_HEAVY_ATOM_SELECTION}'."
        )

    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1.0 * unit.nanometers,
        constraints=HBonds,
    )

    # Restrain solute heavy atoms to massless dummy particles (unaffected by barostats).
    restraint = HarmonicBondForce()
    restraint.setUsesPeriodicBoundaryConditions(True)
    system.addForce(restraint)

    nonbonded = next(
        force for force in system.getForces() if isinstance(force, NonbondedForce)
    )
    dummy_indices: list[int] = []
    input_positions = list(PDBFile(str(min_path)).getPositions())
    restraint_k = 5.0 * unit.kilocalories_per_mole / unit.angstrom**2

    for atom_idx in solute_heavy_atom_idx:
        dummy_idx = system.addParticle(0)
        nonbonded.addParticle(0, 1, 0)
        nonbonded.addException(atom_idx, dummy_idx, 0, 1, 0)
        restraint.addBond(atom_idx, dummy_idx, 0 * unit.nanometers, restraint_k)
        dummy_indices.append(dummy_idx)
        input_positions.append(input_positions[atom_idx])

    integrator = LangevinIntegrator(
        300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
    )
    platform, properties = _get_platform_and_properties(platform_name)
    sim = Simulation(parm.topology, system, integrator, platform, properties)
    sim.context.setPositions(input_positions)

    logger.info("Running 500 ps NVT equilibration on platform '%s'", platform_name)
    integrator.step(250_000)

    all_positions = sim.context.getState(
        getPositions=True, enforcePeriodicBox=True
    ).getPositions()
    relevant_positions = all_positions[: dummy_indices[0]]
    out_file = out_path / eq_file_name
    with open(out_file, "w") as handle:
        PDBFile.writeFile(sim.topology, relevant_positions, handle)
    logger.info("Wrote equilibrated structure to '%s'", out_file)
    return out_file


def produce(
    out_dir: str | Path,
    idx: int,
    lig_resname: str,
    eq_pdb: str | Path,
    parm_file: str | Path,
    structure_file: str | Path,
    set_hill_height: float = 0.3,
    set_sim_time: float = 10,
    *,
    platform_name: str = DEFAULT_PLATFORM,
) -> Path:
    """Run one OpenBPMD well-tempered metadynamics production replica.

    Biases ligand heavy-atom RMSD (aligned via protein COM backbone anchor atoms)
    using 4 fs hydrogen mass repartitioning (``hydrogenMass = 4 amu``), bias factor
    4.0, ``sigma = 0.002 nm``, and hill deposition every 1 ps. Writes ``trj.dcd``
    (every 100 ps, post-imaged with MDTraj), ``COLVAR.npy`` (every 2 ps),
    ``bias_*.npy`` (every 1 ns), and ``sim_log.csv`` into ``<out_dir>/rep_<idx>``.

    Parameters
    ----------
    out_dir : str or Path
        Base output directory containing ``rep_<idx>`` subdirectories.
    idx : int
        Replica index.
    lig_resname : str
        Residue name of the ligand to bias.
    eq_pdb : str or Path
        Path to the equilibrated PDB file.
    parm_file : str or Path
        Path to the parameter/topology file.
    structure_file : str or Path
        Path to the coordinate file.
    set_hill_height : float, optional
        Metadynamics Gaussian hill height in kcal/mol (default: ``0.3``).
    set_sim_time : float, optional
        Production simulation length in ns (default: ``10``).
    platform_name : str, optional
        OpenMM platform name (default: ``'CUDA'``).

    Returns
    -------
    Path
        Path to the imaged production trajectory (``trj.dcd``).
    """
    if set_hill_height <= 0:
        raise ValueError(
            f"set_hill_height must be positive, got {set_hill_height} kcal/mol."
        )
    if set_sim_time <= 0:
        raise ValueError(f"set_sim_time must be positive, got {set_sim_time} ns.")

    eq_path = _require_file(eq_pdb, "Equilibrated PDB file")
    parm, _ = _load_topology_and_coords(parm_file, structure_file)

    write_dir = Path(out_dir) / f"rep_{idx}"
    write_dir.mkdir(parents=True, exist_ok=True)

    # MDAnalysis coordinates are in Angstroms.
    universe = mda.Universe(str(eq_path), format="XPDB", in_memory=True)
    protein = universe.select_atoms("protein")
    if len(protein) == 0:
        raise ValueError(f"No protein atoms found in '{eq_path}'.")
    prot_com = protein.center_of_mass()
    x, y, z = prot_com[0], prot_com[1], prot_com[2]

    # Select heavy backbone anchor atoms within 5 A (10 A fallback) of protein COM.
    anchor_atoms = universe.select_atoms(
        f"point {x} {y} {z} 5 and backbone and not name H*"
    )
    if len(anchor_atoms) == 0:
        anchor_atoms = universe.select_atoms(
            f"point {x} {y} {z} 10 and backbone and not name H*"
        )
    if len(anchor_atoms) == 0:
        raise ValueError(
            f"No protein backbone anchor atoms found within 10 A of protein COM "
            f"in '{eq_path}'."
        )
    anchor_atom_idx = [int(i) for i in anchor_atoms.indices]

    lig = universe.select_atoms(f"resname {lig_resname} and not name H*")
    if len(lig) == 0:
        raise ValueError(
            f"No ligand heavy atoms found for resname '{lig_resname}' in '{eq_path}'."
        )
    lig_ha_idx = [int(i) for i in lig.indices]

    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1.0 * unit.nanometers,
        constraints=HBonds,
        hydrogenMass=4 * unit.amu,
    )
    input_positions = PDBFile(str(eq_path)).getPositions()

    # Zero-force flat-bottom restraint workaround so RMSDForce respects PBC.
    k = 0 * unit.kilojoules_per_mole
    upper_wall = 10.0 * unit.nanometer
    fb_eq = "(k/2)*max(distance(g1,g2) - upper_wall, 0)^2"
    upper_wall_rest = CustomCentroidBondForce(2, fb_eq)
    upper_wall_rest.addGroup(lig_ha_idx)
    upper_wall_rest.addGroup(anchor_atom_idx)
    upper_wall_rest.addBond([0, 1])
    upper_wall_rest.addGlobalParameter("k", k)
    upper_wall_rest.addGlobalParameter("upper_wall", upper_wall)
    upper_wall_rest.setUsesPeriodicBoundaryConditions(True)
    system.addForce(upper_wall_rest)

    alignment_indices = lig_ha_idx + anchor_atom_idx
    rmsd = RMSDForce(input_positions, alignment_indices)

    # OpenMM RMSDForce collective variable is in nm.
    grid_min, grid_max = 0.0, 1.0  # nm
    hill_height = set_hill_height * unit.kilocalories_per_mole
    hill_width = 0.002  # nm (sigma)
    grid_width = hill_width / 5
    grid = int(abs(grid_min - grid_max) / grid_width)

    rmsd_cv = BiasVariable(rmsd, grid_min, grid_max, hill_width, False, gridWidth=grid)

    # Deposit bias every 1 ps (250 * 4 fs), BF = 4.0, save bias every 1 ns.
    meta = Metadynamics(
        system,
        [rmsd_cv],
        300.0 * unit.kelvin,
        4.0,
        hill_height,
        250,
        biasDir=str(write_dir),
        saveFrequency=250_000,
    )

    integrator = LangevinIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picoseconds
    )
    platform, properties = _get_platform_and_properties(platform_name)
    simulation = Simulation(parm.topology, system, integrator, platform, properties)
    simulation.context.setPositions(input_positions)

    trj_path = write_dir / "trj.dcd"
    colvar_path = write_dir / "COLVAR.npy"
    log_path = write_dir / "sim_log.csv"
    steps = int(250_000 * set_sim_time)

    simulation.reporters.append(DCDReporter(str(trj_path), 25_000))  # every 100 ps
    simulation.reporters.append(
        StateDataReporter(
            str(log_path),
            250_000,  # every 1 ns
            step=True,
            temperature=True,
            progress=True,
            remainingTime=True,
            speed=True,
            totalSteps=steps,
            separator=",",
        )
    )

    logger.info(
        "Running replica %d (%g ns, hill_height=%g kcal/mol) on platform '%s'",
        idx,
        set_sim_time,
        set_hill_height,
        platform_name,
    )
    colvar_records = [meta.getCollectiveVariables(simulation)]
    for step in range(0, steps, 500):
        if step % 25_000 == 0:
            np.save(colvar_path, np.asarray(colvar_records))
        meta.step(simulation, 500)
        colvar_records.append(meta.getCollectiveVariables(simulation))
    np.save(colvar_path, np.asarray(colvar_records))

    # Re-image trajectory with MDTraj to resolve PBC wrapping.
    mdtraj_top = _mdtraj_topology_path(parm_file, structure_file)
    traj = md.load(str(trj_path), top=mdtraj_top)
    traj.image_molecules()
    traj.save(str(trj_path))
    logger.info("Finished replica %d; trajectory saved to '%s'", idx, trj_path)
    return trj_path
