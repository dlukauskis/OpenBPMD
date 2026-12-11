import os
import glob
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rms, contacts
import numpy as np
import pandas as pd

def collect_results(in_dir, out_dir):
    """A function that collects the time-resolved BPM results,
    takes the scores from the final fifth of the simulation (e.g., the last
    2 ns of a 10 ns run), averages them and writes that average as the final
    score for a given pose.

    Writes a 'results.csv' file in 'out_dir' directory.

    Parameters
    ----------
    in_dir : str
        Directory with 'rep_*' directories.
    out_dir : str
        Directory where the 'results.csv' file will be written
    """
    compList = []
    contactList = []
    poseList = []
    # find how many repeats have been run
    glob_str = os.path.join(in_dir,'rep_*')
    nreps = len(glob.glob(glob_str))
    for idx in range(0, nreps):
        f = os.path.join(in_dir,f'rep_{idx}','bpm_results.csv')
        df = pd.read_csv(f)
        # Take the final fifth (last 20%) of the trajectory
        final_fifth = max(1, round(len(df['CompScore'].values) / 5))
        compList.append(df['CompScore'].values[-final_fifth:])
        contactList.append(df['ContactScore'].values[-final_fifth:])
        poseList.append(df['PoseScore'].values[-final_fifth:])

    comp_vals = np.concatenate(compList)
    pose_vals = np.concatenate(poseList)
    contact_vals = np.concatenate(contactList)

    # Get the means of the final fifth
    meanCompScore = np.mean(comp_vals)
    meanPoseScore = np.mean(pose_vals)
    meanContact = np.mean(contact_vals)
    # Get the standard deviation of the final fifth
    meanCompScore_std = np.std(comp_vals)
    meanPoseScore_std = np.std(pose_vals)
    meanContact_std = np.std(contact_vals)
    # Format it the Pandas way
    d = {'CompScore': [meanCompScore], 'CompScoreSD': [meanCompScore_std],
         'PoseScore': [meanPoseScore], 'PoseScoreSD': [meanPoseScore_std],
         'ContactScore': [meanContact], 'ContactScoreSD': [meanContact_std]}

    results_df = pd.DataFrame(data=d)
    results_df = results_df.round(3)
    results_df.to_csv(os.path.join(out_dir,'results.csv'), index=False)


def single_rep_plot(bpm_results_f, sim_time=10):
    """
    A function that plots the OpenBPMD scores from one repeat.
    
    Parameters
    ----------
    bpm_results_f : str
        Path to the 'bpm_results.csv' file from one OpenBPMD simulation.
    sim_time : float, optional
        Total simulation length in ns for the x-axis (default: 10).
    """
    parts = os.path.normpath(bpm_results_f).split(os.sep)
    rep_id = parts[-2] if len(parts) >= 2 else ''
    pose_name = parts[-3] if len(parts) >= 3 else ''
    df = pd.read_csv(bpm_results_f)
    time_sequence = np.linspace(0, sim_time, df.shape[0])
    
    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3,
                                        figsize = (13, 4))
    fig.suptitle(f'Results for {pose_name}, {rep_id}')
    
    ax1.set_title('CompScore')
    ax1.plot(time_sequence, df['CompScore'], color='blue')
    ax1.set_xlabel('time(ns)')
    ax1.set_ylabel('CompScore')
    ax1.set_ylim(-6,6)

    ax2.set_title('PoseScore')
    ax2.plot(time_sequence, df['PoseScore'],color='darkorange')
    ax2.set_xlabel('time(ns)')
    ax2.set_ylabel('PoseScore')
    ax2.set_ylim(0,5)

    ax3.set_title('ContactScore')
    ax3.plot(time_sequence, df['ContactScore'],color='green')
    ax3.set_xlabel('time(ns)')
    ax3.set_ylabel('ContactScore')
    ax3.set_ylim(-0.1,1.1)
    
    plt.tight_layout()
    plt.show()

    return None


def get_contact_score(structure_file, trajectory_file, lig_resname):
    """A function the gets the ContactScore from an OpenBPMD trajectory.

    Parameters
    ----------
    structure_file : str
        The name of the centred equilibrated system PDB file that
        was used to start the OpenBPMD simulation.
    trajectory_file : str
        The name of the OpenBPMD trajectory file.
    lig_resname : str
        Residue name of the ligand that was biased.

    Returns
    -------
    contact_scores : np.array
        ContactScore for every frame of the trajectory.
    """
    u = mda.Universe(structure_file, trajectory_file)

    sel_donor = f"resname {lig_resname} and not name *H*"
    sel_acceptor = f"protein and not name H* and \
                     around 5 resname {lig_resname}"

    # reference groups (first frame of the trajectory, but you could also use
    # a separate PDB, eg crystal structure)
    a_donors = u.select_atoms(sel_donor)
    a_acceptors = u.select_atoms(sel_acceptor)

    cont_analysis = contacts.Contacts(u, select=(sel_donor, sel_acceptor),
                                      refgroup=(a_donors, a_acceptors),
                                      radius=3.5)

    cont_analysis.run()
    timeseries = (
        cont_analysis.results.timeseries
        if hasattr(cont_analysis, 'results')
        else cont_analysis.timeseries
    )
    # Normalize by average contacts in the first tenth of the trajectory
    # (first 1 ns of a 10 ns run)
    frame_idx_first_tenth = max(2, int(len(timeseries) / 10))
    first_tenth_mean = np.mean(timeseries[1:frame_idx_first_tenth, 1])
    if first_tenth_mean == 0:
        normed_contacts = timeseries[1:, 1]
    else:
        normed_contacts = timeseries[1:, 1] / first_tenth_mean
    contact_scores = np.where(normed_contacts > 1, 1, normed_contacts)

    return contact_scores


def get_pose_score(structure_file, trajectory_file, lig_resname):
    """A function the gets the PoseScore (ligand RMSD) from an OpenBPMD
    trajectory.

    Parameters
    ----------
    'structure_file : str
        The name of the centred equilibrated system
        PDB file that was used to start the OpenBPMD simulation.
    trajectory_file : str
        The name of the OpenBPMD trajectory file.
    lig_resname : str
        Residue name of the ligand that was biased.

    Returns
    -------
    pose_scores : np.array
        PoseScore for every frame of the trajectory.
    """
    # Load an MDA universe with the trajectory
    u = mda.Universe(structure_file, trajectory_file)
    # Align each frame using the backbone as a reference
    # Calculate the RMSD of ligand heavy atoms
    r = rms.RMSD(u, select='backbone',
                 groupselections=[f'resname {lig_resname} and not name H*'],
                 ref_frame=0).run()
    # Get the PoseScores as np.array
    rmsd_results = r.results.rmsd if hasattr(r, 'results') else r.rmsd
    pose_scores = rmsd_results[1:, -1]

    return pose_scores


def plot_all_reps(run_dir, save_fig=False, sim_time=10):
    """
    A function that plots the OpenBPMD scores from all repeats it can find in a 
    directory provided.
    Parameters
    ----------
    run_dir : str
        Path to the directory with 'rep_*' from a OpenBPMD run.
    save_fig : str or bool, optional
        If you want to save the plot, provide a path and/or name for the file.
    sim_time : float, optional
        Total simulation length in ns for the x-axis (default: 10).
    """
    
    pose_name = os.path.basename(os.path.normpath(run_dir))
    rep_dirs = sorted(glob.glob(os.path.join(run_dir,'rep_*')))
    if not rep_dirs:
        raise Exception(f"No rep_* found in '{run_dir}'")
    
    dfs = [pd.read_csv(os.path.join(rep_dir, 'bpm_results.csv'))
           for rep_dir in rep_dirs]
    n_reps = len(dfs)
    n_frames = min(len(df) for df in dfs)

    CompScores = np.zeros((n_reps, n_frames))
    PoseScores = np.zeros((n_reps, n_frames))
    ContactScores = np.zeros((n_reps, n_frames))

    # Fill those matrices with the scores from each repeat
    for idx, df in enumerate(dfs):
        CompScores[idx] = df['CompScore'].values[:n_frames]
        PoseScores[idx] = df['PoseScore'].values[:n_frames]
        ContactScores[idx] = df['ContactScore'].values[:n_frames]

    # Average out the scores from all of the repeats,
    # giving a mean of the scores at each frame of the trajectory
    averagedCompScore = np.mean(CompScores, axis=0)
    averagedPoseScore = np.mean(PoseScores, axis=0)
    averagedContactScore = np.mean(ContactScores, axis=0)
    # Get the standard deviation for each score
    CompScore_stddev = np.std(CompScores, axis=0)
    PoseScore_stddev = np.std(PoseScores, axis=0)
    ContactScore_stddev = np.std(ContactScores, axis=0)
    
    # An array of time steps for plotting the x axis
    time_sequence = np.linspace(0, sim_time, n_frames)

    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3,
                                        figsize = (13,4))
    fig.suptitle(f'Results for {pose_name}, {n_reps} repeats')
    
    ax1.set_title('CompScore')
    ax1.plot(time_sequence,averagedCompScore, color='blue')
    # Visualise the standard deviation of CompScore at each frame
    ax1.fill_between(time_sequence, averagedCompScore-CompScore_stddev,
                     averagedCompScore+CompScore_stddev, 
                     color='blue', alpha=0.3, lw=0)
    ax1.set_xlabel('time(ns)')
    ax1.set_ylabel('CompScore')
    ax1.set_ylim(-6,6)

    ax2.set_title('PoseScore')
    ax2.plot(time_sequence, averagedPoseScore,color='darkorange')
    ax2.fill_between(time_sequence, averagedPoseScore-PoseScore_stddev,
                     averagedPoseScore+PoseScore_stddev, 
                     color='darkorange', alpha=0.3, lw=0)
    ax2.set_xlabel('time(ns)')
    ax2.set_ylabel('PoseScore')
    ax2.set_ylim(0,5)

    ax3.set_title('ContactScore')
    ax3.plot(time_sequence, averagedContactScore,color='green')
    ax3.fill_between(time_sequence, averagedContactScore-ContactScore_stddev,
                     averagedContactScore+ContactScore_stddev, 
                     color='green', alpha=0.3, lw=0)
    ax3.set_xlabel('time(ns)')
    ax3.set_ylabel('ContactScore')
    ax3.set_ylim(-0.1,1.1)
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(save_fig, dpi=150)
    plt.show()

    return None
