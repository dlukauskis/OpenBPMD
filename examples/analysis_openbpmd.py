#!/usr/bin/env python
# coding: utf-8
descriptn = \
    """
    Analyses OpenBPMD simulations, makes time-resolved plots of the three 
    scores and calculates the final score for the ligand pose given.

    Writes its outputs to '{dir}_results'.
    """

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from openbpmd.analysis import plot_all_reps, collect_results

# args parse bit
# Parse the CLI arguments
parser = argparse.ArgumentParser(
       formatter_class=argparse.RawDescriptionHelpFormatter,
       description=descriptn)

parser.add_argument("-i", "--dir", type=str, required=True,
                    help='directory where OpenBPMD simulations were run')
parser.add_argument("--v", action='store_true', default=False,
                    help='Be verbose (default: %(default)s)')

args = parser.parse_args()

input_dir = os.path.normpath(args.dir)
res_dir = input_dir + '_results'  # save results here
if args.v:
    print(f"Reading '{input_dir}', writing to '{res_dir}/'")
os.makedirs(res_dir, exist_ok=True)

if args.v:
    print('Making time-resolved score plots')
plot_all_reps(input_dir,
              save_fig=os.path.join(res_dir, 'plots.png'))

if args.v:
    print('Collating the results from all repeats into a final score')
collect_results(input_dir, res_dir)

if args.v:
    print('Done')

