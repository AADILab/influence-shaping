import argparse
import os
from pathlib import Path
from influence.csvs import fix_csv

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='fitness_csv.py',
        description='Fix all the csv files in a directory tree so we can look at fitnesses in different rollouts. WARNING: This will overwrite existing csvs',
        epilog=''
    )
    parser.add_argument(
        'root_dir',
        help='root directory of csvs that needs to be fixed',
        type=str
    )

    args = parser.parse_args()

    root_dir = Path(args.root_dir)

    # Aggregate all the directories of csvs that need fixing
    csv_dirs = set()
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if 'fitness.csv' in filenames:
            csv_dirs.add(Path(dirpath) / 'fitness.csv')

    # Fix em!
    for csv_dir in csv_dirs:
        fix_csv(csv_dir=csv_dir, out_dir=csv_dir)
