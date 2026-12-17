import argparse
from pathlib import Path
from influence.csvs import fix_csv

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='fitness_csv.py',
        description='Fix the csv so we can look at fitnesses in different rollouts',
        epilog=''
    )
    parser.add_argument(
        'csv_dir',
        help='directory of csv that needs to be fixed',
        type=str
    )
    parser.add_argument(
        'out_dir',
        help='directory to write fixed csv out to',
        type=str
    )

    args = parser.parse_args()

    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)

    fix_csv(csv_dir, out_dir)
