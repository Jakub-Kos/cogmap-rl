"""Print the measurements saved in networks trained here (pickle: only load your own).

    .venv/Scripts/python.exe replication/report.py replication/runs/nets/*/*.pkl     (Linux: .venv/bin/python)
"""

import glob
import pickle
import sys

import numpy as np


def main():
    paths = [p for arg in sys.argv[1:] for p in sorted(glob.glob(arg))]
    for path in paths:
        with open(path, "rb") as f:
            table = pickle.load(f).TrainingSaver
        print(path)
        print("  sequences   sRSA   decode error mean / median   units with EVs>0.5")
        for trial, row in table[table["sRSA"].notna()].iterrows():
            # decoding is stored right after the spatial measures of the same evaluation
            err = np.asarray(row["derror"], dtype=float)
            evs = np.asarray(row["EVs"], dtype=float)
            print(
                f"  {trial:9d}  {float(row['sRSA']):5.3f}   {err.mean():6.2f} / {np.median(err):4.1f}"
                f"              {int(np.sum(evs > 0.5)):4d} of {evs.size}"
            )


if __name__ == "__main__":
    main()
