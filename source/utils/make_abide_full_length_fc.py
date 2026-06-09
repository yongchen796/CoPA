import argparse
import glob
import os
import re

import numpy as np


def subject_id_from_path(path):
    match = re.findall(r"(\d{7})", os.path.basename(path))
    if not match:
        raise ValueError(f"Cannot extract subject ID from {path}")
    return str(int(match[0]))


def main():
    parser = argparse.ArgumentParser(
        description="Recompute CC200 Pearson FC from each full time series."
    )
    parser.add_argument(
        "--raw-dir",
        default="/home/myc/ABIDE_data/ABIDE_CC200_ALL",
    )
    parser.add_argument(
        "--source-data",
        default="/home/myc/Com-BrainTF/data/abide_final.npy",
    )
    parser.add_argument(
        "--output",
        default="/home/myc/Com-BrainTF/data/abide_full_length_fc.npy",
    )
    args = parser.parse_args()

    source = np.load(args.source_data, allow_pickle=True).item()
    files = sorted(glob.glob(os.path.join(args.raw_dir, "*.1D")))
    file_subject_ids = [subject_id_from_path(path) for path in files]
    stored_subject_ids = [str(subject_id) for subject_id in source["subject_ids"]]

    if file_subject_ids != stored_subject_ids:
        raise ValueError(
            "Sorted raw files do not match the subject order in source-data"
        )

    node_count = source["corr"].shape[-1]
    correlations = np.empty(
        (len(files), node_count, node_count), dtype=np.float32
    )
    timepoints = np.empty(len(files), dtype=np.int32)

    for index, path in enumerate(files):
        time_series = np.loadtxt(path)
        if time_series.ndim != 2 or time_series.shape[1] != node_count:
            raise ValueError(
                f"Unexpected time-series shape {time_series.shape} for {path}"
            )
        if not np.isfinite(time_series).all():
            raise ValueError(f"Non-finite values found in {path}")

        correlation = np.corrcoef(time_series, rowvar=False)
        correlation = np.nan_to_num(
            correlation, nan=0.0, posinf=0.0, neginf=0.0
        )
        np.fill_diagonal(correlation, 1.0)
        correlations[index] = correlation.astype(np.float32)
        timepoints[index] = time_series.shape[0]

    output = dict(source)
    output["timeseires"] = np.asarray(source["timeseires"], dtype=np.float32)
    output["corr"] = correlations
    output["original_timepoints"] = timepoints
    output["fc_preprocessing"] = (
        "Pearson correlation computed from each subject's complete "
        "un-padded, un-truncated CC200 time series"
    )

    np.save(args.output, output, allow_pickle=True)
    print(f"Saved {len(files)} subjects to {args.output}")
    print(
        "Timepoints:",
        int(timepoints.min()),
        int(np.median(timepoints)),
        int(timepoints.max()),
    )


if __name__ == "__main__":
    main()
