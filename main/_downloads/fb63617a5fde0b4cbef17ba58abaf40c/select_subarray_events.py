import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path as PathLib

import numpy as np
from astropy.table import vstack
from ctapipe.core import Tool, ToolConfigurationError, traits
from ctapipe.core.traits import (
    Dict,
    List,
    Path,
    Unicode,
    flag,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.io import HDF5Merger, read_table, write_table
from ctapipe.reco.reconstructor import ReconstructionProperty

DL2_SUBARRAY_GROUP = "/dl2/event/subarray"
SUBARRAY_EVENT_KEYS = ["obs_id", "event_id"]

__all__ = [
    "SelectSubarrayEvents",
]


class SelectSubarrayEvents(Tool):
    """
    Select subarray events from the hdf5 files.

    This tool reads the predictions from the input hdf5 files and
    selects the events that belong to the subarray. The selection process
    is based on the different telescope combinations present in the input files.
    The tool ensures that the selected events are unique and that the number of
    telescopes is maximized for each event. The selected events are then written
    to a new hdf5 file, preserving the original structure of the input files.
    The tool also performs validation checks to ensure the integrity of the selected
    events and the consistency of the input files.

    Parameters
    ----------
    input_dir : str
        Input directory containing ctapipe HDF5 files including predictions.
    input_files : list
        List of input ctapipe HDF5 files including predictions.
    file_pattern : str
        Give a specific file pattern for matching files in ``input_dir``.
    table_names : dict
        Name of the reconstruction algorithms used to generate the dl2 data.
    reco_tasks : list
        List of reconstruction tasks to be used for the selection process.
    output_path : str
        Output path to save the dl2 prediction results.
    """

    name = "SelectSubarrayEvents"
    description = "Select subarray events from the hdf5 files."

    input_dir = traits.Path(
        default_value=None,
        help="Input directory",
        allow_none=True,
        exists=True,
        directory_ok=True,
        file_ok=False,
    ).tag(config=True)

    input_files = List(
        Path(exists=True, directory_ok=False),
        default_value=[],
        help="Input CTA HDF5 files",
    ).tag(config=True)

    file_pattern = Unicode(
        default_value="*.h5",
        help="Give a specific file pattern for matching files in ``input_dir``",
    ).tag(config=True)

    table_names = Dict(
        default_value={
            "particle_type": "CTLearnClassifier",
            "energy": "CTLearnRegressor",
            "geometry": "CTLearnSkyReconstructor",
        },
        allow_none=False,
        help=(
            "Name of the reconstruction algorithm used "
            "to generate the dl2 data for each task."
        ),
    ).tag(config=True)

    reco_tasks = List(
        default_value=["particle_type", "energy", "geometry"],
        allow_none=False,
        help="List of reconstruction tasks to be used for the selection process.",
    ).tag(config=True)

    output_path = Path(
        default_value="./output.dl2.h5",
        allow_none=False,
        help="Output path to save the dl2 prediction results",
    ).tag(config=True)

    parser = ArgumentParser()
    parser.add_argument("input_files", nargs="*", type=PathLib)

    aliases = {
        ("i", "input-dir"): "SelectSubarrayEvents.input_dir",
        ("p", "pattern"): "SelectSubarrayEvents.file_pattern",
        ("r", "reco-tasks"): "SelectSubarrayEvents.reco_tasks",
        ("o", "output"): "SelectSubarrayEvents.output_path",
    }

    flags = {
        **flag(
            "overwrite",
            "HDF5Merger.overwrite",
            "Overwrite the output file if it exists",
            "Do not overwrite the output file if it exists",
        ),
        **flag(
            "r0-waveforms",
            "HDF5Merger.r0_waveforms",
            "Include r0 waveforms",
            "Exclude r0 waveforms",
        ),
        **flag(
            "r1-waveforms",
            "HDF5Merger.r1_waveforms",
            "Include r1 waveforms",
            "Exclude r1 waveforms",
        ),
        **flag(
            "dl1-parameters",
            "HDF5Merger.dl1_parameters",
            "Include dl1 parameters",
            "Exclude dl1 parameters",
        ),
        **flag(
            "dl1-images",
            "HDF5Merger.dl1_images",
            "Include dl1 images",
            "Exclude dl1 images",
        ),
        **flag(
            "true-parameters",
            "HDF5Merger.true_parameters",
            "Include true parameters",
            "Exclude true parameters",
        ),
        **flag(
            "true-images",
            "HDF5Merger.true_images",
            "Include true images",
            "Exclude true images",
        ),
    }

    def setup(self):
        # Set up the reconstruction properties for the stereo combiner
        self.reco_properties = {
            "geometry": ReconstructionProperty.GEOMETRY,
            "energy": ReconstructionProperty.ENERGY,
            "classification": ReconstructionProperty.PARTICLE_TYPE,
        }
        # Get input Files
        args = self.parser.parse_args(self.extra_args)
        self.input_files.extend(args.input_files)
        if self.input_dir is not None:
            self.input_files.extend(sorted(self.input_dir.glob(self.file_pattern)))

        if not self.input_files:
            self.log.critical(
                "No input files provided, either provide --input-dir "
                "or input files as positional arguments"
            )
            sys.exit(1)

        counts = Counter(self.input_files)
        duplicated = [p for p, c in counts.items() if c > 1]
        if len(duplicated) > 0:
            raise ToolConfigurationError(
                f"Same file given multiple times. Duplicated files are: {duplicated}"
            )

        # Read the SubarrayDescription from the input files
        self.tel_indices = {
            str(file): SubarrayDescription.from_hdf(str(file)).tel_indices
            for file in self.input_files
        }
        self.subarray = SubarrayDescription.from_hdf(str(self.input_files[0]))

        # Validate telescope combinations and get counts
        self.tel_counts, self.max_tels, self.max_tels_file = (
            self._validate_tel_combinations()
        )

        # Set default HDF5Merger options (disable waveform/image copying by default for standard DL2 output)
        for merger_default in [
            "r0_waveforms",
            "r1_waveforms",
            "dl1_images",
            "true_images",
        ]:
            self.config.setdefault("HDF5Merger", {}).setdefault(merger_default, False)
        with HDF5Merger(
            str(self.output_path), dl2_subarray=False, dl2_telescope=False, parent=self
        ) as merger:
            merger(self.max_tels_file)

    def start(self):
        # Loop over the reconstruction tasks and combine the telescope tables to a subarray table
        for reco_task in self.reco_tasks:
            self.log.info(f"Processing reconstruction task: {reco_task}")
            # Read the telescope tables from the input file
            reco_tables = []
            max_tels_initial_len = None  # Track initial max_tels_file length

            for file, tel_ids in self.tel_indices.items():
                # Read the subarray table from the input file
                reco_table = read_table(
                    file,
                    f"{DL2_SUBARRAY_GROUP}/{reco_task}/{self.table_names[reco_task]}",
                )

                # For files with fewer telescopes than max, create a mask with correct length
                # and filter for valid predictions
                if file != self.max_tels_file:
                    # Filter for valid predictions only (for efficiency, non-max files)
                    reco_table = reco_table[
                        reco_table[f"{self.table_names[reco_task]}_is_valid"]
                    ]

                    # Create telescope mask: all False initially, then True for available telescopes
                    n_rows = len(reco_table)
                    tel_mask = np.zeros((n_rows, self.max_tels), dtype=bool)

                    # Get indices of available telescopes in the max telescope array
                    for tel_id in tel_ids.keys():
                        # Find the position of this telescope ID in the max telescope array
                        tel_idx = self.subarray.tel_ids_to_indices(tel_id)
                        tel_mask[:, tel_idx] = True

                    reco_table[f"{self.table_names[reco_task]}_telescopes"] = tel_mask
                else:
                    # For max_tels_file: keep all rows (including is_valid False) to preserve NaNs
                    max_tels_initial_len = len(reco_table)

                reco_tables.append(reco_table)

            # Stack the telescope tables to a common table
            reco_tables = vstack(reco_tables)
            # Sort the table by the telescope event keys
            reco_tables.sort(SUBARRAY_EVENT_KEYS)

            # Filter to keep only one row per event with the highest number of telescopes
            grouped = reco_tables.group_by(SUBARRAY_EVENT_KEYS)
            filtered_rows = []

            for group in grouped.groups:
                # Find the maximum number of telescopes for this event (among valid predictions)
                max_tels_count = 0
                best_row = None
                invalid_row = None  # Keep track of invalid rows as fallback

                for row in group:
                    # Save the first invalid row as fallback (for events with no valid predictions)
                    if not row[f"{self.table_names[reco_task]}_is_valid"]:
                        if invalid_row is None:
                            invalid_row = row
                        continue

                    tel_mask = row[f"{self.table_names[reco_task]}_telescopes"]
                    n_tels = np.sum(tel_mask)

                    # Keep track of the row with the highest telescope count
                    if n_tels > max_tels_count:
                        max_tels_count = n_tels
                        best_row = row

                # Add best valid row if found, otherwise add invalid row (preserves NaN)
                if best_row is not None:
                    filtered_rows.append(best_row)
                elif invalid_row is not None:
                    # Only add invalid row if no valid predictions exist for this event
                    filtered_rows.append(invalid_row)

            if filtered_rows:
                reco_tables = type(reco_tables)(rows=filtered_rows)
            else:
                # If no rows match, create an empty table with the correct structure
                reco_tables = type(reco_tables)(rows=[])

            # Sort the filtered table by the telescope event keys
            reco_tables.sort(SUBARRAY_EVENT_KEYS)

            # Validation checks before writing
            # Check 1: Length matches initial max_tels_file
            if max_tels_initial_len is not None:
                final_len = len(reco_tables)
                if final_len != max_tels_initial_len:
                    raise ValueError(
                        f"Length mismatch for {reco_task}: "
                        f"final table has {final_len} rows, "
                        f"but initial max_tels_file had {max_tels_initial_len} rows"
                    )

            # Check 2: obs_id/event_id pairs are unique (no duplicates)
            event_pairs = list(zip(reco_tables["obs_id"], reco_tables["event_id"]))
            unique_pairs = set(event_pairs)
            if len(event_pairs) != len(unique_pairs):
                # Find duplicates
                from collections import Counter

                pair_counts = Counter(event_pairs)
                duplicates = [pair for pair, count in pair_counts.items() if count > 1]
                raise ValueError(
                    f"Duplicate (obs_id, event_id) pairs found in {reco_task}: {duplicates}"
                )

            # Write the filtered predictions to the output file
            output_table_path = (
                f"{DL2_SUBARRAY_GROUP}/{reco_task}/{self.table_names[reco_task]}"
            )
            write_table(
                reco_tables,
                str(self.output_path),
                output_table_path,
                overwrite=True,
            )
            self.log.info(
                "DL2 prediction data was stored in '%s' under '%s'",
                self.output_path,
                output_table_path,
            )
            # TODO: Store the telescope event statistics table

    def finish(self):
        # Shutting down the tool
        self.log.info("Finished processing all reconstruction tasks.")
        self.log.info("Tool is shutting down")

    def _validate_tel_combinations(self):
        """
        Validate telescope combinations:
        1. Find the maximum number of telescopes
        2. Ensure only one file has the maximum telescopes
        3. Check that each telescope combination is unique (no duplicate sets)

        Returns
        -------
        tel_counts : dict
            Mapping of file paths to telescope counts
        max_tels : int
            Maximum number of telescopes across all files
        max_tels_file : str
            Full path to the file with maximum telescopes
        """
        # Get telescope counts for each file
        tel_counts = {
            file_path: len(tel_ids) for file_path, tel_ids in self.tel_indices.items()
        }

        # Find maximum
        max_tels = max(tel_counts.values())
        max_tel_files = [f for f, count in tel_counts.items() if count == max_tels]

        # Check only one file has maximum
        if len(max_tel_files) != 1:
            raise ToolConfigurationError(
                f"Expected exactly one file with {max_tels} telescopes, "
                f"but found {len(max_tel_files)}: {max_tel_files}"
            )

        max_tels_file = max_tel_files[0]

        # Check for duplicate telescope combinations (exact same set)
        tel_combinations = {}
        for file_path, tel_ids in self.tel_indices.items():
            tel_set = frozenset(tel_ids.keys())
            if tel_set in tel_combinations:
                duplicates = [
                    tel_combinations[tel_set].split("/")[-1],
                    file_path.split("/")[-1],
                ]
                raise ToolConfigurationError(
                    f"Duplicate telescope combination found: {duplicates}"
                )
            tel_combinations[tel_set] = file_path

        return tel_counts, max_tels, max_tels_file


def main():
    # Run the tool
    tool = SelectSubarrayEvents()
    tool.run()


if __name__ == "__main__":
    main()
