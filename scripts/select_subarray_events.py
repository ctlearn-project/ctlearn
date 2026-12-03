import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import ClassVar

import numpy as np
from astropy.table import vstack
from ctapipe.core import Tool, ToolConfigurationError, traits
from ctapipe.core.traits import (
    Dict,
    List,
    Unicode,
    flag,
)
from ctapipe.instrument import SubarrayDescription
from ctapipe.io import HDF5Merger, read_table, write_table

DL2_SUBARRAY_GROUP = "/dl2/event/subarray"
SUBARRAY_EVENT_KEYS = ["obs_id", "event_id"]

__all__ = [
    "SelectSubarrayEvents",
]


class SelectSubarrayEvents(Tool):
    """Select subarray events from DL2 HDF5 files across telescope subsets.

    This tool reads DL2 subarray predictions from multiple input HDF5 files
    generated with different telescope combinations and selects, for each unique
    ``(obs_id, event_id)``, the valid prediction with the highest number of
    participating telescopes. For events where no input file has a valid
    prediction, the invalid fallback row (with NaN values) from the
    maximum-telescope file is preserved.

    Parameters
    ----------
    input_dir : str
        Input directory containing ctapipe HDF5 files including predictions.
    input_files : list
        List of input ctapipe HDF5 files including predictions.
    file_pattern : str
        Glob pattern for matching files in ``input_dir``.
    table_names : dict
        Name of the reconstruction algorithm used to generate the DL2 data
        for each task.
    reco_tasks : list
        List of reconstruction tasks to process.
    output_path : str
        Output path to save the combined DL2 prediction results.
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
        traits.Path(exists=True, directory_ok=False),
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

    output_path = traits.Path(
        default_value="./output.dl2.h5",
        allow_none=False,
        help="Output path to save the dl2 prediction results",
    ).tag(config=True)

    parser = ArgumentParser()
    parser.add_argument("input_files", nargs="*", type=Path)

    aliases: ClassVar = {
        ("i", "input-dir"): "SelectSubarrayEvents.input_dir",
        ("p", "pattern"): "SelectSubarrayEvents.file_pattern",
        ("r", "reco-tasks"): "SelectSubarrayEvents.reco_tasks",
        ("o", "output"): "SelectSubarrayEvents.output_path",
    }

    flags: ClassVar = {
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
        """Validate input files, determine reference subarray, and initialize output."""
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

        counts = Counter(path.resolve() for path in self.input_files)
        duplicated = [path for path, count in counts.items() if count > 1]
        if duplicated:
            raise ToolConfigurationError(
                f"Same file given multiple times. Duplicated files are: {duplicated}"
            )

        unknown_tasks = [
            task for task in self.reco_tasks if task not in self.table_names
        ]
        if unknown_tasks:
            raise ToolConfigurationError(
                f"Unknown reconstruction tasks {unknown_tasks}; "
                f"expected keys from {list(self.table_names)}."
            )

        subarrays = {
            str(file): SubarrayDescription.from_hdf(str(file))
            for file in self.input_files
        }
        self.tel_indices = {
            file_path: subarray.tel_indices for file_path, subarray in subarrays.items()
        }

        # Validate telescope combinations before selecting the reference subarray
        self.tel_counts, self.max_tels, self.max_tels_file = (
            self._validate_tel_combinations()
        )
        self.subarray = subarrays[self.max_tels_file]

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Disable waveform/image copying by default for standard DL2 output
        for merger_default in (
            "r0_waveforms",
            "r1_waveforms",
            "dl1_images",
            "true_images",
        ):
            self.config.setdefault("HDF5Merger", {}).setdefault(merger_default, False)
        with HDF5Merger(
            str(self.output_path), dl2_subarray=False, dl2_telescope=False, parent=self
        ) as merger:
            merger(self.max_tels_file)

    def start(self):
        """Combine DL2 subarray prediction tables across telescope subsets."""
        for reco_task in self.reco_tasks:
            self.log.info(f"Processing reconstruction task: {reco_task}")
            prefix = self.table_names[reco_task]
            valid_col = f"{prefix}_is_valid"
            tel_col = f"{prefix}_telescopes"
            table_path = f"{DL2_SUBARRAY_GROUP}/{reco_task}/{prefix}"

            reco_tables = []
            max_tels_initial_len = None

            for file_path, tel_ids in self.tel_indices.items():
                reco_table = read_table(file_path, table_path)

                if file_path != self.max_tels_file:
                    # Keep only valid predictions from subset files before remapping
                    reco_table = reco_table[reco_table[valid_col]]
                    reco_table[tel_col] = self._remap_telescope_mask(
                        reco_table[tel_col], tel_ids, len(reco_table), file_path
                    )
                else:
                    # Keep all rows (including invalid ones) from max_tels_file
                    # to preserve NaNs for events without any valid prediction
                    max_tels_initial_len = len(reco_table)
                    self._validate_unique_events(reco_table, reco_task, is_sorted=False)
                    if reco_table[tel_col].ndim == 1 and self.max_tels == 1:
                        reco_table[tel_col] = np.asarray(
                            reco_table[tel_col], dtype=bool
                        ).reshape(max_tels_initial_len, 1)

                reco_tables.append(reco_table)

            stacked_table = vstack(reco_tables)
            selected_table = self._select_best_events(stacked_table, reco_task)

            if (
                max_tels_initial_len is not None
                and len(selected_table) != max_tels_initial_len
            ):
                raise ValueError(
                    f"Length mismatch for {reco_task}: "
                    f"final table has {len(selected_table)} rows, "
                    f"but initial max_tels_file had {max_tels_initial_len} rows"
                )

            self._validate_unique_events(selected_table, reco_task, is_sorted=True)

            write_table(
                selected_table,
                str(self.output_path),
                table_path,
                overwrite=True,
            )
            self.log.info(
                "DL2 prediction data was stored in '%s' under '%s'",
                self.output_path,
                table_path,
            )

    def finish(self):
        """Shut down the tool."""
        self.log.info("Finished processing all reconstruction tasks.")
        self.log.info("Tool is shutting down")

    def _remap_telescope_mask(self, raw_mask, tel_ids, n_rows, file_path):
        """Remap local per-event telescope mask columns to the full subarray layout."""
        local_mask = np.asarray(raw_mask, dtype=bool)
        if local_mask.ndim == 1:
            local_mask = local_mask.reshape(n_rows, 1)

        expected_shape = (n_rows, len(tel_ids))
        if local_mask.shape != expected_shape:
            raise ValueError(
                f"Telescope mask shape {local_mask.shape} in '{Path(file_path).name}' "
                f"does not match expected shape {expected_shape}"
            )

        tel_mask = np.zeros((n_rows, self.max_tels), dtype=bool)
        if n_rows == 0 or not tel_ids:
            return tel_mask

        ordered_tel_ids = [
            tel_id for tel_id, _ in sorted(tel_ids.items(), key=lambda item: item[1])
        ]
        global_indices = self.subarray.tel_ids_to_indices(ordered_tel_ids)
        tel_mask[:, global_indices] = local_mask
        return tel_mask

    def _select_best_events(self, reco_tables, reco_task):
        """Select one row per unique event, maximizing valid telescope count."""
        if len(reco_tables) == 0:
            return reco_tables

        prefix = self.table_names[reco_task]
        is_valid = np.asarray(reco_tables[f"{prefix}_is_valid"], dtype=bool)
        tel_masks = np.asarray(reco_tables[f"{prefix}_telescopes"], dtype=bool)
        if tel_masks.ndim == 1:
            tel_masks = tel_masks[:, np.newaxis]

        tel_counts_per_row = tel_masks.sum(axis=1)
        score = np.where(is_valid, tel_counts_per_row, -1)

        obs_ids = np.asarray(reco_tables[SUBARRAY_EVENT_KEYS[0]])
        event_ids = np.asarray(reco_tables[SUBARRAY_EVENT_KEYS[1]])
        order = np.lexsort((-score, event_ids, obs_ids))

        sorted_obs = obs_ids[order]
        sorted_evt = event_ids[order]
        is_first = np.empty(len(order), dtype=bool)
        is_first[0] = True
        is_first[1:] = (sorted_obs[1:] != sorted_obs[:-1]) | (
            sorted_evt[1:] != sorted_evt[:-1]
        )
        return reco_tables[order[is_first]]

    @staticmethod
    def _validate_unique_events(table, reco_task, *, is_sorted=False):
        """Ensure ``(obs_id, event_id)`` pairs in ``table`` contain no duplicates."""
        if len(table) <= 1:
            return

        obs_ids = np.asarray(table[SUBARRAY_EVENT_KEYS[0]])
        event_ids = np.asarray(table[SUBARRAY_EVENT_KEYS[1]])
        if not is_sorted:
            order = np.lexsort((event_ids, obs_ids))
            obs_ids = obs_ids[order]
            event_ids = event_ids[order]

        dup_mask = (obs_ids[1:] == obs_ids[:-1]) & (event_ids[1:] == event_ids[:-1])
        if np.any(dup_mask):
            duplicates = sorted(
                set(
                    zip(
                        obs_ids[1:][dup_mask].tolist(),
                        event_ids[1:][dup_mask].tolist(),
                        strict=True,
                    )
                )
            )
            raise ValueError(
                f"Duplicate (obs_id, event_id) pairs found in {reco_task}: {duplicates}"
            )

    def _validate_tel_combinations(self):
        """Validate telescope combinations across all input files.

        Ensures a unique file has the maximum number of telescopes, every other
        file uses a subset of those telescopes, and no two files share the exact
        same telescope combination.

        Returns
        -------
        tel_counts : dict
            Mapping of file paths to telescope counts.
        max_tels : int
            Maximum number of telescopes across all files.
        max_tels_file : str
            Full path to the file with maximum telescopes.
        """
        tel_counts = {
            file_path: len(tel_ids) for file_path, tel_ids in self.tel_indices.items()
        }

        max_tels = max(tel_counts.values())
        max_tel_files = [f for f, count in tel_counts.items() if count == max_tels]

        if len(max_tel_files) != 1:
            raise ToolConfigurationError(
                f"Expected exactly one file with {max_tels} telescopes, "
                f"but found {len(max_tel_files)}: {max_tel_files}"
            )

        max_tels_file = max_tel_files[0]
        max_tel_set = frozenset(self.tel_indices[max_tels_file])

        tel_combinations = {}
        for file_path, tel_ids in self.tel_indices.items():
            tel_set = frozenset(tel_ids)
            if not tel_set.issubset(max_tel_set):
                extra_tels = sorted(int(t) for t in tel_set - max_tel_set)
                raise ToolConfigurationError(
                    f"File '{Path(file_path).name}' contains telescope IDs "
                    f"{extra_tels} not present in '{Path(max_tels_file).name}'"
                )
            if tel_set in tel_combinations:
                duplicates = [
                    Path(tel_combinations[tel_set]).name,
                    Path(file_path).name,
                ]
                raise ToolConfigurationError(
                    f"Duplicate telescope combination found: {duplicates}"
                )
            tel_combinations[tel_set] = file_path

        return tel_counts, max_tels, max_tels_file


def main():
    """Run the SelectSubarrayEvents tool."""
    tool = SelectSubarrayEvents()
    tool.run()


if __name__ == "__main__":
    main()
