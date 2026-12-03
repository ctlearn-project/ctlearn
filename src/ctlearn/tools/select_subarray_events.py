"""Select subarray-level DL2 events across telescope-subset HDF5 files."""

__all__ = [
    "SelectSubarrayEvents",
]

import uuid
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import ClassVar

import ctao_datamodel.models.dataproducts as dp
import numpy as np
import tables
from astropy.table import vstack
from astropy.time import Time
from ctao_datamodel.models.dataproducts import Software
from ctapipe.core import Provenance, Tool, ToolConfigurationError, traits
from ctapipe.core.traits import (
    Dict,
    List,
    Unicode,
    flag,
)
from ctapipe.instrument import FocalLengthKind, SubarrayDescription
from ctapipe.io import HDF5Merger, read_table, write_table
from ctapipe.io.hdf5dataformat import (
    DL0_SUBARRAY_TRIGGER_TABLE,
    DL1_SUBARRAY_TRIGGER_TABLE,
    DL1_TEL_IMAGES_GROUP,
    DL1_TEL_PARAMETERS_GROUP,
    DL2_SUBARRAY_ENERGY_GROUP,
    DL2_SUBARRAY_GEOMETRY_GROUP,
    DL2_SUBARRAY_GROUP,
    DL2_SUBARRAY_PARTICLETYPE_GROUP,
    DL2_TEL_ENERGY_GROUP,
    DL2_TEL_GEOMETRY_GROUP,
    DL2_TEL_GROUP,
    DL2_TEL_PARTICLETYPE_GROUP,
)
from ctapipe.io.metadata import (
    activity_from_provenance,
    read_ctao_metadata,
    write_product_metadata_hdf5,
)

from ctlearn import __version__ as ctlearn_version
from ctlearn import get_repository_url

SUBARRAY_EVENT_KEYS = ["obs_id", "event_id"]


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
            "Tool.overwrite",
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
        self.activity_start_time = Time.now()

        args = self.parser.parse_args(self.extra_args)
        input_files = [*self.input_files, *args.input_files]
        if self.input_dir is not None:
            input_files.extend(sorted(self.input_dir.glob(self.file_pattern)))

        if not input_files:
            raise ToolConfigurationError(
                "No input files provided; provide --input-dir "
                "or input files as positional arguments."
            )

        missing = [path for path in input_files if not path.is_file()]
        if missing:
            raise ToolConfigurationError(f"Input file(s) not found: {missing}")

        self.input_files = input_files

        counts = Counter(path.resolve() for path in self.input_files)
        duplicated = [path for path, count in counts.items() if count > 1]
        if duplicated:
            raise ToolConfigurationError(
                f"Same file given multiple times. Duplicated files are: {duplicated}"
            )

        if self.output_path.resolve() in counts:
            raise ToolConfigurationError(
                f"Output path '{self.output_path}' matches one of the input files."
            )

        unknown_tasks = [
            task for task in self.reco_tasks if task not in self.table_names
        ]
        if unknown_tasks:
            raise ToolConfigurationError(
                f"Unknown reconstruction tasks {unknown_tasks}; "
                f"expected keys from {list(self.table_names)}."
            )

        self.check_output(self.output_path)

        subarrays = {
            str(file): SubarrayDescription.from_hdf(
                str(file), focal_length_choice=FocalLengthKind.EQUIVALENT
            )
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

        for path in self.input_files:
            Provenance().add_input_file(path, role="DL2/Event", add_meta=False)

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
            str(self.output_path),
            overwrite=self.overwrite,
            dl2_subarray=False,
            dl2_telescope=False,
            parent=self,
        ) as merger:
            merger(self.max_tels_file)

        self._trigger_obs_ids, self._trigger_event_ids = self._load_trigger_keys()
        self._trigger_sort_order = None
        self._trigger_inv_order = None

    def start(self):
        """Combine DL2 subarray prediction tables across telescope subsets."""
        for reco_task in self.reco_tasks:
            self.log.info("Processing reconstruction task: %s", reco_task)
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
            selected_table = self._align_to_trigger_order(selected_table, reco_task)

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
        """Update CTAO product metadata, record output provenance, and shut down."""
        self._update_metadata()
        Provenance().add_output_file(self.output_path, role="DL2/Event")
        self.log.info("Finished processing all reconstruction tasks.")
        self.log.info("Tool is shutting down")

    def _load_trigger_keys(self):
        """Load ``(obs_id, event_id)`` keys from ``max_tels_file``'s trigger table."""
        with tables.open_file(self.max_tels_file, mode="r") as h5file:
            for trigger_path in (
                DL1_SUBARRAY_TRIGGER_TABLE,
                DL0_SUBARRAY_TRIGGER_TABLE,
            ):
                if trigger_path in h5file.root:
                    trigger_node = h5file.root[trigger_path]
                    return (
                        np.asarray(trigger_node.col("obs_id")),
                        np.asarray(trigger_node.col("event_id")),
                    )
        self.log.warning(
            "No subarray trigger table found in '%s'; writing DL2 tables sorted by %s.",
            self.max_tels_file,
            SUBARRAY_EVENT_KEYS,
        )
        return None, None

    def _align_to_trigger_order(self, selected_table, reco_task):
        """Reorder ``selected_table`` to match ``max_tels_file``'s trigger order."""
        if self._trigger_obs_ids is None or len(selected_table) == 0:
            return selected_table

        if len(self._trigger_obs_ids) != len(selected_table):
            self.log.warning(
                "Trigger table length (%d) does not match %s length (%d) in '%s'; "
                "writing DL2 table sorted by %s.",
                len(self._trigger_obs_ids),
                reco_task,
                len(selected_table),
                self.max_tels_file,
                SUBARRAY_EVENT_KEYS,
            )
            return selected_table

        sel_obs = np.asarray(selected_table[SUBARRAY_EVENT_KEYS[0]])
        sel_evt = np.asarray(selected_table[SUBARRAY_EVENT_KEYS[1]])
        if np.array_equal(self._trigger_obs_ids, sel_obs) and np.array_equal(
            self._trigger_event_ids, sel_evt
        ):
            return selected_table

        if self._trigger_sort_order is None:
            sort_order = np.lexsort((self._trigger_event_ids, self._trigger_obs_ids))
            inv_order = np.empty(len(sort_order), dtype=np.intp)
            inv_order[sort_order] = np.arange(len(sort_order))
            self._trigger_sort_order = sort_order
            self._trigger_inv_order = inv_order

        if not (
            np.array_equal(self._trigger_obs_ids[self._trigger_sort_order], sel_obs)
            and np.array_equal(
                self._trigger_event_ids[self._trigger_sort_order], sel_evt
            )
        ):
            self.log.warning(
                "Trigger table keys do not match %s events in '%s'; "
                "writing DL2 table sorted by %s.",
                reco_task,
                self.max_tels_file,
                SUBARRAY_EVENT_KEYS,
            )
            return selected_table

        return selected_table[self._trigger_inv_order]

    def _update_metadata(self):
        """Update CTAO product metadata in the output HDF5 file."""
        ctao_metadata = read_ctao_metadata(self.output_path)
        current_activity = Provenance().current_activity
        if current_activity is not None:
            activity = activity_from_provenance(current_activity)
            activity.software = Software(
                name="ctlearn",
                version=ctlearn_version,
                url=get_repository_url(),
            )
            activity.end = Time.now()
        else:
            activity = ctao_metadata.activity
            if activity is not None:
                activity.id = uuid.uuid4()
                activity.name = self.name
                activity.software = Software(
                    name="ctlearn",
                    version=ctlearn_version,
                    url=get_repository_url(),
                )
                activity.start = self.activity_start_time
                activity.end = Time.now()

        with tables.open_file(self.output_path, mode="r+") as h5_file:
            if DL2_SUBARRAY_GROUP in h5_file.root or DL2_TEL_GROUP in h5_file.root:
                ctao_metadata.data.level = dp.DataLevel.DL2
            ctao_metadata.instance.sublevel_id = self._get_processing_sublevel(h5_file)
            ctao_metadata.activity = activity
            ctao_metadata.creation_time = Time.now()
            ctao_metadata.instance.id = uuid.uuid4()
            write_product_metadata_hdf5(
                product=ctao_metadata,
                h5file=h5_file,
                remove_legacy=True,
            )

    @staticmethod
    def _get_processing_sublevel(h5_file) -> dp.ProcessingSublevel | None:
        """Compute CTAO processing sublevel flags from groups present in the file."""
        sublevel = dp.ProcessingSublevel(0)

        if DL1_TEL_IMAGES_GROUP in h5_file.root:
            sublevel |= dp.ProcessingSublevel.IMAGES
        if DL1_TEL_PARAMETERS_GROUP in h5_file.root:
            sublevel |= dp.ProcessingSublevel.PARAMETERS

        dl2_sublevels = (
            (
                dp.ProcessingSublevel.GEOMETRY,
                DL2_SUBARRAY_GEOMETRY_GROUP,
                DL2_TEL_GEOMETRY_GROUP,
            ),
            (
                dp.ProcessingSublevel.ENERGY,
                DL2_SUBARRAY_ENERGY_GROUP,
                DL2_TEL_ENERGY_GROUP,
            ),
            (
                dp.ProcessingSublevel.GAMMANESS,
                DL2_SUBARRAY_PARTICLETYPE_GROUP,
                DL2_TEL_PARTICLETYPE_GROUP,
            ),
        )
        for sublevel_flag, subarray_group, tel_group in dl2_sublevels:
            if subarray_group in h5_file.root or tel_group in h5_file.root:
                sublevel |= sublevel_flag

        return sublevel or None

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
