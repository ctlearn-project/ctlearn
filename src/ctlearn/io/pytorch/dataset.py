"""PyTorch dataset for data loading."""

__all__ = ["PyTorchDataset"]

import copy
import weakref
from collections import OrderedDict

import numpy as np
import tables
import torch
from torch.utils.data import Dataset

from ctlearn.core.utils import get_stereo_group_keys


def _close_reader_files(files):
    """Close any open PyTables file handles owned by a worker reader."""
    for file_handle in list(files.values()):
        if getattr(file_handle, "isopen", False):
            file_handle.close()


def _detach_component_for_pickle(component):
    """Shallow-copy a ctapipe Component without mutating its live traitlet state."""
    detached = copy.copy(component)
    if hasattr(component, "_trait_values"):
        detached._trait_values = component._trait_values.copy()
        detached._trait_values["parent"] = None
    if hasattr(component, "_trait_notifiers"):
        detached._trait_notifiers = {}
    if hasattr(component, "_trait_validators"):
        detached._trait_validators = {}
    return detached


def _strip_table_indices(table):
    """Return a shallow copy of an Astropy Table without indices for pickling."""
    stripped = table.copy(copy_data=False)
    for idx in list(stripped.indices):
        col_names = tuple(col.info.name for col in idx.columns)
        stripped.remove_indices(col_names[0] if len(col_names) == 1 else col_names)
    return stripped


def _to_float32_array(data):
    """Stack a list of arrays into a single contiguous float32 NumPy array."""
    return np.ascontiguousarray(np.asarray(data, dtype=np.float32))


class PyTorchDataset(Dataset):
    """
    Generates items/batches for PyTorch application based on DLDataReader.
    """

    def __init__(
        self,
        DLDataReader,
        indices,
        tasks,
        sort_by_intensity=False,
        stack_telescope_images=False,
    ):
        """
        Initialize the PyTorchDataset.

        Parameters
        ----------
        DLDataReader : dl1_data_handler.reader.DLDataReader
            Data reader instance responsible for reading DL1/R1 data files.
        indices : list or numpy.ndarray
            List of event indices in the reader dataset to include in this PyTorch dataset instance.
        tasks : list of str
            List of target tasks to prepare labels for (e.g., ['type'], ['energy'], ['skydirection'], ['cameradirection']).
        sort_by_intensity : bool, optional
            Whether to sort telescope images by Hillas intensity in descending order (default: False).
        stack_telescope_images : bool, optional
            Whether to stack telescope images along the channel dimension in stereo mode (default: False).
        """
        super().__init__()
        self.DLDataReader = DLDataReader
        self.indices = list(indices)
        self.tasks = tasks
        self.sort_by_intensity = sort_by_intensity
        self.stack_telescope_images = stack_telescope_images
        self._reader_file_paths = None
        self._reader_index_columns = None
        self._reader_stereo_group_keys = None

        # Convert Keras (H, W, C) input_shape to PyTorch (C, H, W)
        if self.DLDataReader.__class__.__name__ != "DLFeatureVectorReader":
            # 2. Extract base Keras shape safely (H, W, C)
            if self.DLDataReader.mode == "mono":
                keras_shape = self.DLDataReader.input_shape
            elif self.DLDataReader.mode == "stereo":
                first_tel = next(iter(self.DLDataReader.selected_telescopes))
                keras_shape = self.DLDataReader.input_shape[first_tel]
                # In Keras, 4D input shapes are usually (batch/num_tels, H, W, C)
                if self.stack_telescope_images:
                    num_tels, h, w, c = keras_shape
                    keras_shape = (h, w, num_tels * c)

            # Permute Keras (H, W, C) to PyTorch (C, H, W) via unpacking
            h, w, c = keras_shape
            self.input_shape = (c, h, w)

    def __getstate__(self):
        """Serialize dataset without open PyTables handles, parent refs, or Astropy indices."""
        state = self.__dict__.copy()
        reader = self.DLDataReader
        if hasattr(reader, "files"):
            reader_copy = _detach_component_for_pickle(reader)
            if getattr(reader, "quality_query", None) is not None:
                reader_copy.quality_query = _detach_component_for_pickle(
                    reader.quality_query
                )
            if isinstance(getattr(reader, "image_mappers", None), dict):
                reader_copy.image_mappers = {
                    name: _detach_component_for_pickle(mapper)
                    for name, mapper in reader.image_mappers.items()
                }
            if getattr(reader, "example_identifiers", None) is not None:
                state["_reader_index_columns"] = [
                    tuple(col.info.name for col in idx.columns)
                    for idx in reader.example_identifiers.indices
                ]
                reader_copy.example_identifiers = _strip_table_indices(
                    reader.example_identifiers
                )
            if getattr(reader, "example_identifiers_grouped", None) is not None:
                state["_reader_stereo_group_keys"] = list(
                    reader.example_identifiers_grouped.groups.keys.colnames
                )
                reader_copy.example_identifiers_grouped = None
            state["_reader_file_paths"] = list(reader.files.keys())
            reader_copy.files = OrderedDict()
            state["DLDataReader"] = reader_copy
        return state

    def __setstate__(self, state):
        """Restore dataset state and rebuild Astropy table indices/groups."""
        self.__dict__.update(state)
        if getattr(self.DLDataReader, "example_identifiers", None) is not None:
            for col_names in self._reader_index_columns or ():
                self.DLDataReader.example_identifiers.add_index(
                    col_names[0] if len(col_names) == 1 else list(col_names)
                )
            if self._reader_stereo_group_keys:
                self.DLDataReader.example_identifiers_grouped = (
                    self.DLDataReader.example_identifiers.group_by(
                        self._reader_stereo_group_keys
                    )
                )

    def _ensure_reader_files_open(self):
        """Open independent read-only PyTables handles inside spawned workers."""
        if (
            self._reader_file_paths
            and hasattr(self.DLDataReader, "files")
            and not self.DLDataReader.files
        ):
            self.DLDataReader.files = OrderedDict(
                (filename, tables.open_file(filename, mode="r"))
                for filename in self._reader_file_paths
            )
            weakref.finalize(self, _close_reader_files, self.DLDataReader.files)

    def __len__(self):
        """
        Calculate and return the total number of items in the dataset.

        Returns
        -------
        int
            Number of event indices in the dataset.
        """
        return len(self.indices)

    def __getitem__(self, idx):
        """
        Retrieves a single data item or batch slice at the given index.

        Parameters
        ----------
        idx : int or slice or list of int
            Index or indices of the item(s) to retrieve.

        Returns
        -------
        features : torch.Tensor
            Telescope image tensor(s) formatted in PyTorch channel order (C, H, W).
        labels : torch.Tensor or dict of torch.Tensor
            Target label tensor or dictionary of tensors corresponding to configured tasks.
        """
        self._ensure_reader_files_open()
        # Support both single index lookup and batch slice lookup
        if isinstance(idx, (int, np.integer)):
            batch_indices = [self.indices[idx]]
        else:
            batch_indices = [self.indices[i] for i in idx]

        if self.DLDataReader.mode == "mono":
            batch = self.DLDataReader.generate_mono_batch(batch_indices)
            features, labels = self._get_mono_item(batch)
        elif self.DLDataReader.mode == "stereo":
            batch = self.DLDataReader.generate_stereo_batch(batch_indices)
            features, labels = self._get_stereo_item(batch)

        # Remove explicit batch dim if caller requested a single index
        if isinstance(idx, (int, np.integer)):
            if isinstance(features, torch.Tensor):
                features = features.squeeze(0)
            if isinstance(labels, dict):
                labels = {k: v.squeeze(0) for k, v in labels.items()}
            elif isinstance(labels, torch.Tensor):
                labels = labels.squeeze(0)

        return features, labels

    def _get_mono_item(self, batch):
        """
        Retrieve a monoscopic data example from the dataset including images and target labels.

        Parameters
        ----------
        batch : dict or astropy.table.Table
            Raw mono batch retrieved from DLDataReader.

        Returns
        -------
        features : torch.Tensor
            Tensor of image features with shape (B, C, H, W).
        labels : torch.Tensor or dict of torch.Tensor
            Labels for the requested tasks.
        """
        labels = {}
        # Transpose raw batch: (B, H, W, C) -> (B, C, H, W)
        raw_features = torch.from_numpy(batch["features"].data).float()
        features = raw_features.permute(0, 3, 1, 2)

        # Construct task tensors
        if "type" in self.tasks:
            # Return class indices directly as 1D long tensor
            type_labels = torch.from_numpy(
                batch["true_shower_primary_class"].data
            ).long()
            labels["type"] = type_labels
            if len(self.tasks) == 1:
                labels = type_labels

        if "energy" in self.tasks:
            energy_tensor = torch.from_numpy(batch["log_true_energy"].data).float()
            if isinstance(labels, dict):
                labels["energy"] = energy_tensor
            else:
                labels = energy_tensor

        if "skydirection" in self.tasks:
            sky = np.stack((batch["fov_lon"].data, batch["fov_lat"].data), axis=1)
            sky_tensor = torch.from_numpy(sky).float()
            if isinstance(labels, dict):
                labels["skydirection"] = sky_tensor

        if "cameradirection" in self.tasks:
            cam = np.stack(
                (batch["cam_coord_offset_x"].data, batch["cam_coord_offset_y"].data),
                axis=1,
            )
            cam_tensor = torch.from_numpy(cam).float()
            if isinstance(labels, dict):
                labels["cameradirection"] = cam_tensor

        return features, labels

    def _get_stereo_item(self, batch):
        """
        Retrieve a stereoscopic data example representing array events.

        Parameters
        ----------
        batch : astropy.table.Table
            Raw stereo batch retrieved from DLDataReader.

        Returns
        -------
        features : torch.Tensor
            Tensor of image features or feature vectors.
        labels : torch.Tensor or dict of torch.Tensor
            Target labels for the array event.
        """
        labels = {}
        batch_grouped = batch.group_by(
            get_stereo_group_keys(self.DLDataReader.process_type)
        )

        features, mono_feature_vectors, stereo_feature_vectors = [], [], []
        true_shower_primary_class = []
        log_true_energy = []
        fov_lon, fov_lat = [], []
        cam_coord_offset_x, cam_coord_offset_y = [], []

        for group_element in batch_grouped.groups:
            if "features" in batch.colnames:
                if self.sort_by_intensity:
                    group_element.sort(["hillas_intensity"], reverse=True)
                if self.stack_telescope_images:
                    plain_features = group_element["features"].data
                    stacked_features = np.concatenate(
                        [plain_features[i] for i in range(plain_features.shape[0])],
                        axis=-1,
                    )
                    features.append(stacked_features)
                else:
                    features.append(group_element["features"].data)

            if "mono_feature_vectors" in batch.colnames:
                mono_feature_vectors.append(group_element["mono_feature_vectors"].data)
            if "stereo_feature_vectors" in batch.colnames:
                stereo_feature_vectors.append(
                    group_element["stereo_feature_vectors"].data
                )

            if "type" in self.tasks:
                true_shower_primary_class.append(
                    group_element["true_shower_primary_class"].data[0]
                )
            if "energy" in self.tasks:
                log_true_energy.append(group_element["log_true_energy"].data[0])
            if "skydirection" in self.tasks:
                fov_lon.append(group_element["fov_lon"].data[0])
                fov_lat.append(group_element["fov_lat"].data[0])
            if "cameradirection" in self.tasks:
                cam_coord_offset_x.append(group_element["cam_coord_offset_x"].data)
                cam_coord_offset_y.append(group_element["cam_coord_offset_y"].data)

        # Construct task tensors
        if "type" in self.tasks:
            # 1D Tensor of class indices: shape (batch_size,)
            type_labels = torch.from_numpy(
                np.asarray(true_shower_primary_class, dtype=np.int64)
            )
            labels["type"] = type_labels
            if len(self.tasks) == 1:
                labels = type_labels

        if "energy" in self.tasks:
            energy_tensor = torch.from_numpy(_to_float32_array(log_true_energy))
            if isinstance(labels, dict):
                labels["energy"] = energy_tensor

        if "skydirection" in self.tasks:
            sky = np.stack((np.array(fov_lon), np.array(fov_lat)), axis=1)
            sky_tensor = torch.from_numpy(sky).float()
            if isinstance(labels, dict):
                labels["skydirection"] = sky_tensor

        if "cameradirection" in self.tasks:
            cam = np.stack(
                (np.array(cam_coord_offset_x), np.array(cam_coord_offset_y)),
                axis=1,
            )
            cam_tensor = torch.from_numpy(cam).float()
            if isinstance(labels, dict):
                labels["cameradirection"] = cam_tensor

        # Permute feature axes to PyTorch channel conventions
        # Note: use ``torch.from_numpy`` on a single float32 NumPy array instead of
        # ``torch.tensor(np.array(...))``. The latter performs an additional
        # multi-threaded copy that spins up all OpenMP threads of the machine
        # and leads to a huge CPU usage without any speed-up.
        if "features" in batch.colnames:
            raw_features = torch.from_numpy(_to_float32_array(features))
            # Shape: (B, H, W, C) -> Permute to (B, C, H, W)
            features = raw_features.permute(0, 3, 1, 2)
        if "mono_feature_vectors" in batch.colnames:
            features = torch.from_numpy(_to_float32_array(mono_feature_vectors))
        if "stereo_feature_vectors" in batch.colnames:
            features = torch.from_numpy(_to_float32_array(stereo_feature_vectors))

        return features, labels
