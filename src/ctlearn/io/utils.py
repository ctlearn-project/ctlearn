"""Utilities shared by the Keras and PyTorch data loaders."""

__all__ = ["get_stereo_group_keys"]

from dl1_data_handler.io.reader.base import ProcessType


def get_stereo_group_keys(process_type):
    """
    Return the columns that identify one telescope type of an array event in a stereo batch.

    Events are identified by ``(obs_id, event_id, file_index)``. The pair
    ``(obs_id, event_id)`` alone is not unique across files: signal and
    background productions can reuse the same run numbers and event IDs.

    Parameters
    ----------
    process_type : dl1_data_handler.io.reader.base.ProcessType
        Process type of the data (simulation or observation).

    Returns
    -------
    list of str
        Column names to group the stereo batch by.
    """
    keys = ["obs_id", "event_id", "file_index", "tel_type_id"]
    if process_type == ProcessType.Simulation:
        keys.append("true_shower_primary_class")
    return keys
