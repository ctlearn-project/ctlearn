import sys
import warnings

import numpy as np
import pytest
import tables
from astropy.table import Column, Table
from ctapipe.io import write_table
from dl1_data_handler.core.mapper.image import ImageMapper
from dl1_data_handler.io.reader.image import get_unmapped_image

from ctlearn.io import fast_lst1
from ctlearn.io.fast_lst1 import (
    SUPPORTED_CHANNELS,
    FastImageMapper,
    get_unmapped_images_batch,
    iter_lst1_macro_blocks,
    iter_lst1_single_pass_blocks,
    required_image_columns,
    resolve_matching_row_indices,
)
from ctlearn.tools.utils import get_lst1_subarray_description

ALL_CHANNELS = list(SUPPORTED_CHANNELS)


@pytest.mark.parametrize(
    ("channels", "expected"),
    [
        (["image"], ("image",)),
        (["log_image"], ("image",)),
        (["cleaned_image"], ("image", "image_mask")),
        (["peak_time"], ("peak_time",)),
        (["cleaned_relative_peak_time"], ("peak_time", "image_mask")),
        (
            ["cleaned_image", "cleaned_relative_peak_time"],
            ("image", "peak_time", "image_mask"),
        ),
    ],
)
def test_required_image_columns(channels, expected):
    assert required_image_columns(channels) == expected


def test_resolve_matching_row_indices_sorted_unsorted_and_duplicates():
    # Sorted, with gaps and non-matching IDs
    img_rows, param_rows = resolve_matching_row_indices(
        np.array([10, 20, 30, 40, 50]),
        np.array([5, 20, 40, 60]),
    )
    assert np.array_equal(img_rows, [1, 3])
    assert np.array_equal(param_rows, [1, 2])

    # Unsorted image_event_ids and unsorted valid_event_ids
    img_rows, param_rows = resolve_matching_row_indices(
        np.array([40, 10, 50, 20, 30]),
        np.array([30, 10, 99, 40]),
    )
    # Ordered by ascending image row: row 0 (eid 40 -> param 3), row 1 (eid 10 -> param 1), row 4 (eid 30 -> param 0)
    assert np.array_equal(img_rows, [0, 1, 4])
    assert np.array_equal(param_rows, [3, 1, 0])

    # Duplicate event_ids in image table
    img_rows, param_rows = resolve_matching_row_indices(
        np.array([20, 10, 20, 30]),
        np.array([10, 20]),
    )
    assert np.array_equal(img_rows, [0, 1, 2])
    assert np.array_equal(param_rows, [1, 0, 1])

    # Empty inputs
    img_rows, param_rows = resolve_matching_row_indices(
        np.array([], dtype=np.int64), np.array([1, 2])
    )
    assert len(img_rows) == 0 and len(param_rows) == 0


@pytest.mark.parametrize("channels_first", [False, True])
@pytest.mark.parametrize(
    "transforms",
    [
        {
            "image_scale": 0.0,
            "image_offset": 0,
            "peak_time_scale": 0.0,
            "peak_time_offset": 0,
        },
        {
            "image_scale": 12.5,
            "image_offset": 3.0,
            "peak_time_scale": 4.0,
            "peak_time_offset": 1.25,
        },
    ],
)
def test_get_unmapped_images_batch_parity(channels_first, transforms):
    rng = np.random.default_rng(123)
    n_events, n_pixels = 12, 1855
    images = rng.normal(45.0, 25.0, size=(n_events, n_pixels)).astype(np.float32)
    peak_times = rng.normal(12.0, 3.0, size=(n_events, n_pixels)).astype(np.float32)
    image_masks = rng.integers(0, 2, size=(n_events, n_pixels), dtype=bool)
    # Edge cases: empty cleaning mask and all-zero peak_time
    image_masks[0] = False
    peak_times[1] = 0.0

    # Reference per channel separately because dl1_data_handler mutates peak_time in-place
    ref_channels = []
    for ch in ALL_CHANNELS:
        tbl = Table()
        tbl.add_column(Column(images.copy(), name="image", dtype=np.float32))
        tbl.add_column(Column(peak_times.copy(), name="peak_time", dtype=np.float32))
        tbl.add_column(Column(image_masks.copy(), name="image_mask", dtype=bool))
        ref_ch = np.stack(
            [get_unmapped_image(row, [ch], transforms)[:, 0] for row in tbl], axis=0
        )
        ref_channels.append(ref_ch)
    ref = np.stack(ref_channels, axis=1 if channels_first else 2)

    images_in = images.copy()
    masks_in = image_masks.copy()
    pt_in = peak_times.copy()
    got = get_unmapped_images_batch(
        images_in,
        masks_in,
        pt_in,
        ALL_CHANNELS,
        transforms,
        channels_first=channels_first,
    )

    assert got.dtype == np.float32
    assert got.shape == ref.shape
    # Inputs must not be mutated
    assert np.array_equal(images_in, images)
    assert np.array_equal(masks_in, image_masks)
    assert np.array_equal(pt_in, peak_times)
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    assert np.allclose(got, ref, atol=1e-5, equal_nan=True)

    # Pre-allocated buffer reuse + empty batch support
    out_buf = np.empty_like(got)
    got_reused = get_unmapped_images_batch(
        images,
        image_masks,
        peak_times,
        ALL_CHANNELS,
        transforms,
        channels_first=channels_first,
        out=out_buf,
    )
    assert got_reused is out_buf
    assert np.allclose(got_reused, ref, atol=1e-5, equal_nan=True)

    empty = get_unmapped_images_batch(
        images[:0],
        image_masks[:0],
        peak_times[:0],
        ALL_CHANNELS,
        transforms,
        channels_first=channels_first,
    )
    assert empty.shape[0] == 0


def test_get_unmapped_images_batch_selective_columns():
    rng = np.random.default_rng(7)
    images = rng.uniform(10.0, 50.0, size=(5, 1855)).astype(np.float32)
    got = get_unmapped_images_batch(
        images,
        None,
        None,
        ["image"],
        {"image_scale": 0.0, "image_offset": 0},
        channels_first=True,
    )
    assert got.shape == (5, 1, 1855)
    assert np.allclose(got[:, 0, :], images, atol=1e-6)


@pytest.mark.parametrize(
    "mapper_name",
    ["BilinearMapper", "NearestNeighborMapper", "OversamplingMapper", "HexagdlyMapper"],
)
@pytest.mark.parametrize("output_channels_first", [False, True])
def test_fast_image_mapper_parity(mapper_name, output_channels_first):
    subarray = get_lst1_subarray_description()
    geom = subarray.tel[1].camera.geometry
    mapper = ImageMapper.from_name(mapper_name, geometry=geom, subarray=subarray)
    fast_mapper = FastImageMapper(mapper)

    rng = np.random.default_rng(99)
    raw_npc = rng.normal(size=(8, geom.n_pixels, 2)).astype(np.float32)
    raw_ncp = np.ascontiguousarray(raw_npc.transpose(0, 2, 1))

    ref = mapper.map_image(raw_npc)
    if output_channels_first:
        ref = np.ascontiguousarray(ref.transpose(0, 3, 1, 2))

    out_buf = np.empty(ref.shape, dtype=np.float32)
    got = fast_mapper.map_batch(
        raw_ncp,
        input_channels_first=True,
        output_channels_first=output_channels_first,
        out=out_buf,
    )
    assert got is out_buf
    assert got.flags["C_CONTIGUOUS"]
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-5)

    # Also test fallback when mapping_table is absent
    class DummyMapper:
        image_shape = mapper.image_shape

        def map_image(self, x):
            return mapper.map_image(x)

    fallback_mapper = FastImageMapper(DummyMapper())
    got_fb = fallback_mapper.map_batch(
        raw_npc,
        input_channels_first=False,
        output_channels_first=output_channels_first,
    )
    assert got_fb.flags["C_CONTIGUOUS"]
    assert np.allclose(got_fb, ref, atol=1e-5)


def test_macro_block_and_single_pass_readers(tmp_path):
    h5_path = tmp_path / "test_lst1_blocks.h5"
    n_rows = 10
    n_pixels = 32
    rng = np.random.default_rng(11)
    # Deliberately unsorted event_ids
    event_ids = np.array([10, 3, 7, 1, 9, 2, 8, 5, 4, 6], dtype=np.int64)
    images = rng.normal(size=(n_rows, n_pixels)).astype(np.float32)
    peak_time = rng.normal(size=(n_rows, n_pixels)).astype(np.float32)
    image_mask = rng.integers(0, 2, size=(n_rows, n_pixels), dtype=bool)

    tbl = Table()
    tbl["event_id"] = event_ids
    tbl.add_column(Column(images, name="image", dtype=np.float32, shape=(n_pixels,)))
    tbl.add_column(
        Column(peak_time, name="peak_time", dtype=np.float32, shape=(n_pixels,))
    )
    tbl.add_column(Column(image_mask, name="image_mask", dtype=bool, shape=(n_pixels,)))
    table_path = "/dl1/event/telescope/image/LST_LSTCam"
    write_table(tbl, h5_path, table_path, overwrite=True)

    valid_eids = np.array([6, 1, 10, 4, 7], dtype=np.int64)

    for prefetch in (False, True):
        # Single-pass streaming
        collected_pidx = []
        collected_imgs = []
        for pidx, data in iter_lst1_single_pass_blocks(
            h5_path,
            table_path,
            valid_eids,
            ("image",),
            io_chunk_size=3,
            prefetch=prefetch,
        ):
            assert list(data.keys()) == ["image"]
            collected_pidx.append(pidx)
            collected_imgs.append(data["image"])
        pidx_all = np.concatenate(collected_pidx)
        imgs_all = np.concatenate(collected_imgs, axis=0)
        matched_eids = valid_eids[pidx_all]
        # Must visit surviving events in file row order: 10 (row 0), 7 (row 2), 1 (row 3), 4 (row 8), 6 (row 9)
        assert np.array_equal(matched_eids, [10, 7, 1, 4, 6])
        assert np.allclose(imgs_all, images[[0, 2, 3, 8, 9]])

        # Known row indices streaming with selective columns
        rows = np.array([0, 2, 3, 8, 9], dtype=np.int64)
        chunks = list(
            iter_lst1_macro_blocks(
                h5_path,
                table_path,
                rows,
                ("image", "image_mask"),
                io_chunk_size=2,
                prefetch=prefetch,
            )
        )
        assert len(chunks) == 3
        assert np.allclose(
            np.concatenate([c[2]["image"] for c in chunks], axis=0), images[rows]
        )
        assert "peak_time" not in chunks[0][2]

    # Verify clean early exit from prefetch iterator
    it = iter_lst1_single_pass_blocks(
        h5_path,
        table_path,
        valid_eids,
        ("image",),
        io_chunk_size=2,
        prefetch=True,
    )
    first = next(it)
    assert len(first[0]) > 0
    it.close()
    # Ensure PyTables file handles were closed cleanly
    with tables.open_file(h5_path, "r") as f:
        assert len(f.get_node(table_path)) == n_rows


@pytest.mark.parametrize("input_dtype", [np.int16, np.uint16])
def test_get_unmapped_images_batch_integer_dtypes_and_zero_masks(input_dtype):
    rng = np.random.default_rng(21)
    n_events, n_pixels = 6, 64
    images = rng.integers(0, 4000, size=(n_events, n_pixels), dtype=input_dtype)
    peak_times = rng.integers(0, 300, size=(n_events, n_pixels), dtype=input_dtype)
    image_masks = rng.integers(0, 2, size=(n_events, n_pixels), dtype=bool)
    image_masks[1, :] = False
    peak_times[2, :] = 0

    transforms = {
        "image_scale": 12.5,
        "image_offset": 3.0,
        "peak_time_scale": 2.5,
        "peak_time_offset": 1.0,
    }
    ref_channels = []
    for ch in ALL_CHANNELS:
        tbl = Table()
        tbl.add_column(Column(images.copy(), name="image", dtype=input_dtype))
        tbl.add_column(Column(peak_times.copy(), name="peak_time", dtype=input_dtype))
        tbl.add_column(Column(image_masks.copy(), name="image_mask", dtype=bool))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref_ch = np.stack(
                [get_unmapped_image(row, [ch], transforms)[:, 0] for row in tbl], axis=0
            )
        ref_channels.append(ref_ch)
    ref = np.stack(ref_channels, axis=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = get_unmapped_images_batch(
            images,
            image_masks,
            peak_times,
            ALL_CHANNELS,
            transforms,
            channels_first=True,
        )
    np.testing.assert_allclose(got, ref, atol=1e-6, equal_nan=True)


def test_get_unmapped_images_batch_validation_errors():
    with pytest.raises(ValueError, match="Unsupported channel"):
        get_unmapped_images_batch(
            np.ones((2, 8), dtype=np.float32),
            None,
            None,
            ["unknown_channel"],
        )
    with pytest.raises(ValueError, match="image_masks"):
        get_unmapped_images_batch(
            np.ones((2, 8), dtype=np.float32),
            None,
            None,
            ["cleaned_image"],
        )
    with pytest.raises(ValueError, match="2D"):
        get_unmapped_images_batch(
            np.ones((2, 8, 1), dtype=np.float32),
            None,
            None,
            ["image"],
        )


@pytest.mark.parametrize("output_channels_first", [False, True])
def test_fast_image_mapper_scipy_csr_fallback(monkeypatch, output_channels_first):
    subarray = get_lst1_subarray_description()
    geom = subarray.tel[1].camera.geometry
    mapper = ImageMapper.from_name("BilinearMapper", geometry=geom, subarray=subarray)
    fast_mapper = FastImageMapper(mapper)

    monkeypatch.setattr(fast_lst1, "_map_ncp_to_nchw_csr", None)
    monkeypatch.setattr(fast_lst1, "_map_ncp_to_nhwc_csr", None)

    rng = np.random.default_rng(77)
    raw_npc = rng.normal(size=(4, geom.n_pixels, 2)).astype(np.float32)
    raw_ncp = np.ascontiguousarray(raw_npc.transpose(0, 2, 1))
    ref = mapper.map_image(raw_npc)
    if output_channels_first:
        ref = np.ascontiguousarray(ref.transpose(0, 3, 1, 2))

    got = fast_mapper.map_batch(
        raw_ncp,
        input_channels_first=True,
        output_channels_first=output_channels_first,
    )
    assert got.flags["C_CONTIGUOUS"]
    assert np.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("use_h5fd_core", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_iter_lst1_blocks_reuses_open_handle_without_closing(
    tmp_path, use_h5fd_core, prefetch
):
    h5_path = tmp_path / "open_handle.dl1.h5"
    n_rows, n_pixels = 10, 16
    rng = np.random.default_rng(19)
    event_ids = np.arange(1, n_rows + 1, dtype=np.int64)
    images = rng.normal(size=(n_rows, n_pixels)).astype(np.float32)

    tbl = Table()
    tbl["event_id"] = event_ids
    tbl.add_column(Column(images, name="image", dtype=np.float32, shape=(n_pixels,)))
    table_path = "/dl1/event/telescope/image/LST_LSTCam"
    write_table(tbl, h5_path, table_path, overwrite=True)

    valid_eids = np.array([2, 5, 8, 9], dtype=np.int64)
    rows = np.array([1, 4, 7, 8], dtype=np.int64)

    open_kwargs = (
        {"driver": "H5FD_CORE", "driver_core_backing_store": 0} if use_h5fd_core else {}
    )
    with tables.open_file(h5_path, mode="r", **open_kwargs) as h5_file:
        ref_sp = list(
            iter_lst1_single_pass_blocks(
                h5_path,
                table_path,
                valid_eids,
                ("image",),
                io_chunk_size=2,
                prefetch=prefetch,
            )
        )
        got_sp = list(
            iter_lst1_single_pass_blocks(
                h5_path,
                table_path,
                valid_eids,
                ("image",),
                io_chunk_size=2,
                prefetch=prefetch,
                h5_file=h5_file,
            )
        )
        assert h5_file.isopen
        assert np.array_equal(
            np.concatenate([x[0] for x in got_sp]),
            np.concatenate([x[0] for x in ref_sp]),
        )
        assert np.allclose(
            np.concatenate([x[1]["image"] for x in got_sp]),
            np.concatenate([x[1]["image"] for x in ref_sp]),
        )

        ref_mb = list(
            iter_lst1_macro_blocks(
                h5_path,
                table_path,
                rows,
                ("image",),
                io_chunk_size=2,
                prefetch=prefetch,
            )
        )
        got_mb = list(
            iter_lst1_macro_blocks(
                h5_path,
                table_path,
                rows,
                ("image",),
                io_chunk_size=2,
                prefetch=prefetch,
                h5_file=h5_file,
            )
        )
        assert h5_file.isopen
        assert np.allclose(
            np.concatenate([x[2]["image"] for x in got_mb]),
            np.concatenate([x[2]["image"] for x in ref_mb]),
        )


def test_select_numba_threading_layer_falls_back_to_workqueue(monkeypatch):
    monkeypatch.setitem(sys.modules, "numba.np.ufunc.omppool", None)
    ufunc_mod = sys.modules.get("numba.np.ufunc")
    if ufunc_mod is not None:
        monkeypatch.delattr(ufunc_mod, "omppool", raising=False)
    assert fast_lst1._select_numba_threading_layer() == "workqueue"
