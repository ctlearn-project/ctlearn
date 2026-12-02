import argparse
from pathlib import Path

import tables
from ctapipe.io.metadata import read_ctao_metadata, write_product_metadata_hdf5


def overwrite_metadata(file_path: Path) -> None:
    """Migrate product metadata in an HDF5 file to the current CTAO model."""
    product = read_ctao_metadata(file_path)
    with tables.open_file(file_path, mode="r+") as h5_file:
        write_product_metadata_hdf5(
            product=product,
            h5file=h5_file,
            remove_legacy=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate HDF5 product metadata to the current CTAO model."
    )
    parser.add_argument(
        "--file_path",
        type=Path,
        help="HDF5 file whose product metadata should be migrated",
    )
    args = parser.parse_args()

    overwrite_metadata(args.file_path)
    print(f"Migrated product metadata in {args.file_path}")


if __name__ == "__main__":
    main()
