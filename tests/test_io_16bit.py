"""Tests for 16-bit grayscale image and multi-frame DICOM cine I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

from src.io_16bit import load_dicom_16bit, load_image_16bit, save_image_16bit


def test_16bit_png_roundtrip(tmp_path: Path) -> None:
    img = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    out_path = tmp_path / "test_16bit.png"
    save_image_16bit(img, out_path)

    loaded = load_image_16bit(out_path)
    assert loaded.bit_depth == 16
    assert loaded.num_frames == 1
    assert not loaded.is_cine
    assert loaded.single_frame.dtype == np.uint16
    assert np.array_equal(loaded.single_frame, img)


def test_multiframe_dicom_cine_load(tmp_path: Path) -> None:
    frames = np.stack(
        [
            np.full((64, 64), 1000, dtype=np.uint16),
            np.full((64, 64), 2000, dtype=np.uint16),
            np.full((64, 64), 3000, dtype=np.uint16),
        ],
        axis=0,
    )

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "XA"
    ds.Rows = 64
    ds.Columns = 64
    ds.NumberOfFrames = 3
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RecommendedDisplayFrameRate = 30
    ds.PixelData = frames.tobytes()

    dcm_path = tmp_path / "cine.dcm"
    ds.save_as(str(dcm_path), write_like_original=False)

    loaded = load_dicom_16bit(dcm_path)
    assert loaded.is_cine
    assert loaded.num_frames == 3
    assert loaded.fps == 30.0
    assert loaded.frames.dtype == np.uint16
    assert loaded.frames.shape == (3, 64, 64)
    assert int(loaded.frames[0, 0, 0]) == 1000
    assert int(loaded.frames[2, 0, 0]) == 3000
