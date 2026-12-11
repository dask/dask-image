#!/usr/bin/env python
# -*- coding: utf-8 -*-
import contextlib
import numbers
import pathlib

import pytest

import numpy as np
import tifffile

import dask.array as da
import dask_image.imread


@pytest.mark.parametrize(
    "err_type, nframes",
    [
        (ValueError, 1.0),
        (ValueError, 0),
        (ValueError, -2),
    ]
)
def test_errs_imread(err_type, nframes):
    with pytest.raises(err_type):
        dask_image.imread.imread("test.tiff", nframes=nframes)


@pytest.mark.parametrize(
    "seed",
    [
        0,
        1,
    ]
)
@pytest.mark.parametrize(
    "nframes, shape",
    [
        (1, (1, 4, 3)),
        (-1, (1, 4, 3)),
        (3, (1, 4, 3)),
        (1, (5, 4, 3)),
        (2, (5, 4, 3)),
        (1, (10, 5, 4, 3)),
        (5, (10, 5, 4, 3)),
        (10, (10, 5, 4, 3)),
        (-1, (10, 5, 4, 3)),
    ]
)
@pytest.mark.parametrize(
    "dtype",
    [
        np.int16,
        np.int32,
        np.float32,
    ]
)
@pytest.mark.parametrize(
    "is_pathlib_Path",
    [
        True,
        False,
    ]
)
def test_tiff_imread(tmpdir, seed, nframes, shape, dtype, is_pathlib_Path):  # noqa: E501
    np.random.seed(seed)

    dirpth = tmpdir.mkdir("test_imread")
    dtype = np.dtype(dtype).type

    low, high = 0.0, 1.0
    if isinstance(dtype, numbers.Integral):
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max

    a = np.random.uniform(low=low, high=high, size=shape).astype(dtype)

    photometric = (
        "rgb" if a.ndim == 4 and a.shape[-1] == 3 else "minisblack"
    )
    fn = str(dirpth.join("test.tiff"))
    with tifffile.TiffWriter(fn) as fh:
        for i in range(len(a)):
            fh.write(a[i], contiguous=True, photometric=photometric)

    if is_pathlib_Path:
        fn = pathlib.Path(fn)

    if nframes > shape[0]:
        ctx = pytest.warns(
            RuntimeWarning,
            match="`nframes` larger than number of frames in file.",
        )
    elif nframes != -1 and shape[0] % nframes != 0:
        ctx = pytest.warns(
            RuntimeWarning,
            match="`nframes` does not nicely divide number of frames in file.",
        )
    else:
        ctx = contextlib.nullcontext()

    with ctx:
        d = dask_image.imread.imread(fn, nframes=nframes)

    if nframes == -1:
        nframes = shape[0]

    assert min(nframes, shape[0]) == max(d.chunks[0])

    if shape[0] % nframes == 0:
        assert nframes == d.chunks[0][-1]
    else:
        assert (shape[0] % nframes) == d.chunks[0][-1]

    da.utils.assert_eq(a, d)


@pytest.mark.filterwarnings(
    "ignore:The plugin infrastructure in `skimage\\.io`:"
    "FutureWarning:pims\\.image_sequence"
)
def test_tiff_imread_glob_natural_sort(tmpdir):
    dirpth = tmpdir.mkdir("test_imread")
    tifffile.imwrite(dirpth.join("10.tif"), np.array([10]))
    tifffile.imwrite(dirpth.join("9.tif"), np.array([9]))
    actual = np.array(dask_image.imread.imread(dirpth.join("*.tif")))
    assert np.all(actual == np.array([[9], [10]]))
