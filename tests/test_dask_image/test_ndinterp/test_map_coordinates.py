#!/usr/bin/env python
# -*- coding: utf-8 -*-
from packaging import version

import dask.array as da
import numpy as np
import pytest
import scipy
import scipy.ndimage

import dask_image.ndinterp

# mode lists for the case with prefilter = False
_supported_modes = ['constant', 'nearest']
_unsupported_modes = ['wrap', 'reflect', 'mirror']

# mode lists for the case with prefilter = True
_supported_prefilter_modes = ['constant']
_unsupported_prefilter_modes = _unsupported_modes + ['nearest']

have_scipy16 = version.parse(scipy.__version__) >= version.parse('1.6.0')

# additional modes are present in SciPy >= 1.6.0
if have_scipy16:
    _supported_modes += ['grid-constant']
    _unsupported_modes += ['grid-mirror', 'grid-wrap']
    _unsupported_prefilter_modes += ['grid-constant', 'grid-mirror',
                                     'grid-wrap']


def validate_map_coordinates_general(n=2,
                                     interp_order=1,
                                     interp_mode='constant',
                                     coord_len=12,
                                     coord_chunksize=6,
                                     coord_offset=0.,
                                     im_shape_per_dim=12,
                                     im_chunksize_per_dim=6,
                                     random_seed=0,
                                     prefilter=False,
                                     ):

    if interp_order > 1 and interp_mode == 'nearest' and not have_scipy16:
        # not clear on the underlying cause, but this fails on older SciPy
        pytest.skip("requires SciPy >= 1.6.0")

    # define test input
    np.random.seed(random_seed)
    input = np.random.random([im_shape_per_dim] * n)
    input_da = da.from_array(input, chunks=im_chunksize_per_dim)

    # define test coordinates
    coords = np.random.random((n, coord_len)) * im_shape_per_dim + coord_offset
    coords_da = da.from_array(coords, chunks=(n, coord_chunksize))

    # ndimage result
    mapped_scipy = scipy.ndimage.map_coordinates(
        input,
        coords,
        order=interp_order,
        mode=interp_mode,
        cval=0.0,
        prefilter=prefilter)

    # dask-image results
    for input_array in [input, input_da]:
        for coords_array in [coords, coords_da]:
            mapped_dask = dask_image.ndinterp.map_coordinates(
                input_array,
                coords_array,
                order=interp_order,
                mode=interp_mode,
                cval=0.0,
                prefilter=prefilter)

            mapped_dask_computed = mapped_dask.compute()

            assert np.allclose(mapped_scipy, mapped_dask_computed)


@pytest.mark.parametrize("n",
                         [1, 2, 3, 4])
@pytest.mark.parametrize("random_seed",
                         range(2))
def test_map_coordinates_basic(n,
                               random_seed,
                               ):

    kwargs = dict()
    kwargs['n'] = n
    kwargs['random_seed'] = random_seed

    validate_map_coordinates_general(**kwargs)


@pytest.mark.timeout(3)
def test_map_coordinates_large_input():

    """
    This test assesses whether relatively large
    inputs are processed before timeout.
    """

    # define large test image
    image_da = da.random.random([1000] * 3, chunks=200)

    # define sparse test coordinates
    coords = np.random.random((3, 2)) * 1000

    # dask-image result
    dask_image.ndinterp.map_coordinates(
        image_da,
        coords).compute()


@pytest.mark.parametrize("interp_mode",
                         _supported_modes)
def test_map_coordinates_out_of_bounds(interp_mode):
    """
    This test checks that an error is raised when out-of-bounds
    coordinates are used.
    """

    kwargs = dict()
    kwargs['random_seed'] = 0
    kwargs['interp_mode'] = interp_mode
    kwargs['im_shape_per_dim'] = 10
    kwargs['coord_offset'] = 10  # coordinates will be out of bounds

    validate_map_coordinates_general(**kwargs)


@pytest.mark.cupy
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("interp_order", [0, 1, 3])
def test_map_coordinates_cupy(n, interp_order):
    cupy = pytest.importorskip("cupy", minversion="9.0.0")
    cupyx_ndimage = pytest.importorskip("cupyx.scipy.ndimage")

    rng = np.random.default_rng(0)
    im_shape = [12] * n
    input_np = rng.random(im_shape)
    coords_np = rng.random((n, 10)) * 11.0

    input_cp = cupy.asarray(input_np)
    coords_cp = cupy.asarray(coords_np)
    expected = cupyx_ndimage.map_coordinates(
        input_cp, coords_cp, order=interp_order, mode='constant',
        cval=0.0, prefilter=False
    )

    input_da = da.from_array(input_cp, chunks=6)
    coords_da = da.from_array(coords_cp, chunks=(n, 5))

    for inp in (input_cp, input_da):
        for crd in (coords_cp, coords_da, coords_np):
            res_da = dask_image.ndinterp.map_coordinates(
                inp, crd, order=interp_order, mode='constant',
                cval=0.0, prefilter=False
            )
            assert isinstance(res_da._meta, cupy.ndarray)
            res = res_da.compute()
            assert isinstance(res, cupy.ndarray)
            assert np.allclose(expected.get(), res.get())


def test_map_coordinates_custom_backend_dispatch():
    """Verify dispatched map_coordinates & meta propagation without a GPU."""
    from dask_image.dispatch._dispatch_ndinterp import (
        dispatch_asarray,
        dispatch_map_coordinates,
    )

    class _MockGpuArray:
        """Minimal array mimicking cupy.ndarray (explicit .get())."""

        def __init__(self, data):
            self._data = np.asarray(data)

        @property
        def shape(self):
            return self._data.shape

        @property
        def ndim(self):
            return self._data.ndim

        @property
        def dtype(self):
            return self._data.dtype

        @property
        def size(self):
            return self._data.size

        def get(self):
            return self._data.copy()

        def astype(self, dtype):
            return _MockGpuArray(self._data.astype(dtype))

        def reshape(self, *shape):
            return _MockGpuArray(self._data.reshape(*shape))

        def __getitem__(self, idx):
            if isinstance(idx, _MockGpuArray):
                idx = idx._data
            return _MockGpuArray(self._data[idx])

        def __array__(self, *args, **kwargs):
            raise TypeError(
                "Implicit conversion to a NumPy array is not allowed."
            )

        def __array_function__(self, func, types, args, kwargs):
            if func is np.concatenate:
                seq = args[0]
                axis = kwargs.get("axis", args[1] if len(args) > 1 else 0)
                return _MockGpuArray(
                    np.concatenate([a._data for a in seq], axis=axis)
                )
            return NotImplemented

    dispatched_calls = []

    def _mock_map_coordinates(
        inp, coords, output=None, order=3, mode='constant',
        cval=0.0, prefilter=False
    ):
        assert isinstance(inp, _MockGpuArray)
        assert isinstance(coords, _MockGpuArray)
        dispatched_calls.append(coords.shape)
        res = scipy.ndimage.map_coordinates(
            inp.get(), coords.get(), output=output, order=order,
            mode=mode, cval=cval, prefilter=prefilter
        )
        return _MockGpuArray(res)

    @dispatch_map_coordinates.register(_MockGpuArray)
    def _dispatch_mock_mc(*args, **kwargs):
        return _mock_map_coordinates

    @dispatch_asarray.register(_MockGpuArray)
    def _dispatch_mock_asarray(*args, **kwargs):
        return (
            lambda x: x if isinstance(x, _MockGpuArray) else _MockGpuArray(x)
        )

    try:
        rng = np.random.default_rng(42)
        input_np = rng.random((12, 12))
        coords_np = rng.random((2, 10)) * 11.0
        expected = scipy.ndimage.map_coordinates(
            input_np, coords_np, order=1, mode='constant',
            cval=0.0, prefilter=False
        )

        meta_in = _MockGpuArray(np.empty((0, 0), dtype=input_np.dtype))
        meta_cr = _MockGpuArray(np.empty((0, 0), dtype=coords_np.dtype))
        input_da = da.from_array(input_np, chunks=6).map_blocks(
            _MockGpuArray, meta=meta_in
        )
        coords_da = da.from_array(coords_np, chunks=(2, 5)).map_blocks(
            _MockGpuArray, meta=meta_cr
        )

        res_da = dask_image.ndinterp.map_coordinates(
            input_da, coords_da, order=1, mode='constant',
            cval=0.0, prefilter=False
        )
        assert isinstance(res_da._meta, _MockGpuArray)
        res = res_da.compute()
        assert isinstance(res, _MockGpuArray)
        assert len(dispatched_calls) > 0
        assert np.allclose(expected, res.get())
    finally:
        dispatch_map_coordinates._lookup.pop(_MockGpuArray, None)
        dispatch_asarray._lookup.pop(_MockGpuArray, None)
