import pytest

pd = pytest.importorskip("pandas")
dd = pytest.importorskip("dask.dataframe")

import dask.array as da  # noqa: E402
import numpy as np  # noqa: E402

import dask_image.ndmeasure  # noqa: E402


@pytest.fixture
def label_image():
    """Return small label image for tests.

    dask.array<array, shape=(5, 10), dtype=int64, chunksize=(5, 5), chunktype=numpy.ndarray>

    array([[   0,   0,   0,   0,   0,   0,   0, 333, 333, 333],
            [111, 111,   0,   0,   0,   0,   0, 333, 333, 333],
            [111, 111,   0,   0,   0,   0,   0,   0,   0,   0],
            [  0,   0,   0, 222, 222, 222, 222, 222, 222,   0],
            [  0,   0,   0,   0,   0,   0,   0,   0,   0,   0]])

    """  # noqa: E501
    label_image = np.zeros((5, 10)).astype(int)
    label_image[1:3, 0:2] = 111
    label_image[3, 3:-2] = 222
    label_image[0:2, -3:] = 333
    label_image = da.from_array(label_image, chunks=(5, 5))
    return label_image


@pytest.fixture
def label_image_with_empty_chunk():
    """Return small label image with an empty chunk for tests.

    dask.array<array, shape=(6, 6), dtype=int64, chunksize=(3, 3), chunktype=numpy.ndarray>

    array([[   0,   0,   0,   0,   0,   0],
            [111, 111,   0,   0,   0,   0],
            [111, 111,   0,   0,   0,   0],
            [  0,   0,   0,   0,   0,   0],
            [  0,   0,   0, 222, 222, 222],
            [  0,   0,   0,   0,   0,   0]])
    """  # noqa: E501
    label_image = np.zeros((6, 6)).astype(int)
    label_image[1:3, 0:2] = 111
    label_image[4, 3:] = 222
    label_image = da.from_array(label_image, chunks=(3, 3))
    return label_image


def test_find_objects_err(label_image):
    label_image = label_image.astype(float)
    with pytest.raises(ValueError):
        dask_image.ndmeasure.find_objects(label_image)


def test_empty_chunk():
    test_labels = da.zeros((10, 10), dtype='int', chunks=(3, 3))
    test_labels[0, 0] = 1
    computed_result = dask_image.ndmeasure.find_objects(test_labels).compute()
    expected = pd.DataFrame.from_dict({0: {1: slice(0, 1)},
                                       1: {1: slice(0, 1)}, })
    assert computed_result.equals(expected)


def test_find_objects(label_image):
    result = dask_image.ndmeasure.find_objects(label_image)
    assert isinstance(result, dd.DataFrame)
    computed_result = result.compute()
    assert isinstance(computed_result, pd.DataFrame)
    expected = pd.DataFrame.from_dict({
        0: {111: slice(1, 3), 222: slice(3, 4), 333: slice(0, 2)},
        1: {111: slice(0, 2), 222: slice(3, 8), 333: slice(7, 10)},
    })
    assert computed_result.equals(expected)


def test_3d_find_objects(label_image):
    label_image = da.stack([label_image, label_image], axis=2)
    result = dask_image.ndmeasure.find_objects(label_image)
    assert isinstance(result, dd.DataFrame)
    computed_result = result.compute()
    assert isinstance(computed_result, pd.DataFrame)
    expected = pd.DataFrame.from_dict({
        0: {111: slice(1, 3), 222: slice(3, 4), 333: slice(0, 2)},
        1: {111: slice(0, 2), 222: slice(3, 8), 333: slice(7, 10)},
        2: {111: slice(0, 2), 222: slice(0, 2), 333: slice(0, 2)},
    })
    assert computed_result.equals(expected)


def test_find_objects_with_empty_chunks(label_image_with_empty_chunk):
    result = dask_image.ndmeasure.find_objects(label_image_with_empty_chunk)
    assert isinstance(result, dd.DataFrame)
    computed_result = result.compute()
    assert isinstance(computed_result, pd.DataFrame)
    expected = pd.DataFrame.from_dict({
        0: {111: slice(1, 3, None), 222: slice(4, 5, None)},
        1: {111: slice(0, 2, None), 222: slice(3, 6, None)},
    })
    assert computed_result.equals(expected)


@pytest.mark.parametrize("dtype, a, b", [
    (np.uint16, 2, 7),
    (np.int64, -3, 7),
    (np.uint64, 2, 2**63 + 7),
])
def test_find_objects_label_range(dtype, a, b):
    image = np.zeros((32, 36), dtype=dtype)
    image[8:20, 10:25] = a
    image[17:27, 14:29] = b
    image = da.from_array(image, chunks=(16, 18))
    bounds = dask_image.ndmeasure.find_objects(image).compute()
    expected = pd.DataFrame({0: [slice(8, 20), slice(17, 27)],
                             1: [slice(10, 25), slice(14, 29)]},
                            index=np.array([a, b], dtype=dtype))
    pd.testing.assert_frame_equal(bounds.sort_index(), expected)


def test_sparse_labels_across_chunks():
    image = np.zeros((20, 32, 48), dtype=np.int64)
    image[1, 2, 3] = image[18, 29, 40] = -(2**58)
    image[0, 31, 39] = image[11, 5, 43] = 2**59 + 1
    labels = da.from_array(image, chunks=(10, 16, 24))
    result = dask_image.ndmeasure.find_objects(labels).compute()
    expected = pd.DataFrame({
        0: [slice(1, 19), slice(0, 12)],
        1: [slice(2, 30), slice(5, 32)],
        2: [slice(3, 41), slice(39, 44)],
    }, index=np.array([-(2**58), 2**59 + 1], dtype=np.int64))
    pd.testing.assert_frame_equal(result.sort_index(), expected)
