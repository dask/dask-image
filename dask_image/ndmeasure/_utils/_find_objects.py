import numpy as np
from scipy import ndimage
from dask.delayed import Delayed
import dask.config as dask_config


def _array_chunk_location(block_id, chunks):
    """Pixel coordinate of top left corner of the array chunk."""
    array_location = []
    for idx, chunk in zip(block_id, chunks):
        array_location.append(sum(chunk[:idx]))
    return tuple(array_location)


def _find_bounding_boxes(x, array_location):
    """Return bounding boxes indexed by the actual labels in this chunk."""
    import pandas as pd

    columns = list(range(x.ndim))
    if (isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
            and x.ndim and x.size and x.dtype.kind in "iu"):
        largest = int(x.max())
        word = np.dtype(np.intp).itemsize

        # SciPy visits every pixel once, but reserves space for every label
        # up to max_label. Keep its native bounds table smaller than x.
        if (0 < largest <= x.nbytes // (word * (2 * x.ndim + 1))
                and (x.dtype.kind == "u" or x.min() >= 0)):
            boxes = ndimage.find_objects(x, max_label=largest)
            bounds = {
                x.dtype.type(i): tuple(
                    slice(s.start + offset, s.stop + offset)
                    for s, offset in zip(box, array_location)
                )
                for i, box in enumerate(boxes, 1) if box is not None
            }
            return pd.DataFrame.from_dict(bounds, orient="index",
                                          columns=columns)

        # For sparse chunks with large or negative labels, group only the
        # foreground coordinates instead of allocating a table up to max.
        count = np.count_nonzero(x)
        if count == 0:
            return pd.DataFrame.from_dict({}, orient="index", columns=columns)
        if count <= x.nbytes // (word * (x.ndim + 4) + 2 * x.itemsize):
            coords = np.nonzero(x)
            values = x[coords]
            order = np.argsort(values)
            values = values[order]
            starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
            labels = values[starts].astype(x.dtype.type, copy=False)
            bounds = {}
            for i, (axis, offset) in enumerate(zip(coords, array_location)):
                axis = axis[order]
                lo = np.minimum.reduceat(axis, starts) + offset
                hi = np.maximum.reduceat(axis, starts) + offset + 1
                bounds[i] = list(map(slice, lo, hi))
            return pd.DataFrame(bounds, index=labels)

    unique_vals = np.unique(x)
    unique_vals = unique_vals[unique_vals != 0]
    result = {}
    for val in unique_vals:
        positions = np.where(x == val)
        slices = tuple(
            slice(
                np.min(pos) + array_location[i],
                np.max(pos) + 1 + array_location[i]
            )
            for i, pos in enumerate(positions)
        )
        result[val] = slices
    return pd.DataFrame.from_dict(result, orient='index', columns=columns)


def _combine_slices(slices):
    "Return the union of all slices."
    if len(slices) == 1:
        return slices[0]
    else:
        start = min([sl.start for sl in slices])
        stop = max([sl.stop for sl in slices])
        return slice(start, stop)


def _merge_bounding_boxes(x, ndim):
    "Merge the bounding boxes describing objects over multiple image chunks."
    import pandas as pd

    x = x.dropna()
    data = {}
    # For each dimension in the array,
    # pick out the slice values belonging to that dimension
    # and combine the slices
    # (i.e. find the union; the slice expanded to all input slices).
    for i in range(ndim):
        # Array dimensions are labelled by a number followed by an underscroe
        # i.e. column labels are: 0_x, 1_x, 2_x, ... 0_y, 1_y, 2_y, ...
        # (x and y represent the pair of chunks label slices are merged from)
        slices = [x[ii] for ii in x.index if str(ii).startswith(str(i))]
        combined_slices = _combine_slices(slices)
        data[i] = combined_slices
    result = pd.Series(data=data, index=[i for i in range(ndim)], name=x.name)
    return result


def _find_objects(ndim, df1, df2):
    """Main utility function for find_objects."""
    import pandas as pd
    import dask.dataframe as dd

    meta = dd.utils.make_meta([(i, object) for i in range(ndim)])
    if isinstance(df1, Delayed):
        with dask_config.set({'dataframe.convert-string': False}):
            df1 = dd.from_delayed(df1, meta=meta)
    if isinstance(df2, Delayed):
        with dask_config.set({'dataframe.convert-string': False}):
            df2 = dd.from_delayed(df2, meta=meta)

    if len(df1) > 0 and len(df2) > 0:
        ddf = dd.merge(
            df1, df2,
            how="outer", left_index=True, right_index=True)
    elif len(df1) > 0:
        ddf = df1
    elif len(df2) > 0:
        ddf = df2
    else:
        ddf = pd.DataFrame()

    result = ddf.apply(_merge_bounding_boxes, ndim=ndim, axis=1, meta=meta)
    return result
