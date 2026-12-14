from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import Generator, Sequence

import av
import numpy as np
import numpy.typing as npt

from py123d.common.utils.dependencies import check_dependencies


def iter_video_jpegs(path: Path, fps: int, frame_ids: Sequence[int]) -> Generator[bytes, None, None]:
    """Yield selected JPEGs from the release's fps-filtered sequence, in frame ID order."""
    wanted = iter(frame_ids)
    target = next(wanted, None)
    if target is None:
        return
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # Match the release extractor's fps filter, including its rounding for higher-rate or VFR video.
        graph = av.filter.Graph()
        source = graph.add_buffer(template=stream)
        resample = graph.add("fps", str(fps))
        jpeg_format = graph.add("format", "pix_fmts=yuvj420p|yuvj422p|yuvj444p")
        sink = graph.add("buffersink")
        source.link_to(resample)
        resample.link_to(jpeg_format)
        jpeg_format.link_to(sink)
        graph.configure()
        # Use the release extractor's MJPEG quantizer (-q:v 2). Keeping YUV through
        # encoding also avoids the color and rounding changes of an RGB round trip.
        encoder = av.CodecContext.create("mjpeg", "w")
        encoder.width, encoder.height = stream.width, stream.height
        encoder.time_base = Fraction(1, fps)
        encoder.qmin = encoder.qmax = 2
        frame_id = 0
        for decoded in chain(container.decode(stream), [None]):
            source.push(decoded)
            while True:
                try:
                    sampled = sink.pull()
                except (av.error.BlockingIOError, av.error.EOFError):
                    break
                if frame_id == target:
                    if not encoder.is_open:
                        encoder.pix_fmt = sampled.format.name
                    yield bytes(encoder.encode(sampled)[0])
                    target = next(wanted, None)
                    if target is None:
                        return
                frame_id += 1
    raise ValueError(f"{path} ended before ROADWork4D frame {target}")


def load_depth_point_cloud(
    path: Path, frame_id: int, normalized_intrinsics: Sequence[float]
) -> tuple[npt.NDArray[np.float32], dict[str, np.ndarray]]:
    """Back-project valid metric camera Z into camera-centred ISO axes (forward, left, up)."""
    check_dependencies(["h5py", "hdf5plugin"], optional_name="roadwork4d")
    import h5py

    with h5py.File(path, "r") as depth_file:
        depth = depth_file["depths"][frame_id]
        continuity = depth_file["continuity"][frame_id].astype(bool)

    height, width = depth.shape
    fx, fy, cx, cy = np.asarray(normalized_intrinsics) * [width, height, width, height]
    row, col = np.nonzero(continuity & np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    return np.column_stack((z, (cx - col) * z / fx, (cy - row) * z / fy)).astype(np.float32), {}
