import json

import av
import cv2
import numpy as np
import pytest

from py123d.common.io.lidar.path_lidar_io import load_point_cloud_data_from_path
from py123d.parser.roadwork4d.roadwork4d_parser import ROADWork4DLogParser, ROADWork4DParser
from py123d.parser.roadwork4d.roadwork4d_sensor_io import iter_video_jpegs


class TestROADWork4DParser:
    def test_depth_reference_uses_frame_index_scaled_intrinsics_and_continuity(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        pytest.importorskip("hdf5plugin")
        path = tmp_path / "depth.h5"
        with h5py.File(path, "w") as f:
            f["depths"] = [[[1, 1, 1], [1, 1, 1]], [[4, np.nan, 2], [-1, 3, 6]]]
            f["continuity"] = [[[True] * 3] * 2, [[True, True, False], [True, False, True]]]

        points, features = load_point_cloud_data_from_path(
            path.name,
            dataset="roadwork4d",
            sensor_root=tmp_path,
            load_kwargs={"frame_id": 1, "normalized_intrinsics": [2 / 3, 1 / 2, 1 / 3, 1 / 2]},
        )
        np.testing.assert_allclose(points, [[4, 2, 4], [6, -3, 0]])
        assert points.dtype == np.float32
        assert features == {}

    def test_official_holdout_and_filter_on_partial_mount(self, tmp_path):
        train = "boston_042e1caf93114d3286c11ba14ddaa759_000000_23610_snippet"
        held_out = "san_antonio_28a99fd7eb69491ca0da4aca5a626480_000001_13830_snippet"
        e2e_only = "denver_14ab4d49b2b14f53830c34bf3290c92f_000000_16740_snippet"
        for name in (train, held_out, e2e_only):
            core = tmp_path / "core" / name
            core.mkdir(parents=True)
            (core / "manifest.json").write_text("{}")
        (tmp_path / "core" / train / "lanes.json").write_text("{}")
        filters = tmp_path / "scenario_filters"
        filters.mkdir()
        (filters / "subset.yaml").write_text(f"scenario_tokens: [{held_out}, unmounted_snippet]")

        parser = ROADWork4DParser(str(tmp_path))
        assert [(p.name, p.split) for p in parser.get_log_parsers()] == [
            (train, "roadwork4d_cl_train"),
            (e2e_only, "roadwork4d_e2e_only_train"),
            (held_out, "roadwork4d_eval"),
        ]
        assert [p.name for p in parser.get_map_parsers()] == [train]
        assert [p.get_log_metadata().map_metadata is not None for p in parser.get_log_parsers()] == [True, False, False]
        for splits, expected in [
            (["roadwork4d_e2e_train"], [train, e2e_only]),
            (["roadwork4d_cl"], [train, held_out]),
            (["roadwork4d_e2e_only_train"], [e2e_only]),
            (["roadwork4d_cl_train"], [train]),
            (["roadwork4d_eval"], [held_out]),
            (["roadwork4d_e2e", "roadwork4d_cl"], [train, e2e_only, held_out]),
        ]:
            selected = ROADWork4DParser(str(tmp_path), splits=splits)
            assert [log.name for log in selected.get_log_parsers()] == expected
        city_subset = ROADWork4DParser(str(tmp_path), scenario_filter="roadwork4d_train_3city")
        assert [log.name for log in city_subset.get_log_parsers()] == [train]
        selected = ROADWork4DParser(str(tmp_path), scenario_filter="subset", include_map=False)
        assert [p.get_log_metadata().location for p in selected.get_log_parsers()] == ["San Antonio"]
        assert selected.get_map_parsers() == []
        with pytest.raises(ValueError, match="outside selected"):
            ROADWork4DParser(str(tmp_path), splits=["roadwork4d_cl_train"], snippet_names=[held_out])

    def test_camera_relative_box_pose_on_sloped_road(self, tmp_path):
        """ENU height-above-road and geodetic up differ on a grade."""
        name = "boston_" + "a" * 32 + "_000000_00000_snippet"
        core = tmp_path / "core" / name
        core.mkdir(parents=True)
        intrinsics = dict(fx=900, fy=900, cx=600, cy=400)
        manifest = {
            "source_fps": 5,
            "duration_s": 20.2,
            "n_frames": 101,
            "image": {"width": 1200, "height": 800},
            "cameras": {
                "pinhole": {"intrinsics": intrinsics},
                "simple_radial": {"intrinsics": {**intrinsics, "k1": 0.27}},
            },
            "ground_plane_ecef": [1, 0, 0, -6378137],
            "projection_origin": {"lat": 0, "lon": 0},
            "ego_vehicle": dict(
                length_m=4.7,
                width_m=1.8,
                height_m=1.4,
                wheelbase_m=2.7,
                camera_height_m=1.5,
                front_bumper_offset_m=2.3,
                rear_bumper_offset_m=2.4,
            ),
            "categories": [{"id": 2, "name": "cone", "kind": "static"}],
        }
        (core / "manifest.json").write_text(json.dumps(manifest))
        frames = []
        for i in range(manifest["n_frames"]):
            frames.append(
                {
                    "frame_id": i,
                    "timestamp_s": i * 0.2,
                    "image_name": f"seq_{i + 1:06}.jpg",
                    "pose_ecef": {"translation": [6378139 + i, 10 * i, 0], "rotation_wxyz": [1, 0, 0, 0]},
                    "pose_enu_vehicle": {"translation": [10 * i, 0, 1.5], "rotation_wxyz": [1, 0, 0, 0]},
                    "annotations": [
                        {
                            "instance_id": 3,
                            "translation_ecef": [6378142, 20, 4],
                            "rotation_wxyz": [0, 0, 1, 0],
                            "translation_enu": [20, 4, 0.3],
                            "yaw_enu": 0,
                            "size_lwh": [1, 2, 3],
                            "confidence": 0.8,
                        }
                    ],
                }
            )
        (core / "frames.json").write_text(json.dumps({"frames": frames}))
        (core / "tracks.json").write_text(json.dumps({"instances": {"3": {"category": "cone", "kind": "static"}}}))
        parser = ROADWork4DLogParser(tmp_path, name, "roadwork4d_train", False, False, False)
        rollout = list(parser.iter_modalities_sync())
        assert len(rollout) == 75
        for frame, parsed in zip(frames[25:100], rollout):
            assert parsed.timestamp.time_us == round(frame["timestamp_s"] * 1e6)
            ego, boxes = parsed.modalities
            # Camera RDF -> ISO (FLU): optical forward = vehicle x, right = -y, down = -z.
            camera_to_iso = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
            camera_to_world = ego.imu_se3.transformation_matrix.copy()
            camera_to_world[:3, :3] = camera_to_world[:3, :3] @ camera_to_iso
            actual = np.linalg.inv(camera_to_world) @ boxes[0].center_se3.transformation_matrix
            np.testing.assert_allclose(
                actual[:3, 3], [6378142, 20, 4] - np.array(frame["pose_ecef"]["translation"]), atol=1e-8
            )
            np.testing.assert_allclose(actual[:3, :3], np.diag([-1, 1, -1]), atol=1e-8)
            assert boxes[0].attributes.track_token == f"{name}/3"

    def test_mp4_sampling_matches_release_frame_ids(self, tmp_path):
        path = tmp_path / "snippet.mp4"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.width = stream.height = 32
            for i in range(30):
                rgb = np.full((32, 32, 3), 8 * i, dtype=np.uint8)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            container.mux(stream.encode())

        with av.open(str(path)) as container:
            decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        # At 30 Hz, the release's fps=5 filter picks source frames 2, 8, 14, 20 and 26.
        sampled = list(iter_video_jpegs(path, 5, [0, 2, 4]))
        images = [cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) for jpeg in sampled]
        np.testing.assert_allclose(images, [decoded[2], decoded[14], decoded[26]], atol=2)
        with pytest.raises(ValueError, match="ended before ROADWork4D frame 5"):
            list(iter_video_jpegs(path, 5, [5]))
