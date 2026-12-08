import numpy as np
import pytest

from py123d.common.io.lidar.path_lidar_io import load_point_cloud_data_from_path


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
        pytest.importorskip("reader")
        from py123d.parser.roadwork4d.roadwork4d_parser import ROADWork4DParser

        train = "boston_" + "a" * 32 + "_000000_00000_snippet"
        held_out = "san_antonio_" + "b" * 32 + "_000000_00000_snippet"
        e2e_only = "denver_" + "c" * 32 + "_000000_00000_snippet"
        for name in (train, held_out, e2e_only, "unlisted_snippet"):
            (tmp_path / "core" / name).mkdir(parents=True)
        filters = tmp_path / "scenario_filters"
        filters.mkdir()
        (filters / "roadwork4d_all.yaml").write_text(
            f"scenario_tokens: [{train}, {held_out}, {e2e_only}, unmounted_snippet]"
        )
        (filters / "roadwork4d_clean_train.yaml").write_text(f"scenario_tokens: [{train}]")
        (filters / "roadwork4d_clean_500.yaml").write_text(f"scenario_tokens: [{held_out}]")
        (filters / "subset.yaml").write_text(f"scenario_tokens: [{held_out}, unmounted_snippet]")

        parser = ROADWork4DParser(str(tmp_path))
        assert [(p.name, p.split) for p in parser.get_log_parsers()] == [
            (train, "roadwork4d_cl_train"),
            (e2e_only, "roadwork4d_e2e_only_train"),
            (held_out, "roadwork4d_eval"),
        ]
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
        selected = ROADWork4DParser(str(tmp_path), scenario_filter="subset", include_map=False)
        assert [p.get_log_metadata().location for p in selected.get_log_parsers()] == ["San Antonio"]
        assert selected.get_map_parsers() == []
        with pytest.raises(ValueError, match="outside selected"):
            ROADWork4DParser(str(tmp_path), splits=["roadwork4d_cl_train"], snippet_names=[held_out])

    def test_camera_relative_box_pose_on_sloped_road(self, tmp_path):
        """ENU height-above-road and geodetic up differ on a grade."""
        import json

        reader = pytest.importorskip("reader")
        from py123d.parser.roadwork4d.roadwork4d_parser import ROADWork4DLogParser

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
        snippet = reader.Snippet.load(tmp_path, name)
        parser = ROADWork4DLogParser(tmp_path, name, "roadwork4d_train", False, False, False)
        for frame, parsed in zip(snippet.frames()[25:100], parser.iter_modalities_sync(), strict=True):
            assert parsed.timestamp.time_us == round(frame.timestamp_s * 1e6)
            ego, boxes = parsed.modalities
            # Camera RDF -> ISO (FLU): optical forward = vehicle x, right = -y, down = -z.
            camera_to_iso = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
            camera_to_world = ego.imu_se3.transformation_matrix.copy()
            camera_to_world[:3, :3] = camera_to_world[:3, :3] @ camera_to_iso
            actual = np.linalg.inv(camera_to_world) @ boxes[0].center_se3.transformation_matrix
            np.testing.assert_allclose(actual[:3, 3], [6378142, 20, 4] - frame.pose_ecef[:3, 3], atol=1e-8)
            np.testing.assert_allclose(actual[:3, :3], np.diag([-1, 1, -1]), atol=1e-8)
            assert boxes[0].attributes.track_token == f"{name}/3"
