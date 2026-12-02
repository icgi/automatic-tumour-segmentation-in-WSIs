from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1].joinpath("process", "src")))

import configurations


class CreateOutputDirectoryTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.conf = configurations.Configurations()
        self.conf.train_mode = False
        self.conf.input_data_path = self.root.joinpath("tile_paths.csv")
        self.conf.restore_path = self.root.joinpath(
            "models", "automatic-tumour-segmentation-in-wsis_primary-model.tar"
        )
        self.conf.output_dir = self.root.joinpath("output")
        self.conf.start_time = "test-run"

    def assert_inference_paths(self, run_dir):
        self.assertEqual(
            self.conf.probability_map_dir,
            run_dir.joinpath("probability_maps_class-255"),
        )
        self.assertEqual(self.conf.debug_dir, run_dir.joinpath("debug"))
        self.assertEqual(self.conf.log_file, run_dir.joinpath("logs", "runlog.txt"))
        self.assertEqual(
            self.conf.config_file, run_dir.joinpath("logs", "config.toml")
        )
        self.assertTrue(self.conf.log_src_dir.is_dir())

    def test_published_checkpoint_with_explicit_run_directory(self):
        self.conf.output_dir = None
        self.conf.run_dir = self.root.joinpath("tile_inference")

        result = configurations.create_output_directory(self.conf)

        self.assertIs(result, self.conf)
        self.assertIsNone(self.conf.restore_step)
        self.assert_inference_paths(self.conf.run_dir)
        self.assertFalse(self.root.joinpath("inference").exists())

    def test_numeric_checkpoint_with_explicit_run_directory(self):
        self.conf.restore_path = self.root.joinpath(
            "models", "state-checkpoint_step-000123.tar"
        )
        self.conf.run_dir = self.root.joinpath("tile_inference")

        configurations.create_output_directory(self.conf)

        self.assertEqual(self.conf.restore_step, 123)
        self.assert_inference_paths(self.conf.run_dir)
        self.assertFalse(self.conf.output_dir.exists())

    def test_published_checkpoint_with_default_run_directory(self):
        expected = self.conf.output_dir.joinpath(
            "tile_paths",
            "results",
            "default",
            "checkpoint_automatic-tumour-segmentation-in-wsis_primary-model",
        )

        configurations.create_output_directory(self.conf)

        self.assertIsNone(self.conf.restore_step)
        self.assert_inference_paths(expected)

    def test_published_checkpoint_without_output_directory(self):
        self.conf.output_dir = None
        expected = self.root.joinpath(
            "inference",
            "tile_paths",
            "results",
            "default",
            "checkpoint_automatic-tumour-segmentation-in-wsis_primary-model",
        )

        configurations.create_output_directory(self.conf)

        self.assert_inference_paths(expected)

    def test_named_checkpoints_have_distinct_default_directories(self):
        configurations.create_output_directory(self.conf)
        primary_directory = self.conf.probability_map_dir
        self.conf.restore_path = self.root.joinpath("models", "secondary-model.tar")

        configurations.create_output_directory(self.conf)

        self.assertNotEqual(self.conf.probability_map_dir, primary_directory)
        self.assertEqual(
            self.conf.probability_map_dir.parent.name, "checkpoint_secondary-model"
        )

    def test_numeric_checkpoint_keeps_default_run_directory(self):
        self.conf.restore_path = self.root.joinpath(
            "models", "state-checkpoint_step-000123.tar"
        )
        expected = self.conf.output_dir.joinpath(
            "tile_paths", "results", "default", "checkpoint_000123"
        )

        configurations.create_output_directory(self.conf)

        self.assertEqual(self.conf.restore_step, 123)
        self.assert_inference_paths(expected)

    def test_training_rejects_nonnumeric_checkpoint(self):
        self.conf.train_mode = True

        with self.assertRaises(ValueError):
            configurations.create_output_directory(self.conf)

    def test_training_resumes_numeric_checkpoint(self):
        self.conf.train_mode = True
        self.conf.restore_path = self.root.joinpath(
            "models", "state-checkpoint_step-000123.tar"
        )

        configurations.create_output_directory(self.conf)

        self.assertEqual(self.conf.restore_step, 123)
        self.assertTrue(self.conf.checkpoint_dir.is_dir())
        self.assertTrue(self.conf.log_src_dir.is_dir())

    def test_training_rejects_exhausted_checkpoint(self):
        self.conf.train_mode = True
        self.conf.restore_path = self.root.joinpath(
            "models", "state-checkpoint_step-000123.tar"
        )
        self.conf.max_steps = 123

        with self.assertRaisesRegex(ValueError, "Max steps"):
            configurations.create_output_directory(self.conf)

    def test_training_from_scratch(self):
        self.conf.train_mode = True
        self.conf.restore_path = None

        configurations.create_output_directory(self.conf)

        self.assertIsNone(self.conf.restore_step)
        self.assertTrue(self.conf.checkpoint_dir.is_dir())
        self.assertTrue(self.conf.log_src_dir.is_dir())


if __name__ == "__main__":
    unittest.main()