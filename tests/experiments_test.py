import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "benchmarks/run_experiments.py"
spec = importlib.util.spec_from_file_location("experiments", MODULE)
experiments = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiments)


class ExperimentValidationTest(unittest.TestCase):
    def model_rows(self, variants=("scalar", "avx2")):
        return [dict(size=size, model=model, operation=operation, round=1,
                     variant=variant, checksum="42", median_ms="2" if variant == "scalar" else "1")
                for size, model, operation in sorted(experiments.MODEL_SCENARIOS)
                for variant in variants]

    def check(self, rows, variants=("scalar", "avx2")):
        return experiments.check_rows(rows, ("size", "model", "operation"), variants,
                                      experiments.MODEL_SCENARIOS, 1)

    def test_complete_comparison(self):
        groups, checks = self.check(self.model_rows())
        summary = experiments.summarize(groups, ("size", "model", "operation"),
                                        ("scalar", "avx2"), "median_ms")
        self.assertEqual(len(checks), 12)
        self.assertTrue(all(row["speedup_median"] == 2 for row in summary))

    def test_missing_scenario_in_all_backends_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.check(self.model_rows()[2:])

    def test_missing_one_backend_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.check(self.model_rows()[1:])

    def test_empty_scalar_experiment_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.check([], ("scalar",))

    def test_duplicate_result_is_an_error(self):
        rows = self.model_rows()
        with self.assertRaises(RuntimeError):
            self.check(rows + [rows[0]])

    def test_invalid_times_are_rejected_for_each_backend(self):
        for index in (0, 1):
            for value in ("nan", "inf", "-1", "0"):
                with self.subTest(index=index, value=value):
                    rows = self.model_rows()
                    rows[index]["median_ms"] = value
                    with self.assertRaises(RuntimeError):
                        self.check(rows)
                    group = {row["variant"]: row for row in rows[:2]}
                    with self.assertRaises(RuntimeError):
                        experiments.summarize({("small", "linear", "fit", 1): group},
                                              ("size", "model", "operation"),
                                              ("scalar", "avx2"), "median_ms")

    def test_checksum_and_iteration_mismatch_are_errors(self):
        for field, scalar, avx2 in (("checksum", "42", "43"), ("fit_updates", "24", "23")):
            rows = self.model_rows()
            rows[0][field], rows[1][field] = scalar, avx2
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                self.check(rows)

    def test_csv_row_count_and_json_finiteness(self):
        for text in ("kernel,count\n", "kernel,count\naxpy,16\naxpy,16\n"):
            with self.assertRaises(RuntimeError):
                experiments.read_csv(text, 3)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                experiments.write_json(Path(directory) / "invalid.json", {"speedup": float("nan")})


if __name__ == "__main__":
    unittest.main()
