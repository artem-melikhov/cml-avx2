#!/usr/bin/env python3
"""Build CML, run CTest, and compare backends on the same datasets."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

SIZES = ("small", "large")
MODELS = ("linear", "logistic", "kmeans")
OPERATIONS = ("fit", "predict")
KERNELS = ("dot", "axpy", "squared_distance")
MODEL_SCENARIOS = set(itertools.product(SIZES, MODELS, OPERATIONS))
KERNEL_SCENARIOS = set(itertools.product(KERNELS, ("16", "129", "4099")))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_csv(text, count):
    rows = list(csv.DictReader(io.StringIO(text)))
    if len(rows) != count:
        raise RuntimeError(f"Expected {count} CSV rows, received {len(rows)}")
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class Experiment:
    def __init__(self, args, output):
        self.args = args
        self.output = output
        self.commands = []
        self.raw = output / "raw"
        self.raw.mkdir()

    def run(self, name, command, backend="scalar", profile=False, allowed=(0,)):
        env = dict(os.environ, CML_BACKEND=backend,
                   CML_BENCH_PROFILE="1" if profile else "0")
        result = subprocess.run([str(x) for x in command], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        log = self.raw / (name + ".log")
        log.write_text(result.stdout + result.stderr)
        self.commands.append({"name": name, "argv": [str(x) for x in command],
                              "backend": backend, "profile": profile,
                              "returncode": result.returncode})
        write_json(self.output / "commands.json", self.commands)
        if result.returncode not in allowed:
            raise RuntimeError(f"{name}: exit {result.returncode}; see {log}")
        return result

    def build(self, source, name, scalar_only=False):
        build = self.output / ("build-" + name)
        flags = "-O3 -DNDEBUG -ffp-contract=off"
        if platform.system() == "Linux" and platform.machine().lower() in ("x86_64", "amd64"):
            flags += " -march=x86-64"
        command = [self.args.cmake, "-S", source, "-B", build,
                   "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON",
                   "-DCML_BUILD_EXAMPLES=ON", "-DCML_BUILD_BENCHMARKS=ON",
                   "-DCML_ENABLE_AVX2=" + ("OFF" if scalar_only else "ON"),
                   "-DCMAKE_C_FLAGS_RELEASE=" + flags]
        self.run("configure-" + name, command + self.args.cmake_arg)
        self.run("build-" + name, [self.args.cmake, "--build", build,
                                  "--config", "Release", "-j", "2"])
        return build

    @staticmethod
    def executable(build, name, subdir="benchmarks"):
        for directory in (build / subdir, build / subdir / "Release"):
            path = directory / name
            if path.is_file():
                return path
        raise RuntimeError(f"Executable not found: {name} in {build}")

    def tests(self, build, name, backend):
        self.run("tests-" + name, [self.args.ctest, "--test-dir", build,
                                   "-C", "Release", "--output-on-failure", "--no-tests=error"], backend)


def check_rows(rows, keys, variants, scenarios, rounds):
    expected = {tuple(scenario) + (round_no,)
                for scenario in scenarios for round_no in range(1, rounds + 1)}
    grouped = {}
    for row in rows:
        if not all(field in row for field in keys + ("round", "variant", "checksum")):
            raise RuntimeError("Incomplete CSV header")
        key = tuple(row[k] for k in keys) + (row["round"],)
        if key not in expected or row["variant"] not in variants:
            raise RuntimeError(f"Unexpected scenario/backend: {key}, {row['variant']}")
        group = grouped.setdefault(key, {})
        if row["variant"] in group:
            raise RuntimeError(f"Duplicate result: {key}, {row['variant']}")
        for timing in ("median_ms", "median_ns_per_call"):
            if timing in row:
                value = float(row[timing])
                if not math.isfinite(value) or value <= 0:
                    raise RuntimeError(f"Invalid time: {key}, {row['variant']}, {value}")
        group[row["variant"]] = row
    if set(grouped) != expected:
        raise RuntimeError(f"Incomplete experiment: {len(grouped)} of {len(expected)} scenarios")
    checks = []
    for key, group in grouped.items():
        if set(group) != set(variants):
            raise RuntimeError(f"Missing backend results for {key}")
        reference = group["scalar"]
        for variant, actual in group.items():
            if not math.isfinite(float(actual["checksum"])):
                raise RuntimeError(f"Nonfinite checksum: {key}, {variant}")
            if variant == "scalar":
                continue
            if not math.isclose(float(reference["checksum"]), float(actual["checksum"]),
                                rel_tol=1e-10, abs_tol=1e-10):
                raise RuntimeError(f"Checksum mismatch: {key}, {variant}")
            fields = ("train_rows", "predict_rows", "features", "clusters", "seed",
                      "max_iterations", "rate", "tolerance", "repeats", "batch",
                      "fit_updates", "fit_stop", "count", "offset_bytes", "calls_per_sample")
            for field in fields:
                if field in reference and reference[field] != actual[field]:
                    raise RuntimeError(f"Metadata mismatch: {key}, {variant}, {field}")
            checks.append({"scenario": key, "variant": variant})
    return grouped, checks


def summarize(grouped, keys, variants, timing):
    ratios = {}
    for key, group in grouped.items():
        reference = float(group["scalar"][timing])
        if not math.isfinite(reference) or reference <= 0:
            raise RuntimeError(f"Invalid scalar time: {key}, {reference}")
        for variant in variants:
            if variant == "scalar":
                continue
            measured = float(group[variant][timing])
            if not math.isfinite(measured) or measured <= 0:
                raise RuntimeError(f"Timer resolution insufficient: {key}, {variant}")
            ratio = reference / measured
            if not math.isfinite(ratio) or ratio <= 0:
                raise RuntimeError(f"Invalid speedup: {key}, {variant}")
            ratios.setdefault((key[:-1], variant), []).append(ratio)
    return [dict(zip(keys, scenario), variant=variant,
                 speedup_median=statistics.median(values),
                 speedup_min=min(values), speedup_max=max(values))
            for (scenario, variant), values in ratios.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="New or empty directory for builds and results")
    parser.add_argument("--baseline-source", type=Path, help="Optional older CML checkout")
    parser.add_argument("--scalar-only", action="store_true", help="Disable ASM; works on macOS arm64")
    parser.add_argument("--quick", action="store_true", help="One short round to check the workflow")
    parser.add_argument("--profiles", action="store_true", help="Also measure whole computation phases")
    parser.add_argument("--cpu", type=int, help="Allowed Linux CPU; defaults to the first allowed CPU")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--ctest", default="ctest")
    parser.add_argument("--cmake-arg", action="append", default=[])
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "CMakeLists.txt").is_file():
        parser.error("--source must contain CMakeLists.txt")
    if args.baseline_source and args.scalar_only:
        parser.error("--baseline-source requires an AVX2 comparison")
    if args.baseline_source and not (args.baseline_source / "CMakeLists.txt").is_file():
        parser.error("--baseline-source must contain CMakeLists.txt")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if args.cpu is not None and (affinity is None or args.cpu not in affinity):
        parser.error("--cpu must be available through Linux sched_getaffinity")
    cpu = args.cpu if args.cpu is not None else (min(affinity) if affinity else None)
    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error("--output must be empty; previous results are never overwritten")
    else:
        (source / "build").mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="comparison-", dir=source / "build"))
    print(f"Results: {output}", flush=True)
    experiment = Experiment(args, output)
    current = experiment.build(source, "current", args.scalar_only)
    variants = {"scalar": (current, "scalar")}
    if not args.scalar_only:
        probe = experiment.run("check-avx2", [experiment.executable(current, "cml_dispatch_test", ""), "avx2"],
                               "avx2", allowed=(0, 77))
        if probe.returncode == 77:
            raise RuntimeError("AVX2 unavailable; use --scalar-only for C measurements")
    if args.baseline_source:
        baseline = experiment.build(args.baseline_source.resolve(), "baseline")
        variants["baseline-avx2"] = (baseline, "avx2")
    if not args.scalar_only:
        variants["avx2"] = (current, "avx2")
    for variant, (build, backend) in variants.items():
        experiment.tests(build, variant, backend)
    cpu_model = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu_model = next((line.split(":", 1)[1].strip()
                          for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")), cpu_model)
    cache = (current / "CMakeCache.txt").read_text().splitlines()
    compiler = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_C_COMPILER:"))
    compiler_version = experiment.run("compiler-version", [compiler, "--version"]).stdout.splitlines()[0]
    write_json(output / "environment.json", {
        "system": platform.platform(), "machine": platform.machine(), "pinned_cpu": cpu,
        "cpu_model": cpu_model, "compiler_version": compiler_version,
        "allowed_cpus": sorted(affinity) if affinity else None,
        "quick": args.quick, "variants": list(variants),
        "cmake_version": experiment.run("cmake-version", [args.cmake, "--version"]).stdout.splitlines()[0],
    })
    trees = [("current", source)]
    if args.baseline_source:
        trees.append(("baseline", args.baseline_source.resolve()))
    for label, tree in trees:
        files = [tree / "CMakeLists.txt"]
        for folder in ("src", "include", "benchmarks", "cmake"):
            files += [p for p in (tree / folder).rglob("*")
                      if p.is_file() and (p.suffix in (".c", ".h", ".S", ".py", ".in")
                                          or p.name == "CMakeLists.txt")]
        write_json(output / ("source-" + label + ".json"),
                   {str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    rounds = 1 if args.quick else 3
    models, kernels, profiles = [], [], []
    try:
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        for round_no in range(1, rounds + 1):
            order = list(variants)
            if round_no == 2:
                order.reverse()
            elif round_no == 3 and len(order) == 3:
                order[0], order[1] = order[1], order[0]
            for size in SIZES:
                for model in MODELS:
                    for operation in OPERATIONS:
                        batch = 1 if args.quick else ((128 if size == "small" else 1)
                            if operation == "fit" else (4096 if size == "small" else 64))
                        for variant in order:
                            build, backend = variants[variant]
                            name = f"r{round_no}-{size}-{model}-{operation}-{variant}"
                            arguments = [size, model, operation, str(1 if args.quick else 9), str(batch)]
                            result = experiment.run(name, [experiment.executable(build, "cml_bench_models")] + arguments, backend)
                            row = read_csv(result.stdout, 1)[0]
                            row.update(round=round_no, variant=variant)
                            models.append(row)
                            if args.profiles:
                                arguments[3] = str(1 if args.quick else 7)
                                result = experiment.run("profile-" + name, [experiment.executable(build, "cml_bench_models_profile")] + arguments, backend, profile=True)
                                row = read_csv(result.stdout, 1)[0]
                                row.update(round=round_no, variant=variant)
                                lines = result.stderr.splitlines()
                                row["total_ns"] = int(lines[0].split(",")[1])
                                for phase in csv.DictReader(io.StringIO("\n".join(lines[1:]))):
                                    row[phase["profile_phase"] + "_ns"] = int(phase["ns"])
                                    row[phase["profile_phase"] + "_pct"] = float(phase["share_pct"])
                                profiles.append(row)
                        print(f"round {round_no}: {size} {model} {operation}", flush=True)
            for kernel in KERNELS:
                for variant in order:
                    build, backend = variants[variant]
                    result = experiment.run(f"kernels-r{round_no}-{kernel}-{variant}",
                        [experiment.executable(build, "cml_bench_kernels"), kernel,
                         str(1 if args.quick else 15)], backend)
                    for row in read_csv(result.stdout, 3):
                        row.update(round=round_no, variant=variant)
                        kernels.append(row)
    finally:
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
    write_csv(output / "models.csv", models)
    write_csv(output / "kernels.csv", kernels)
    write_csv(output / "profiles.csv", profiles)
    model_groups, checks = check_rows(models, ("size", "model", "operation"), variants, MODEL_SCENARIOS, rounds)
    kernel_groups, kernel_checks = check_rows(kernels, ("kernel", "count"), variants, KERNEL_SCENARIOS, rounds)
    checks += kernel_checks
    if profiles:
        _, profile_checks = check_rows(profiles, ("size", "model", "operation"), variants, MODEL_SCENARIOS, rounds)
        checks += profile_checks
    write_json(output / "checksums.json", checks)
    write_json(output / "summary.json", {
        "quick": args.quick, "rounds": rounds, "checksum_comparisons": len(checks),
        "models": summarize(model_groups, ("size", "model", "operation"), variants, "median_ms"),
        "kernels": summarize(kernel_groups, ("kernel", "count"), variants, "median_ns_per_call"),
    })
    print(f"Complete: {len(checks)} checksum comparisons passed. Results: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
