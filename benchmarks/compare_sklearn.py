#!/usr/bin/env python3
"""Compare linear regression prediction through the public CML and sklearn APIs."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_info, threadpool_limits


def build(source, work):
    flags = "-O3 -DNDEBUG -ffp-contract=off"
    if platform.machine() == "x86_64":
        flags += " -march=x86-64"
    subprocess.run(["cmake", "-S", source, "-B", work,
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
                    "-DBUILD_TESTING=OFF", f"-DCMAKE_C_FLAGS_RELEASE={flags}"],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", work, "-j", "2"],
                   check=True, stdout=subprocess.DEVNULL)
    archive = Path(work) / "libcml.a"
    library = Path(work) / "libcml.so"
    if platform.system() == "Darwin":
        link = ["-dynamiclib", "-Wl,-force_load," + str(archive)]
    else:
        link = ["-shared", "-Wl,--whole-archive", archive, "-Wl,--no-whole-archive"]
    subprocess.run(["cc", *link, "-lm", "-o", library], check=True)
    return ct.CDLL(str(library))


def compare(lib, modes):
    pointer = ct.c_void_p
    size = ct.c_size_t
    buffer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    signatures = {
        "matrix_create": ([size, size, ct.POINTER(pointer)], ct.c_int),
        "matrix_copy_from": ([pointer, buffer, size], ct.c_int),
        "matrix_destroy": ([ct.POINTER(pointer)], None),
        "vector_create": ([size, ct.POINTER(pointer)], ct.c_int),
        "vector_copy_from": ([pointer, buffer, size], ct.c_int),
        "vector_destroy": ([ct.POINTER(pointer)], None),
        "linear_regression_create": ([ct.POINTER(pointer)], ct.c_int),
        "linear_regression_fit": ([pointer, pointer, pointer, pointer, pointer], ct.c_int),
        "linear_regression_get_parameters": ([pointer, buffer, size, ct.POINTER(ct.c_double)], ct.c_int),
        "linear_regression_predict": ([pointer, pointer, buffer, size], ct.c_int),
        "linear_regression_destroy": ([ct.POINTER(pointer)], None),
        "get_avx2_kernels": ([], pointer),
    }
    for name, (args, result) in signatures.items():
        fn = getattr(lib, "cml_" + name)
        fn.argtypes = args
        fn.restype = result
    if "avx2" in modes and not lib.cml_get_avx2_kernels():
        raise RuntimeError("The build, CPU and OS must support AVX2")

    def call(name, *args):
        status = getattr(lib, "cml_" + name)(*args)
        if status:
            raise RuntimeError(f"cml_{name} returned {status}")

    rng = np.random.default_rng(20261223)
    training = rng.standard_normal((1024, 128))
    inputs = rng.standard_normal((4096, 128))
    targets = training @ rng.standard_normal(128) + 0.5
    train, test, labels, model = (pointer() for _ in range(4))
    try:
        for matrix, data in ((train, training), (test, inputs)):
            call("matrix_create", *data.shape, ct.byref(matrix))
            call("matrix_copy_from", matrix, data, data.size)
        call("vector_create", targets.size, ct.byref(labels))
        call("vector_copy_from", labels, targets, targets.size)
        os.environ["CML_BACKEND"] = "scalar"
        call("linear_regression_create", ct.byref(model))
        call("linear_regression_fit", model, train, labels, None, None)
        weights = np.empty(128)
        bias = ct.c_double()
        call("linear_regression_get_parameters", model, weights, weights.size, ct.byref(bias))

        reference = LinearRegression()
        reference.coef_ = weights
        reference.intercept_ = bias.value
        reference.n_features_in_ = weights.size
        result = np.empty(inputs.shape[0])

        def cml_predict():
            return lib.cml_linear_regression_predict(model, test, result, result.size)

        def sklearn_predict():
            return reference.predict(inputs)

        expected = sklearn_predict()
        for mode in modes:
            os.environ["CML_BACKEND"] = mode
            call("linear_regression_predict", model, test, result, result.size)
            np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)

        functions = {mode: cml_predict for mode in modes}
        functions["sklearn"] = sklearn_predict
        order = list(functions)
        samples = {mode: [] for mode in order}
        for repeat in range(9):
            offset = repeat % len(order)
            for mode in order[offset:] + order[:offset]:
                os.environ["CML_BACKEND"] = mode if mode != "sklearn" else "scalar"
                predict = functions[mode]
                predict()
                start = perf_counter()
                for _ in range(64):
                    output = predict()
                samples[mode].append((perf_counter() - start) * 1000 / 64)
                if mode != "sklearn" and output != 0:
                    raise RuntimeError(f"CML prediction failed: {output}")

        print("mode,median_ms,min_ms,max_ms")
        for mode, times in samples.items():
            print(f"{mode},{median(times):.6f},{min(times):.6f},{max(times):.6f}")
    finally:
        lib.cml_linear_regression_destroy(ct.byref(model))
        lib.cml_vector_destroy(ct.byref(labels))
        lib.cml_matrix_destroy(ct.byref(test))
        lib.cml_matrix_destroy(ct.byref(train))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scalar-only", action="store_true", help="Smoke test without AVX2")
    args = parser.parse_args()
    if platform.system() == "Linux":
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        print("Pinned CPU:", cpu)
    print("NumPy:", np.__version__, "scikit-learn:", sklearn.__version__)
    modes = ["scalar"] if args.scalar_only else ["scalar", "avx2"]
    with TemporaryDirectory() as work, threadpool_limits(limits=1):
        print("Thread pools:", [(p["internal_api"], p["num_threads"]) for p in threadpool_info()])
        compare(build(args.source, work), modes)


if __name__ == "__main__":
    main()
