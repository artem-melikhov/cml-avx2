#!/usr/bin/env python3
"""Time fit and evaluate CML and scikit-learn on the same held-out data."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes as ct
import os
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import expit
import sklearn
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import adjusted_rand_score, log_loss
from threadpoolctl import threadpool_info, threadpool_limits

from compare_sklearn import build


SEED = 20261223
TRAIN_ROWS = 8192
TEST_ROWS = 4096
FEATURES = 128
CLUSTERS = 8
REPEATS = 9


class GradientOptions(ct.Structure):
    _fields_ = [("rate", ct.c_double), ("max_iterations", ct.c_size_t),
                ("tolerance", ct.c_double)]


class ClusterOptions(ct.Structure):
    _fields_ = [("clusters", ct.c_size_t), ("max_iterations", ct.c_size_t),
                ("tolerance", ct.c_double), ("seed", ct.c_uint64)]


class LBFGSOptions(ct.Structure):
    _fields_ = [("max_iterations", ct.c_size_t), ("tolerance", ct.c_double)]


class FitInfo(ct.Structure):
    _fields_ = [("iterations", ct.c_size_t), ("reason", ct.c_int)]


def bind(lib, name, args, result=ct.c_int):
    fn = getattr(lib, "cml_" + name)
    fn.argtypes = args
    fn.restype = result
    return fn


def check(status):
    if status != 0:
        raise RuntimeError(f"CML returned status {status}")


def cml_inputs(lib, cleanup, train, targets):
    pointer, size = ct.c_void_p, ct.c_size_t
    handle = ct.POINTER(pointer)
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    matrix = pointer()
    check(bind(lib, "matrix_create", [size, size, handle])(*train.shape, ct.byref(matrix)))
    cleanup.callback(bind(lib, "matrix_destroy", [handle], None), ct.byref(matrix))
    check(bind(lib, "matrix_copy_from", [pointer, doubles, size])(matrix, train, train.size))
    vector = pointer()
    if targets is not None:
        check(bind(lib, "vector_create", [size, handle])(targets.size, ct.byref(vector)))
        cleanup.callback(bind(lib, "vector_destroy", [handle], None), ct.byref(vector))
        check(bind(lib, "vector_copy_from", [pointer, doubles, size])(vector, targets, targets.size))
    return matrix, vector


@contextmanager
def fitted_cml_model(lib, name, train, targets, options, backend):
    fit_name = name + "_fit"
    if backend.endswith("-lbfgs"):
        backend = backend.removesuffix("-lbfgs")
        fit_name += "_lbfgs"
        options = LBFGSOptions(options.max_iterations, options.tolerance)
    os.environ["CML_BACKEND"] = backend
    pointer = ct.c_void_p
    handle = ct.POINTER(pointer)
    model = pointer()
    info = FitInfo()
    fit_args = [model, train]
    if name != "kmeans":
        fit_args.append(targets)
    fit_args += [ct.byref(options), ct.byref(info)]
    fit = bind(lib, fit_name,
               [pointer] * (len(fit_args) - 2) + [ct.POINTER(type(options)), ct.POINTER(FitInfo)])

    with ExitStack() as cleanup:
        check(bind(lib, name + "_create", [handle])(ct.byref(model)))
        cleanup.callback(bind(lib, name + "_destroy", [handle], None), ct.byref(model))
        start = perf_counter()
        status = fit(*fit_args)
        elapsed_ms = (perf_counter() - start) * 1000
        check(status)
        yield model, elapsed_ms, info


def cml_regression_parameters(lib, name, model):
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    values = np.empty(FEATURES)
    bias = ct.c_double()
    get_parameters = bind(lib, name + "_get_parameters",
                          [ct.c_void_p, doubles, ct.c_size_t, ct.POINTER(ct.c_double)])
    check(get_parameters(model, values, values.size, ct.byref(bias)))
    return values, bias.value


def cml_centers(lib, model):
    pointer, size = ct.c_void_p, ct.c_size_t
    handle = ct.POINTER(pointer)
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    centers = pointer()
    check(bind(lib, "kmeans_get_centers", [pointer, handle])(model, ct.byref(centers)))
    try:
        values = np.empty((CLUSTERS, FEATURES))
        check(bind(lib, "matrix_copy_to", [pointer, doubles, size])(centers, values, values.size))
        return values
    finally:
        bind(lib, "matrix_destroy", [handle], None)(ct.byref(centers))


def cml_model(lib, name, train, targets, options, backend):
    with fitted_cml_model(lib, name, train, targets, options, backend) as (model, elapsed_ms, info):
        if name == "kmeans":
            values = cml_centers(lib, model)
        else:
            values = cml_regression_parameters(lib, name, model)
    return elapsed_ms, values, info.iterations, ("converged" if info.reason == 0 else "limit")


def initial_centers(train):
    """Match CML's SplitMix64 and partial Fisher–Yates initialization."""
    state = SEED
    mask = (1 << 64) - 1
    indices = list(range(len(train)))
    for i in range(CLUSTERS):
        bound = len(train) - i
        while True:
            state = (state + 0x9E3779B97F4A7C15) & mask
            value = state
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
            value ^= value >> 31
            if value >= (1 << 64) % bound:
                break
        slot = i + value % bound
        indices[i], indices[slot] = indices[slot], indices[i]
    return train[indices[:CLUSTERS]]


def datasets():
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((TRAIN_ROWS + TEST_ROWS, FEATURES))
    weights = rng.standard_normal(FEATURES) / np.sqrt(FEATURES)
    signal = x @ weights + 0.25
    y = signal + rng.normal(0, 0.5, len(x))
    classes = rng.binomial(1, expit(signal)).astype(np.float64)
    cluster_ids = rng.integers(CLUSTERS, size=len(x))
    centers = rng.standard_normal((CLUSTERS, FEATURES))
    points = 0.75 * x + centers[cluster_ids]
    yield "linear_regression", x, y, LinearRegression, GradientOptions(0.2, 500, 1e-7)
    yield ("logistic_regression", x, classes,
           lambda: LogisticRegression(penalty=None, solver="lbfgs", max_iter=500, tol=1e-7),
           GradientOptions(0.5, 500, 1e-7))
    centers = initial_centers(points[:TRAIN_ROWS])
    yield ("kmeans", points, cluster_ids,
           lambda: KMeans(n_clusters=CLUSTERS, init=centers, n_init=1, algorithm="lloyd",
                          max_iter=100, tol=0),
           ClusterOptions(CLUSTERS, 100, 0, SEED))


def quality(name, values, x, y):
    # Use one evaluator per model for all fitted parameters.
    if name == "kmeans":
        squared = np.sum((x[:, None, :] - values[None, :, :]) ** 2, axis=2)
        labels = squared.argmin(axis=1)
        return squared.min(axis=1).mean(), adjusted_rand_score(y, labels)
    weights, bias = values
    scores = x @ weights + bias
    if name == "linear_regression":
        return np.sqrt(np.mean((scores - y) ** 2)), None
    return log_loss(y, expit(scores), labels=[0, 1]), np.mean((scores >= 0) == y)


def sklearn_fit(factory, name, train, y):
    model = factory()
    start = perf_counter()
    model.fit(train, y)
    elapsed_ms = (perf_counter() - start) * 1000
    values = model.cluster_centers_ if name == "kmeans" else (
        model.coef_.ravel(), np.asarray(model.intercept_).item())
    return elapsed_ms, values, getattr(model, "n_iter_", None)


def compare_logistic_prediction(lib, backends, train, labels, test, options, lbfgs):
    name = "logistic_regression"
    with ExitStack() as cleanup:
        matrix, targets = cml_inputs(lib, cleanup, train, labels)
        test_matrix, _ = cml_inputs(lib, cleanup, test, None)
        fitted_with = backends[-1] + ("-lbfgs" if lbfgs else "")
        model, _, _ = cleanup.enter_context(
            fitted_cml_model(lib, name, matrix, targets, options, fitted_with))

        reference = LogisticRegression()
        weights, bias = cml_regression_parameters(lib, name, model)
        reference.coef_ = weights.reshape(1, -1)
        reference.intercept_ = np.array([bias])
        reference.classes_ = np.array([0, 1])
        reference.n_features_in_ = weights.size

        doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        predict = bind(lib, name + "_predict_proba",
                       [ct.c_void_p, ct.c_void_p, doubles, ct.c_size_t])
        result = np.empty(len(test))

        def cml():
            return predict(model, test_matrix, result, result.size)

        def sklearn_proba():
            return reference.predict_proba(test)

        expected = sklearn_proba()[:, 1]
        for mode in backends:
            os.environ["CML_BACKEND"] = mode
            check(cml())
            np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)
        print("Class-1 probabilities match (rtol=atol=1e-10)")

        calls = {mode: cml for mode in backends}
        calls["sklearn"] = sklearn_proba
        order = list(calls)
        timings = {mode: [] for mode in order}
        for repeat in range(REPEATS):
            offset = repeat % len(order)
            for mode in order[offset:] + order[:offset]:
                if mode != "sklearn":
                    os.environ["CML_BACKEND"] = mode
                predict_proba = calls[mode]
                predict_proba()
                start = perf_counter()
                for _ in range(64):
                    output = predict_proba()
                timings[mode].append((perf_counter() - start) * 1000 / 64)
                if mode != "sklearn":
                    check(output)
        print("operation,backend,median_ms,min_ms,max_ms")
        for mode, times in timings.items():
            print(f"predict_proba,{mode},{median(times):.6f},{min(times):.6f},{max(times):.6f}")


def compare_kmeans_prediction(lib, backends, x, factory, options):
    train, test = x[:TRAIN_ROWS], x[TRAIN_ROWS:]
    with ExitStack() as cleanup:
        matrix, _ = cml_inputs(lib, cleanup, train, None)
        test_matrix, _ = cml_inputs(lib, cleanup, test, None)
        model, _, _ = cleanup.enter_context(
            fitted_cml_model(lib, "kmeans", matrix, None, options, backends[-1]))
        # Initialize sklearn's fitted-model metadata, then use CML's exact centers.
        reference = factory().fit(train)
        reference.cluster_centers_ = cml_centers(lib, model)
        labels = np.empty(len(test), dtype=np.uintp)
        size = ct.c_size_t
        indices = np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS")
        predict = bind(lib, "kmeans_predict", [ct.c_void_p, ct.c_void_p, indices, size])

        def cml():
            return predict(model, test_matrix, labels, labels.size)

        def sklearn_predict():
            return reference.predict(test)

        expected = sklearn_predict()
        for mode in backends:
            os.environ["CML_BACKEND"] = mode
            check(cml())
            np.testing.assert_array_equal(labels, expected)
        print(f"Identical cluster assignments: {len(test)}/{len(test)} per CML backend")

        calls = {mode: cml for mode in backends}
        calls["sklearn"] = sklearn_predict
        order = list(calls)
        timings = {mode: [] for mode in order}
        for repeat in range(REPEATS):
            offset = repeat % len(order)
            for mode in order[offset:] + order[:offset]:
                if mode != "sklearn":
                    os.environ["CML_BACKEND"] = mode
                predict_labels = calls[mode]
                predict_labels()
                start = perf_counter()
                for _ in range(64):
                    output = predict_labels()
                timings[mode].append((perf_counter() - start) * 1000 / 64)
                if mode != "sklearn":
                    check(output)
                    np.testing.assert_array_equal(labels, expected)
                else:
                    np.testing.assert_array_equal(output, expected)

        print("operation,backend,median_ms,min_ms,max_ms")
        for mode, times in timings.items():
            print(f"kmeans_predict,{mode},{median(times):.6f},{min(times):.6f},{max(times):.6f}")


def compare(lib, backends, lbfgs=False, logistic_only=False, kmeans_predict_only=False):
    if "avx2" in backends and not bind(lib, "get_avx2_kernels", [], ct.c_void_p)():
        raise RuntimeError("The build, CPU and OS must support AVX2")

    if kmeans_predict_only:
        _, x, _, factory, options = next(data for data in datasets() if data[0] == "kmeans")
        compare_kmeans_prediction(lib, backends, x, factory, options)
        return

    print("model,backend,median_ms,min_ms,max_ms,quality,secondary,iterations,stop")
    for name, x, y, factory, options in datasets():
        if logistic_only and name != "logistic_regression":
            continue
        modes = list(backends)
        if lbfgs and name == "logistic_regression":
            modes += [mode + "-lbfgs" for mode in backends]
        modes.append("sklearn")
        train, test = x[:TRAIN_ROWS], x[TRAIN_ROWS:]
        labels = None if name == "kmeans" else y[:TRAIN_ROWS]
        with ExitStack() as cleanup:
            matrix, targets = cml_inputs(lib, cleanup, train, labels)
            timings = {mode: [] for mode in modes}
            scores = {}
            for repeat in range(REPEATS + 1):
                offset = repeat % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    if mode == "sklearn":
                        ms, values, iterations = sklearn_fit(factory, name, train, labels)
                        stop = ""
                    else:
                        ms, values, iterations, stop = cml_model(lib, name, matrix, targets, options, mode)
                    if repeat:
                        timings[mode].append(ms)
                    if repeat == 1:
                        scores[mode] = quality(name, values, test, y[TRAIN_ROWS:])
                    if repeat != REPEATS:
                        continue
                    primary, secondary = quality(name, values, test, y[TRAIN_ROWS:])
                    np.testing.assert_allclose(
                        [value for value in (primary, secondary) if value is not None],
                        [value for value in scores[mode] if value is not None],
                        rtol=1e-9, atol=1e-10)
                    second = "" if secondary is None else f"{secondary:.8f}"
                    count = "" if iterations is None else int(np.asarray(iterations).item())
                    times = timings[mode]
                    print(f"{name},{mode},{median(times):.6f},{min(times):.6f},{max(times):.6f},"
                          f"{primary:.8f},{second},{count},{stop}", flush=True)
        if logistic_only:
            compare_logistic_prediction(lib, backends, train, labels, test, options, lbfgs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scalar-only", action="store_true", help="Smoke test without AVX2")
    parser.add_argument("--lbfgs", action="store_true", help="Also time CML logistic regression with L-BFGS")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--logistic-only", action="store_true",
                           help="Measure only logistic regression, including predict_proba")
    selection.add_argument("--kmeans-predict-only", action="store_true",
                           help="Only measure K-means prediction with shared centers")
    args = parser.parse_args()
    if platform.system() == "Linux":
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        print("Pinned CPU:", cpu)
    print("NumPy:", np.__version__, "scikit-learn:", sklearn.__version__)
    modes = ["scalar"] if args.scalar_only else ["scalar", "avx2"]
    with TemporaryDirectory() as work, threadpool_limits(limits=1):
        print("Thread pools:", [(p["internal_api"], p["num_threads"]) for p in threadpool_info()])
        compare(build(args.source, work), modes, args.lbfgs, args.logistic_only,
                args.kmeans_predict_only)


if __name__ == "__main__":
    main()
