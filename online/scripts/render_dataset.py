import argparse
import os
import pickle
import struct
import sys
import time
import types
from multiprocessing import get_context
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from utils.render import render_trajectory


SIZE = 64
SUPERSAMPLE = 4
PADDING = 4
STROKE_WIDTH = 1.0


class _Array:
    def __setstate__(self, state):
        self.state = state


class _Dtype:
    def __init__(self, obj, align=False, copy=True):
        self.obj = obj

    def __setstate__(self, state):
        self.state = state

    def __reduce__(self):
        return (
            _Dtype,
            ("u1", False, True),
            (3, "|", None, None, None, -1, -1, 0),
        )


def _numpy_reconstruct(subtype, shape, dtype):
    return subtype()


def _install_numpy_shim():
    numpy_module = types.ModuleType("numpy")
    numpy_module.__path__ = []
    _Array.__module__ = "numpy"
    _Array.__name__ = "ndarray"
    _Array.__qualname__ = "ndarray"
    _Dtype.__module__ = "numpy"
    _Dtype.__name__ = "dtype"
    _Dtype.__qualname__ = "dtype"
    numpy_module.ndarray = _Array
    numpy_module.dtype = _Dtype

    core_module = types.ModuleType("numpy.core")
    core_module.__path__ = []
    multiarray_module = types.ModuleType("numpy.core.multiarray")
    _numpy_reconstruct.__module__ = "numpy.core.multiarray"
    _numpy_reconstruct.__name__ = "_reconstruct"
    _numpy_reconstruct.__qualname__ = "_reconstruct"
    multiarray_module._reconstruct = _numpy_reconstruct
    core_module.multiarray = multiarray_module
    numpy_module.core = core_module

    sys.modules["numpy"] = numpy_module
    sys.modules["numpy.core"] = core_module
    sys.modules["numpy.core.multiarray"] = multiarray_module


_install_numpy_shim()


class _ArrayProxy:
    def __init__(self, shape, data):
        self.shape = shape
        self.data = data

    def __reduce__(self):
        return (
            _numpy_reconstruct,
            (sys.modules["numpy"].ndarray, (0,), b"b"),
            (
                1,
                self.shape,
                sys.modules["numpy"].dtype("u1"),
                False,
                self.data,
            ),
        )


def load_pickle(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def write_pickle(path, value):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("wb") as file:
        pickle.dump(value, file, protocol=4)
    os.replace(temporary, path)


def link_or_copy(source, destination):
    destination = Path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        destination.write_bytes(Path(source).read_bytes())


def prepare_directories(source_root, output_root, limit):
    output_root.mkdir(parents=True, exist_ok=True)
    for filename in (
        "Chinese_content.pkl",
        "character.pkl",
        "component.json",
        "component_map.json",
        "component_to_chars.json",
        "radical_map.json",
        "stroke_map.json",
    ):
        link_or_copy(source_root / filename, output_root / filename)

    for split in ("train", "test"):
        source_traj = source_root / f"{split}_traj"
        output_traj = output_root / f"{split}_traj"
        output_img = output_root / f"{split}_img"
        output_traj.mkdir(parents=True, exist_ok=True)
        output_img.mkdir(parents=True, exist_ok=True)
        paths = sorted(source_traj.glob("*.pkl"), key=lambda p: int(p.stem))
        if limit is not None:
            paths = paths[:limit]
        for path in paths:
            link_or_copy(path, output_traj / path.name)


def render_writer(task):
    source_traj, output_img, filename = task
    started = time.time()
    trajectories = load_pickle(Path(source_traj) / filename)
    rendered = {}
    for character, array in trajectories.items():
        if array.state[1][0] == 0:
            data = bytes([255]) * (SIZE * SIZE)
        else:
            n = array.state[1][0]
            values = struct.unpack(
                "<%df" % (n * 5), array.state[4][: n * 20]
            )
            rows = [
                values[index * 5:(index + 1) * 5]
                for index in range(n)
            ]
            data = render_trajectory(
                rows,
                size=SIZE,
                supersample=SUPERSAMPLE,
                padding=PADDING,
                stroke_width=STROKE_WIDTH,
            )
        rendered[character] = _ArrayProxy((SIZE, SIZE), data)
    output_path = Path(output_img) / filename
    write_pickle(output_path, rendered)
    return filename, len(rendered), time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    prepare_directories(args.source, args.output, args.limit)
    tasks = []
    for split in ("train", "test"):
        source_traj = args.source / f"{split}_traj"
        output_img = args.output / f"{split}_img"
        paths = sorted(source_traj.glob("*.pkl"), key=lambda p: int(p.stem))
        if args.limit is not None:
            paths = paths[:args.limit]
        for path in paths:
            if args.skip_existing and (output_img / path.name).exists():
                continue
            tasks.append((str(source_traj), str(output_img), path.name))

    total = len(tasks)
    print(f"start: {total} writers, workers={args.workers}", flush=True)
    started = time.time()
    completed = 0
    images = 0
    context = get_context("fork")
    with context.Pool(args.workers) as pool:
        for filename, count, elapsed in pool.imap_unordered(
            render_writer, tasks, chunksize=1
        ):
            completed += 1
            images += count
            if completed % 10 == 0 or completed == total:
                rate = completed / max(time.time() - started, 1e-6)
                remaining = (total - completed) / max(rate, 1e-6)
                print(
                    f"progress: {completed}/{total} writers, "
                    f"{images} chars, {elapsed:.1f}s last, "
                    f"eta={remaining / 60:.1f} min",
                    flush=True,
                )
    print(
        f"done: {completed} writers, {images} chars, "
        f"elapsed={(time.time() - started) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
