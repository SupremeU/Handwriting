import argparse
import ctypes
import ctypes.util
import math
import os
import pickle
import struct
import sys
import time
import types
from multiprocessing import get_context
from pathlib import Path


SIZE = 64
SUPERSAMPLE = 4
PADDING = 4
STROKE_WIDTH = 1.0
HIGH_SIZE = SIZE * SUPERSAMPLE
HIGH_PADDING = PADDING * SUPERSAMPLE
INVERT_TABLE = bytes(255 - value for value in range(256))
_CAIRO = None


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
            (1, self.shape, sys.modules["numpy"].dtype("u1"), False, self.data),
        )


def split_strokes(rows):
    strokes = []
    current = []
    for x, y, _, pen_up, pen_end in rows:
        current.append((x, y))
        if pen_up == 1.0 or pen_end == 1.0:
            if current:
                strokes.append(current)
                current = []
    if current:
        strokes.append(current)
    return strokes


class CairoRenderer:
    def __init__(self):
        library = ctypes.CDLL(ctypes.util.find_library("cairo"))
        pointer = ctypes.c_void_p
        double = ctypes.c_double
        integer = ctypes.c_int

        library.cairo_image_surface_create.argtypes = [integer, integer, integer]
        library.cairo_image_surface_create.restype = pointer
        library.cairo_create.argtypes = [pointer]
        library.cairo_create.restype = pointer
        library.cairo_set_source_rgba.argtypes = [pointer, double, double, double, double]
        library.cairo_set_line_width.argtypes = [pointer, double]
        library.cairo_set_line_cap.argtypes = [pointer, integer]
        library.cairo_set_line_join.argtypes = [pointer, integer]
        library.cairo_set_antialias.argtypes = [pointer, integer]
        library.cairo_set_operator.argtypes = [pointer, integer]
        library.cairo_paint.argtypes = [pointer]
        library.cairo_move_to.argtypes = [pointer, double, double]
        library.cairo_line_to.argtypes = [pointer, double, double]
        library.cairo_stroke.argtypes = [pointer]
        library.cairo_arc.argtypes = [pointer, double, double, double, double, double]
        library.cairo_fill.argtypes = [pointer]
        library.cairo_surface_flush.argtypes = [pointer]
        library.cairo_save.argtypes = [pointer]
        library.cairo_restore.argtypes = [pointer]
        library.cairo_scale.argtypes = [pointer, double, double]
        library.cairo_set_source.argtypes = [pointer, pointer]
        library.cairo_pattern_create_for_surface.argtypes = [pointer]
        library.cairo_pattern_create_for_surface.restype = pointer
        library.cairo_pattern_set_filter.argtypes = [pointer, integer]
        library.cairo_destroy.argtypes = [pointer]
        library.cairo_surface_destroy.argtypes = [pointer]
        library.cairo_pattern_destroy.argtypes = [pointer]
        library.cairo_image_surface_get_data.argtypes = [pointer]
        library.cairo_image_surface_get_data.restype = ctypes.POINTER(ctypes.c_ubyte)
        library.cairo_image_surface_get_stride.argtypes = [pointer]
        library.cairo_image_surface_get_stride.restype = integer

        self.library = library
        self.high_surface = library.cairo_image_surface_create(
            2, HIGH_SIZE, HIGH_SIZE
        )
        self.high_context = library.cairo_create(self.high_surface)
        self.low_surface = library.cairo_image_surface_create(2, SIZE, SIZE)
        self.low_context = library.cairo_create(self.low_surface)
        self.pattern = library.cairo_pattern_create_for_surface(
            self.high_surface
        )
        library.cairo_pattern_set_filter(self.pattern, 2)

        library.cairo_set_line_width(
            self.high_context, STROKE_WIDTH * SUPERSAMPLE
        )
        library.cairo_set_line_cap(self.high_context, 1)
        library.cairo_set_line_join(self.high_context, 1)
        library.cairo_set_antialias(self.high_context, 2)
        library.cairo_surface_flush(self.low_surface)
        self.low_data = library.cairo_image_surface_get_data(
            self.low_surface
        )
        self.low_stride = library.cairo_image_surface_get_stride(
            self.low_surface
        )

    def render(self, rows):
        library = self.library
        high_context = self.high_context
        low_context = self.low_context
        strokes = split_strokes(rows)
        points = [point for stroke in strokes for point in stroke]
        if not points:
            return bytes([255]) * (SIZE * SIZE)

        minimum_x = min(point[0] for point in points)
        maximum_x = max(point[0] for point in points)
        minimum_y = min(point[1] for point in points)
        maximum_y = max(point[1] for point in points)
        width = maximum_x - minimum_x
        height = maximum_y - minimum_y
        if max(width, height) < 1e-6:
            return bytes([255]) * (SIZE * SIZE)

        scale = (HIGH_SIZE - 2 * HIGH_PADDING) / max(width, height)
        offset_x = (HIGH_SIZE - width * scale) / 2.0
        offset_y = (HIGH_SIZE - height * scale) / 2.0

        library.cairo_set_operator(high_context, 0)
        library.cairo_paint(high_context)
        library.cairo_set_operator(high_context, 2)
        library.cairo_set_source_rgba(high_context, 0.0, 0.0, 0.0, 1.0)

        radius = STROKE_WIDTH * SUPERSAMPLE * 0.5
        for stroke in strokes:
            first_x = (stroke[0][0] - minimum_x) * scale + offset_x
            first_y = (stroke[0][1] - minimum_y) * scale + offset_y
            if len(stroke) == 1:
                library.cairo_arc(
                    high_context,
                    first_x,
                    first_y,
                    radius,
                    0.0,
                    2.0 * math.pi,
                )
                library.cairo_fill(high_context)
                continue
            library.cairo_move_to(high_context, first_x, first_y)
            for x, y in stroke[1:]:
                library.cairo_line_to(
                    high_context,
                    (x - minimum_x) * scale + offset_x,
                    (y - minimum_y) * scale + offset_y,
                )
            library.cairo_stroke(high_context)

        library.cairo_surface_flush(self.high_surface)
        library.cairo_set_operator(low_context, 0)
        library.cairo_paint(low_context)
        library.cairo_set_operator(low_context, 2)
        library.cairo_save(low_context)
        ratio = SIZE / HIGH_SIZE
        library.cairo_scale(low_context, ratio, ratio)
        library.cairo_set_source(low_context, self.pattern)
        library.cairo_paint(low_context)
        library.cairo_restore(low_context)
        library.cairo_surface_flush(self.low_surface)

        if self.low_stride == SIZE:
            raw = ctypes.string_at(self.low_data, SIZE * SIZE)
        else:
            raw = b"".join(
                ctypes.string_at(
                    self.low_data + row * self.low_stride, SIZE
                )
                for row in range(SIZE)
            )
        return raw.translate(INVERT_TABLE)


def render_math_style(rows):
    global _CAIRO
    if _CAIRO is None:
        _CAIRO = CairoRenderer()
    return _CAIRO.render(rows)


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
            data = render_math_style(rows)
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
