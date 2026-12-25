import ctypes
import ctypes.util
import math
import os


INVERT_TABLE = bytes(255 - value for value in range(256))
RENDERERS = {}


def split_strokes(rows):
    strokes = []
    current = []
    for x, y, _, pen_up, pen_end in rows:
        current.append((float(x), float(y)))
        if pen_up == 1 or pen_end == 1:
            if current:
                strokes.append(current)
                current = []
    if current:
        strokes.append(current)
    return strokes


class CairoRenderer:
    def __init__(
        self,
        width=64,
        height=64,
        supersample=4,
        padding=4,
        stroke_width=1.0,
    ):
        library_name = ctypes.util.find_library("cairo")
        if library_name is None:
            raise RuntimeError("Cairo library was not found")

        library = ctypes.CDLL(library_name)
        pointer = ctypes.c_void_p
        double = ctypes.c_double
        integer = ctypes.c_int

        library.cairo_image_surface_create.argtypes = [
            integer,
            integer,
            integer,
        ]
        library.cairo_image_surface_create.restype = pointer
        library.cairo_create.argtypes = [pointer]
        library.cairo_create.restype = pointer
        library.cairo_set_source_rgba.argtypes = [
            pointer,
            double,
            double,
            double,
            double,
        ]
        library.cairo_set_line_width.argtypes = [pointer, double]
        library.cairo_set_line_cap.argtypes = [pointer, integer]
        library.cairo_set_line_join.argtypes = [pointer, integer]
        library.cairo_set_antialias.argtypes = [pointer, integer]
        library.cairo_set_operator.argtypes = [pointer, integer]
        library.cairo_paint.argtypes = [pointer]
        library.cairo_move_to.argtypes = [pointer, double, double]
        library.cairo_line_to.argtypes = [pointer, double, double]
        library.cairo_stroke.argtypes = [pointer]
        library.cairo_arc.argtypes = [
            pointer,
            double,
            double,
            double,
            double,
            double,
        ]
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
        library.cairo_image_surface_get_data.restype = ctypes.POINTER(
            ctypes.c_ubyte
        )
        library.cairo_image_surface_get_stride.argtypes = [pointer]
        library.cairo_image_surface_get_stride.restype = integer

        self.library = library
        self.width = width
        self.height = height
        self.supersample = supersample
        self.padding = padding
        self.stroke_width = stroke_width
        self.high_width = width * supersample
        self.high_height = height * supersample
        self.high_padding = padding * supersample

        self.high_surface = library.cairo_image_surface_create(
            2, self.high_width, self.high_height
        )
        self.high_context = library.cairo_create(self.high_surface)
        self.low_surface = library.cairo_image_surface_create(
            2, width, height
        )
        self.low_context = library.cairo_create(self.low_surface)
        self.pattern = library.cairo_pattern_create_for_surface(
            self.high_surface
        )
        library.cairo_pattern_set_filter(self.pattern, 2)

        library.cairo_set_line_width(
            self.high_context, stroke_width * supersample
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

    def render(self, strokes):
        library = self.library
        high_context = self.high_context
        low_context = self.low_context
        points = [point for stroke in strokes for point in stroke]
        if not points:
            return bytes([255]) * (self.width * self.height)

        minimum_x = min(point[0] for point in points)
        maximum_x = max(point[0] for point in points)
        minimum_y = min(point[1] for point in points)
        maximum_y = max(point[1] for point in points)
        width = maximum_x - minimum_x
        height = maximum_y - minimum_y
        if max(width, height) < 1e-6:
            return bytes([255]) * (self.width * self.height)

        available_width = self.high_width - 2 * self.high_padding
        available_height = self.high_height - 2 * self.high_padding
        if available_width <= 0 or available_height <= 0:
            raise ValueError("Padding leaves no drawable canvas area")

        scale_x = available_width / width if width > 0 else math.inf
        scale_y = available_height / height if height > 0 else math.inf
        scale = min(scale_x, scale_y)
        offset_x = (self.high_width - width * scale) / 2.0
        offset_y = (self.high_height - height * scale) / 2.0

        library.cairo_set_operator(high_context, 0)
        library.cairo_paint(high_context)
        library.cairo_set_operator(high_context, 2)
        library.cairo_set_source_rgba(
            high_context, 0.0, 0.0, 0.0, 1.0
        )

        radius = self.stroke_width * self.supersample * 0.5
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
        library.cairo_scale(
            low_context,
            self.width / self.high_width,
            self.height / self.high_height,
        )
        library.cairo_set_source(low_context, self.pattern)
        library.cairo_paint(low_context)
        library.cairo_restore(low_context)
        library.cairo_surface_flush(self.low_surface)

        if self.low_stride == self.width:
            raw = ctypes.string_at(
                self.low_data, self.width * self.height
            )
        else:
            raw = b"".join(
                ctypes.string_at(
                    self.low_data + row * self.low_stride, self.width
                )
                for row in range(self.height)
            )
        return raw.translate(INVERT_TABLE)


def render_strokes(
    strokes,
    width=64,
    height=64,
    *,
    supersample=4,
    padding=None,
    stroke_width=1.0,
):
    if padding is None:
        padding = max(1, round(min(width, height) / 16))
    key = (
        os.getpid(),
        width,
        height,
        supersample,
        padding,
        stroke_width,
    )
    renderer = RENDERERS.get(key)
    if renderer is None:
        renderer = CairoRenderer(
            width=width,
            height=height,
            supersample=supersample,
            padding=padding,
            stroke_width=stroke_width,
        )
        RENDERERS[key] = renderer
    return renderer.render(strokes)


def render_trajectory(
    rows,
    size=64,
    *,
    supersample=4,
    padding=4,
    stroke_width=1.0,
):
    return render_strokes(
        split_strokes(rows),
        width=size,
        height=size,
        supersample=supersample,
        padding=padding,
        stroke_width=stroke_width,
    )
