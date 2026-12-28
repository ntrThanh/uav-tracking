"""Small, resolution-independent marks and stretchable surfaces for the Tk theme."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageTk


def _photo(root, key, paint):
    # Tk only holds the image name. Keep one Python reference per design and root.
    if not hasattr(root, "_tracking_images"):
        root._tracking_images = {}
    if key not in root._tracking_images:
        root._tracking_images[key] = ImageTk.PhotoImage(paint(), master=root)
    return root._tracking_images[key]


def surface(root, fill, border, radius):
    """Nine-slice tile for buttons and panels. Tk stretches only the flat center."""
    def paint():
        size = 2 * radius + 6
        image = Image.new("RGBA", (size * 4, size * 4))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, size * 4 - 1, size * 4 - 1), radius * 4,
                               fill=fill, outline=border, width=4)
        return image.resize((size, size), Image.Resampling.LANCZOS)

    return _photo(root, ("surface", fill, border, radius), paint)


def icon(root, name, color, size=18, background=None):
    """Draw the same icon set on all platforms without relying on an installed symbol font."""
    def paint():
        image = Image.new("RGBA", (96, 96))
        draw = ImageDraw.Draw(image)
        scale = 4
        offset = 0
        if background:
            draw.rounded_rectangle((0, 0, 95, 95), 26, fill=background)
            scale, offset = 2.5, 18

        def points(*values):
            return tuple(round(offset + value * scale) for value in values)

        def line(*values, width=1.8):
            draw.line(points(*values), color, round(width * scale), joint="curve")

        def rect(x, y, w, h, r=2, solid=False):
            draw.rounded_rectangle(points(x, y, x + w, y + h), round(r * scale),
                                   fill=color if solid else None, outline=color, width=round(1.8 * scale))

        def circle(x, y, r, solid=False):
            draw.ellipse(points(x-r, y-r, x+r, y+r), fill=color if solid else None,
                         outline=color, width=round(1.8 * scale))

        if name == "car":
            for x, y, dx, dy in ((1, 1, 5, 5), (23, 1, -5, 5), (1, 23, 5, -5), (23, 23, -5, -5)):
                line(x + dx, y, x, y, x, y + dy, width=1.4)
            line(6, 11, 8, 6.5, 16, 6.5, 18, 11, width=1.5)
            rect(4, 10, 16, 7, 2.3)
            line(6, 16, 6, 19)
            line(18, 16, 18, 19)
            circle(8, 13.5, 1, True)
            circle(16, 13.5, 1, True)
        elif name == "camera":
            rect(1, 5, 15, 14, 3)
            line(16, 10, 22, 6, 22, 18, 16, 14)
        elif name == "monitor":
            rect(1.5, 3, 21, 14)
            line(12, 16, 12, 21)
            line(7, 21, 17, 21)
        elif name == "history":
            draw.arc(points(2, 2, 22, 22), 194, 511, fill=color, width=round(1.9 * scale))
            line(2, 4, 2, 10, 8, 10)
            line(12, 6, 12, 12, 16, 14)
        elif name == "settings":
            for y, x in ((5, 9), (12, 16), (19, 7)):
                line(2, y, x - 2, y)
                circle(x, y, 2.5)
                line(x + 2, y, 22, y)
        elif name == "folder":
            line(2, 18, 2, 5, 3, 4, 9, 4, 12, 7, 20, 7, 20, 10)
            line(2, 19, 5, 10, 22, 10, 19, 20, 2, 20, 2, 18)
        elif name == "play":
            draw.polygon(points(5, 2, 22, 12, 5, 22), color)
        elif name == "stop":
            rect(4, 4, 16, 16, 2, True)
        elif name == "chart":
            for x, y in ((5, 13), (12, 4), (19, 8)):
                rect(x-1.5, y, 3, 20-y, 1, True)
        elif name == "gauge":
            draw.arc(points(2, 4, 22, 24), 150, 390, fill=color, width=round(2 * scale))
            line(12, 14, 17, 9, width=2)
            circle(12, 14, 2, True)
        elif name == "clock":
            circle(12, 12, 10)
            line(12, 6, 12, 12, 16, 14)
        elif name == "bolt":
            line(14, 1, 4, 14, 11, 14, 10, 23, 20, 10, 13, 10, 14, 1)
        elif name == "dot":
            circle(12, 12, 8, True)
        else:
            raise ValueError(name)
        return image.resize((size, size), Image.Resampling.LANCZOS)

    return _photo(root, (name, color, size, background), paint)


def toggle(root, on):
    def paint():
        image = Image.new("RGBA", (160, 88))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, 159, 87), 44, fill="#2865ED" if on else "#A3B1C6")
        x = 84 if on else 12
        draw.ellipse((x, 12, x+63, 75), fill="white")
        return image.resize((40, 22), Image.Resampling.LANCZOS)

    return _photo(root, ("toggle", on), paint)
