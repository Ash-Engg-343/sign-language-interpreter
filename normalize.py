import math

def normalize(points):
    """points: list of 21 (x, y) pairs -> list of 42 numbers, size and position invariant"""
    x0, y0 = points[0]                      # wrist
    xm, ym = points[9]                      # middle finger base
    scale = math.hypot(xm - x0, ym - y0) or 1.0
    out = []
    for x, y in points:
        out += [(x - x0) / scale, (y - y0) / scale]
    return out