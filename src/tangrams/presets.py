import numpy as np

from tangrams.tangram import Tangram

# Common tangram patterns, as 7 polygons each (+y up, any order).
# Most coordinates sit on a grid where the small/large triangle hypotenuses, the medium triangle legs and the
#   parallelogram's long sides are axis-aligned (lengths 2, 4, 2, 2) and the square is a diamond.
# Every pattern uses the sim's parallelogram, which can only rotate (pieces can't be turned over).

S2 = np.sqrt(2)

def _mirror(polys):
    """Flips left-to-right: these were drawn with the parallelogram the other way around."""
    return [[(-x, y) for x, y in p] for p in polys]

POLYGONS = {
    "Square": [
        [(0, 4), (4, 4), (2, 2)], # large tri (top)
        [(0, 4), (0, 0), (2, 2)], # large tri (left)
        [(4, 2), (4, 0), (2, 0)], # medium tri (bottom-right)
        [(2, 2), (1, 1), (2, 0), (3, 1)], # square
        [(1, 1), (0, 0), (2, 0)], # small tri (bottom-left)
        [(3, 3), (2, 2), (3, 1)], # small tri (middle)
        [(4, 4), (3, 3), (3, 1), (4, 2)], # parallelogram (right)
    ],
    "Big triangle": [
        [(4, 0), (0, 0), (2, 2)],
        [(0, 0), (-4, 0), (-2, 2)],
        [(2, 2), (0, 0), (0, 2)],
        [(0, 2), (-1, 1), (-2, 2), (-1, 3)],
        [(0, 0), (-1, 1), (0, 2)],
        [(-1, 3), (0, 4), (1, 3)],
        [(0, 2), (-1, 3), (1, 3), (2, 2)],
    ],
    "Cat": _mirror([
        [(0, 0), (4, 0), (2, 2)], # body
        [(2, 2), (4, 0), (4, 4)], # body
        [(2, 2), (4, 4), (2, 4)], # chest
        [(3, 4), (4, 5), (3, 6), (2, 5)], # head
        [(2, 5), (3, 6), (2, 7)], # ear
        [(3, 6), (4, 5), (4, 7)], # ear
        [(0, 0), (-2, 0), (-1, 1), (1, 1)], # tail
    ]),
    "House": _mirror([
        [(-2, 2), (2, 2), (0, 4)], # roof
        [(-2, 2), (0, 0), (2, 2)], # wall
        [(-2, 0), (0, 0), (-2, 2)], # wall
        [(-2 - S2, 0), (-2, 0), (-2, S2), (-2 - S2, S2)], # shed
        [(0, 0), (2, 0), (1, 1)], # wall
        [(1, 1), (2, 0), (2, 2)], # wall
        [(1, 3), (2, 2), (2, 4), (1, 5)], # chimney
    ]),
    "Fish": _mirror([
        [(0, 0), (4, 0), (2, 2)], # body
        [(0, 0), (2, -2), (4, 0)], # body
        [(0, 0), (-S2, S2), (-S2, -S2)], # tail
        [(3, 1), (4, 0), (5, 1), (4, 2)], # head
        [(1, 1), (2, 2), (0, 2)], # fin
        [(1, -1), (0, -2), (2, -2)], # fin
        [(3, -1), (5, -1), (6, 0), (4, 0)], # jaw
    ]),
}

def preset(name: str) -> Tangram:
    return Tangram.from_polygons(POLYGONS[name])

def presets() -> dict[str, Tangram]:
    return {name: preset(name) for name in POLYGONS}
