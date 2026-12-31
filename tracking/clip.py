"""Everything set by hand for this one clip. A new clip needs its own version of this file.

The clip itself is not in the repository because it is broadcast footage.
"""

FIRST_SHOT = (76, 113)  # tight camera behind the bowler: delivery and contact
SECOND_SHOT = (114, 278)  # wide camera: the ball running to the rope
LAST = 257  # ball meets the rope

# The file repeats every sixth frame: 25 fps footage converted to 30, then replayed at 25.
# Removing the repeats restores the true 0.04 s between frames.
REPEATS = set(range(82, 279, 6))
FRAMES = [i for i in range(76, 279) if i not in REPEATS]
TIME = {f: k * 0.04 for k, f in enumerate(FRAMES)}

# World axes in metres: x to the camera's right, y from the bowler's stumps to the striker's, z up.
CREASE = 1.32  # return crease to middle stump
FIRST_REFERENCE = 80
FIRST_POINTS = [  # pixel, world point
    ((703, 383), (-CREASE, 18.90, 0)),
    ((1226, 384), (CREASE, 18.90, 0)),
    ((705, 352), (-CREASE, 20.12, 0)),
    ((1223, 353), (CREASE, 20.12, 0)),
    ((664, 875), (-CREASE, 1.22, 0)),
    ((1272, 878), (CREASE, 1.22, 0)),
    ((657, 911), (-CREASE, 0, 0)),
    ((1277, 912), (CREASE, 0, 0)),
    ((947, 350), (-0.1143, 20.12, 0)),
    ((945, 213), (-0.1143, 20.12, 0.711)),
]
SECOND_POINTS = [
    ((1702, 544), (-CREASE, 18.90, 0)),
    ((1703, 522.5), (-CREASE, 20.12, 0)),
    ((1641, 930), (-CREASE, 1.22, 0)),
    ((1637, 961), (-CREASE, 0, 0)),
]
# Seen by both cameras at the cut: the striker's planted foot and the tip of his shadow.
SHARED = [((915, 805), (1854, 565)), ((655, 803), (1750, 567))]

BALL_START = {85: (796, 430), 114: (318, 516)}  # rough first sighting in each shot
CONTACT = TIME[97] + 0.028  # between frames 97 and 98
CONTACT_POINT = (-0.45, 17.7)
