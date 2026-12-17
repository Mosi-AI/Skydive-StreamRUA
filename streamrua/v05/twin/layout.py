"""Fixed physical apparatus, in metres relative to the table surface."""

SEED = 51
BAR_HALF = (0.130, 0.024, 0.024)
BAR_XY = (-0.088, 0.016)
BAR_DENSITY = 32.0  # kg/m³, rigid foam
TRAY_HALF = (0.185, 0.074)
RIM = 0.034
BASE = 0.007
TRAYS = {
    "left": ((0.219, -0.180), (0.022, 0.168, 0.59)),  # viewer left
    "right": ((-0.219, -0.180), (0.86, 0.28, 0.027)),
}
FILM = (1920, 1080)
