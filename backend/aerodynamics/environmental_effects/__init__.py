# Package initialization for environmental_effects

"""
Environmental effects package:
- atmospheric_density for altitude-dependent air density
- wind_interaction for position-based wind field simulation
- ground for the rigid lower boundary (support and touchdown)
"""
from .atmospheric_density import density_at_altitude
from .ground import Ground
from .wind_interaction import wind_at_position

__all__ = [
    "Ground",
    "density_at_altitude",
    "wind_at_position",
]
