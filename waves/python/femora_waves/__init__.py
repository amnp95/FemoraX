"""Earthquake waves from a fault to the block of a local model.

The usual way: a [Crust][femora_waves.Crust], an earthquake ([Fault][femora_waves.Fault] or
[Rupture][femora_waves.Rupture]), the points where the motion is wanted ([Block][femora_waves.Block] or
[Stations][femora_waves.Stations]), and [simulate][femora_waves.simulate].
"""

from .crust import Crust, Layer
from .place import Place
from .receivers import Block, Stations
from .run import Motions, find_program, simulate
from .rupture import Fault, Rupture, moment_tensor

__all__ = ["Block", "Crust", "Fault", "Layer", "Motions", "Place", "Rupture", "Stations", "find_program", "moment_tensor", "simulate"]
__version__ = "0.1.0"
