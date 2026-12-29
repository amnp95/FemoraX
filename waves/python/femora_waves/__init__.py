"""Earthquake waves from a fault to the block of a local model.

The usual way: the rock ([Crust][femora_waves.Crust]); a [Fault][femora_waves.Fault] and how it breaks
([RandomSlip][femora_waves.RandomSlip] or [SlipTable][femora_waves.SlipTable]), joined to an
[Earthquake][femora_waves.Earthquake]; the points where the motion is wanted ([Block][femora_waves.Block] or
[Stations][femora_waves.Stations]); and [simulate][femora_waves.simulate], which returns a
[Motion][femora_waves.Motion].
"""

from .cases import SanAndreas1906
from .crust import Crust, Layer
from .earthquake import Earthquake
from .fault import Fault
from .motion import Motion
from .place import Place
from .receivers import Block, Stations
from .run import find_program, simulate
from .rupture import Rupture, moment_tensor
from .slip import RandomSlip, SlipTable

__all__ = [
    "Block", "Crust", "Earthquake", "Fault", "Layer", "Motion", "Place", "RandomSlip", "Rupture",
    "SanAndreas1906", "SlipTable", "Stations", "find_program", "moment_tensor", "simulate",
]
__version__ = "0.1.0"
