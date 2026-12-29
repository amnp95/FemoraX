"""The earthquake: what moves, where, when and how fast."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .crust import Crust
from .place import Place


def moment_tensor(strike: np.ndarray, dip: np.ndarray, rake: np.ndarray) -> np.ndarray:
    """Return the moment tensor of slip on a plane, for a moment of 1 (Aki and Richards 2002, box 4.4).

    Args:
        strike: Direction of the plane's upper edge in degrees clockwise from north; the plane falls to its right.
        dip: Slope of the plane in degrees; 90 is vertical.
        rake: Direction of the slip in the plane in degrees: 0 left-lateral, 180 right-lateral, 90 thrust, -90 normal.

    Returns:
        Rows of the components xx, yy, zz, xy, xz, yz with x north, y east and z down.
    """
    s, d, r = (np.radians(np.asarray(v, float)) for v in (strike, dip, rake))
    sd, cd, s2d, c2d = np.sin(d), np.cos(d), np.sin(2 * d), np.cos(2 * d)
    sr, cr, ss, cs, s2s, c2s = np.sin(r), np.cos(r), np.sin(s), np.cos(s), np.sin(2 * s), np.cos(2 * s)
    xx = -(sd * cr * s2s + s2d * sr * ss**2)
    yy = sd * cr * s2s - s2d * sr * cs**2
    zz = s2d * sr
    xy = sd * cr * c2s + 0.5 * s2d * sr * s2s
    xz = -(cd * cr * cs + c2d * sr * ss)
    yz = -(cd * cr * ss - c2d * sr * cs)
    return np.stack(np.broadcast_arrays(xx, yy, zz, xy, xz, yz), -1)


def slip_rate(time: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """Return the speed of slip over time: a quick start and a slow end (Liu, Archuleta and Hartzell 2006).

    Args:
        time: Times after the start of the slip in s.
        rise: Time over which each piece slips in s.

    Returns:
        One row per rise time, one column per time; the area under each curve is 1.
    """
    t, rise = np.asarray(time, float)[None, :], np.asarray(rise, float)[:, None]
    a = 0.13 * rise
    b = rise - a
    scale = np.pi / (1.4 * np.pi * a + 1.2 * a + 0.3 * np.pi * b)
    first = 0.7 - 0.7 * np.cos(np.pi * t / a) + 0.6 * np.sin(0.5 * np.pi * t / a)
    second = 1.0 - 0.7 * np.cos(np.pi * t / a) + 0.3 * np.cos(np.pi * (t - a) / b)
    third = 0.3 + 0.3 * np.cos(np.pi * (t - a) / b)
    return scale * np.select([(t >= 0) & (t < a), (t >= a) & (t < 2 * a), (t >= 2 * a) & (t < rise)], [first, second, third], 0.0)


def magnitude_of(moment: float) -> float:
    """Return the moment magnitude of a seismic moment in N m."""
    return (np.log10(moment) - 9.05) / 1.5


def moment_of(magnitude: float) -> float:
    """Return the seismic moment in N m of a moment magnitude."""
    return 10 ** (1.5 * magnitude + 9.05)


class Rupture:
    """An earthquake as many small pieces of a fault, each with its place, its slip and its time.

    All sources end up in this form: a single point, a random rupture made from a magnitude
    ([Fault.rupture][femora_waves.Fault.rupture]), or a rupture read from an SRF file.

    Attributes:
        positions: North, east and depth of every piece, in m.
        moments: Moment tensor of every piece: xx, yy, zz, xy, xz, yz in N m, with x north, y east, z down.
        times: Time at which every piece starts to slip, in s.
        rates: Curves of the speed of slip over time; the area under each is 1.
        rate_step: Time between two values of a curve, in s.
        rate_rows: Which curve every piece follows.
        details: Slip, rise time, rake and grid of the fault, when known.

    Example:
        ```python
        from femora_waves import Rupture

        quake = Rupture.point(position=(0.0, 0.0, 8000.0), magnitude=4.0, strike=325.0, dip=90.0, rake=180.0, rise=0.2)
        print(round(quake.magnitude, 2))
        ```
    """

    def __init__(
        self,
        positions: np.ndarray,
        moments: np.ndarray,
        times: np.ndarray,
        rates: np.ndarray,
        rate_step: float,
        rate_rows: np.ndarray | None = None,
        details: dict | None = None,
    ):
        """Create a rupture from its pieces.

        Args:
            positions: North, east and depth of every piece, in m.
            moments: Moment tensor of every piece as six numbers, in N m.
            times: Start of every piece in s.
            rates: One curve, or one curve per row.
            rate_step: Time between two values of a curve in s.
            rate_rows: Which curve every piece follows; one curve per piece, or one for all, when left out.
            details: Further information for plots.

        Raises:
            ValueError: If the numbers of pieces do not match.
        """
        self.positions = np.atleast_2d(np.asarray(positions, float))
        self.moments = np.atleast_2d(np.asarray(moments, float))
        self.times = np.atleast_1d(np.asarray(times, float))
        self.rates = np.atleast_2d(np.asarray(rates, float))
        self.rate_step = float(rate_step)
        n = len(self.positions)
        if rate_rows is None:
            rate_rows = np.arange(n) if len(self.rates) == n else np.zeros(n)
        self.rate_rows = np.asarray(rate_rows, np.int32)
        self.details = details or {}
        if self.positions.shape != (n, 3) or self.moments.shape != (n, 6) or self.times.shape != (n,) or self.rate_rows.shape != (n,):
            raise ValueError("Every piece needs a position, six moments, a time and a curve.")

    def __len__(self) -> int:
        """Return the number of pieces."""
        return len(self.positions)

    @property
    def moment(self) -> float:
        """Return the seismic moment of all pieces, in N m."""
        xx, yy, zz, xy, xz, yz = self.moments.T
        return float(np.sqrt((xx**2 + yy**2 + zz**2) / 2 + xy**2 + xz**2 + yz**2).sum())

    @property
    def magnitude(self) -> float:
        """Return the moment magnitude."""
        return magnitude_of(self.moment)

    @property
    def duration(self) -> float:
        """Return the time until the last piece has stopped, in s."""
        return float(self.times.max() + self.rates.shape[1] * self.rate_step)

    @classmethod
    def point(
        cls,
        position: Sequence[float],
        magnitude: float,
        strike: float,
        dip: float,
        rake: float,
        rise: float,
        shape: str = "liu",
    ) -> "Rupture":
        """Create an earthquake at a single point, for small magnitudes or distances much larger than the fault.

        Args:
            position: North, east and depth in m.
            magnitude: Moment magnitude.
            strike: Direction of the fault in degrees clockwise from north.
            dip: Slope of the fault in degrees.
            rake: Direction of the slip in degrees.
            rise: Time over which the point slips in s.
            shape: `"liu"` for the usual quick start and slow end, `"triangle"` or `"gauss"` for smooth tests.

        Returns:
            The rupture.

        Raises:
            ValueError: If the shape is not known.
        """
        n = 200
        step = rise / n
        t = np.arange(n + 1) * step
        if shape == "liu":
            rate = slip_rate(t, np.array([rise]))[0]
        elif shape == "triangle":
            rate = np.interp(t, [0, rise / 2, rise], [0, 1, 0])
        elif shape == "gauss":
            rate = np.exp(-0.5 * ((t - rise / 2) / (rise / 10)) ** 2)
        else:
            raise ValueError("The shape must be 'liu', 'triangle' or 'gauss'.")
        moments = moment_of(magnitude) * moment_tensor(strike, dip, rake)
        return cls([position], moments, [0.0], rate / (rate.sum() * step), step)

    @classmethod
    def from_srf(cls, path: str | Path, place: Place, crust: Crust | None = None, rate_step: float | None = None) -> "Rupture":
        """Read a rupture in the Standard Rupture Format (SRF), versions 1 and 2.

        The format is the common one of the Southern California Earthquake Center's programs.

        Args:
            path: The SRF file.
            place: Zero point of north and east on the map.
            crust: The crust, for the stiffness at every piece. Version 2 files bring their own when it is left out.
            rate_step: Time step of the curves in s; the file's smallest one when left out.

        Returns:
            The rupture.

        Raises:
            ValueError: If the file has no points, or a version 1 file is read without a crust.
        """
        words = Path(path).read_text().split("\n")
        version = float(words[0].split()[0])
        pieces, i = [], 1
        while i < len(words):
            head = words[i].split()
            i += 1
            if not head or head[0].startswith("#"):
                continue
            if head[0] == "PLANE":
                i += 2 * int(head[1])
                continue
            if head[0] != "POINTS":
                raise ValueError(f"{path}: line {i} should start with PLANE or POINTS.")
            for _ in range(int(head[1])):
                a, b = [float(v) for v in words[i].split()], [float(v) for v in words[i + 1].split()]
                i += 2
                counts = [int(b[2]), int(b[4]), int(b[6])]
                values: list[float] = []
                while len(values) < sum(counts):
                    values += [float(v) for v in words[i].split()]
                    i += 1
                pieces.append((a, b, np.split(np.array(values), np.cumsum(counts)[:2])))
        if not pieces:
            raise ValueError(f"{path}: the file has no points.")
        if crust is None and version < 2:
            raise ValueError(f"{path}: version {version:g} has no stiffness; give the crust.")
        step = rate_step or min(a[7] for a, _, _ in pieces)
        longest = max(max(len(r) for r in rates) * a[7] for a, _, rates in pieces)
        time = np.arange(int(np.ceil(longest / step)) + 2) * step
        positions, moments, times, curves = [], [], [], []
        for a, b, rates in pieces:
            lon, lat, depth, strike, dip, area, start, dt = a[:8]
            depth *= 1000.0
            stiffness = crust.shear_modulus(depth) if crust is not None else a[9] * 1000.0 * (a[8] / 100.0) ** 2
            for turn, slip, rate in ((0.0, b[1], rates[0]), (90.0, b[3], rates[1])):
                if slip == 0 or len(rate) == 0:
                    continue
                curve = np.interp(time, np.arange(len(rate)) * dt, rate, right=0.0)
                size = curve.sum() * step
                if size <= 0:
                    continue
                north, east = place.north_east(lat, lon)
                positions.append((north, east, depth))
                moments.append(stiffness * area * 1e-4 * slip * 0.01 * moment_tensor(strike, dip, b[0] + turn))
                times.append(start)
                curves.append(curve / size)
        return cls(np.array(positions), np.array(moments), np.array(times), np.array(curves), step)

    def __repr__(self) -> str:
        """Return the size of the earthquake in one line."""
        return f"Rupture of magnitude {self.magnitude:.2f}: {len(self)} pieces, {self.duration:.1f} s"


class Fault:
    """A flat fault that breaks in an earthquake of a given magnitude.

    The fault is a rectangle. Its size follows from the magnitude unless it is given. `rupture` fills it with a random
    but realistic earthquake after the published recipe of Graves and Pitarka (2016, version GP15.4): patches of large
    and small slip, a rupture front that runs from the hypocentre at a share of the shear wave speed, faster through
    large slip and slower near the ground, and a slip that starts quickly and ends slowly.

    Note:
        - The recipe was calibrated by its authors for earthquakes of the western United States on the Southern
          California Earthquake Center's Broadband Platform. Different seeds give different earthquakes of the same
          kind: use several.
        - The roughness of the fault, which the paper adds for high frequencies, is not part of this version.

    Example:
        ```python
        from femora_waves import Crust, Fault

        crust = Crust([(1000.0, 3200.0, 1500.0, 2280.0, 600.0, 300.0), (0.0, 6210.0, 3400.0, 2680.0, 600.0, 300.0)])
        fault = Fault(magnitude=6.0, center=(0.0, 0.0), strike=325.0, dip=90.0, rake=180.0, top=2000.0, spacing=500.0)
        quake = fault.rupture(crust, seed=1)
        print(round(quake.magnitude, 2))
        ```
    """

    def __init__(
        self,
        magnitude: float,
        center: Sequence[float],
        strike: float,
        dip: float,
        rake: float,
        top: float = 0.0,
        length: float | None = None,
        width: float | None = None,
        spacing: float = 500.0,
        bottom: float = 15000.0,
    ):
        """Create a fault.

        Args:
            magnitude: Moment magnitude.
            center: North and east of the middle of the fault's upper edge, in m.
            strike: Direction of the upper edge in degrees clockwise from north; the fault falls to its right.
            dip: Slope in degrees; 90 is vertical.
            rake: Direction of the slip in degrees: 0 left-lateral, 180 right-lateral, 90 thrust, -90 normal.
            top: Depth of the upper edge in m.
            length: Length along the strike in m; from the magnitude when left out.
            width: Length down the slope in m; from the magnitude when left out, but not below `bottom`.
            spacing: Largest size of a piece in m. See `spacing_for`.
            bottom: Depth in m that a width taken from the magnitude does not pass: the end of brittle rock.

        Raises:
            ValueError: If the slope, the depth or a size makes no sense.
        """
        if not 0 < dip <= 90 or top < 0 or spacing <= 0:
            raise ValueError("The dip must lie in (0, 90], the top must not lie above the ground, and the spacing must be positive.")
        self.magnitude, self.center = float(magnitude), (float(center[0]), float(center[1]))
        self.strike, self.dip, self.rake, self.top = float(strike), float(dip), float(rake), float(top)
        area = 1e6 * 10 ** (magnitude - 3.99)  # Leonard (2014), strike-slip faults between plates
        if width is None:
            deepest = (bottom - top) / np.sin(np.radians(dip))
            if deepest <= 0:
                raise ValueError("The fault's top lies below `bottom`.")
            width = min(np.sqrt(area / 1.5), deepest) if length is None else min(area / length, deepest)
        self.width = float(width)
        self.length = float(area / width if length is None else length)
        self.columns = max(2, int(np.ceil(self.length / spacing)))
        self.rows = max(2, int(np.ceil(self.width / spacing)))

    @staticmethod
    def spacing_for(fmax: float, crust: Crust, depth: float) -> float:
        """Return a size of the pieces that is small enough for a frequency.

        The rupture front runs over the pieces; when one piece takes longer than half a period, the steps from piece to
        piece can be heard as a tone of their own.

        Args:
            fmax: Highest frequency in Hz.
            crust: The crust.
            depth: Shallowest depth of the fault in m.

        Returns:
            The size in m.
        """
        return 0.5 * 0.45 * crust.vs(depth) / fmax

    def _field(self, rng: np.random.Generator, shift: float = 0.0, along: "np.ndarray | None" = None) -> np.ndarray:
        """Return one random field on the fault with the patches of the recipe, mean 0 and deviation 1.

        Args:
            rng: Source of random numbers.
            shift: Share of `along` in the result.
            along: Field to follow in part.

        Returns:
            Rows down the slope, columns along the strike.
        """
        # Twice the size, so that opposite edges of the fault do not repeat each other.
        n, m = 2 * self.rows, 2 * self.columns
        ax, az = 1000 * 10 ** (0.5 * self.magnitude - 2.5), 1000 * 10 ** (self.magnitude / 3 - 1.5)  # eq. 2
        kz, kx = np.fft.fftfreq(n, self.width / self.rows) * 2 * np.pi, np.fft.rfftfreq(m, self.length / self.columns) * 2 * np.pi
        k2 = (az * kz[:, None]) ** 2 + (ax * kx[None, :]) ** 2
        noise = np.fft.rfft2(rng.standard_normal((n, m))) * (1 + k2) ** (-0.5 * (1 + 0.75))
        field = np.fft.irfft2(noise, (n, m))[: self.rows, : self.columns]
        field = (field - field.mean()) / field.std()
        if along is not None:
            field = shift * along + np.sqrt(1 - shift**2) * field
            field = (field - field.mean()) / field.std()
        return field

    def rupture(
        self,
        crust: Crust,
        seed: int,
        hypocenter: Sequence[float] | None = None,
        speed: float | None = None,
        slip_variation: float = 0.85,
        rake_variation: float = 15.0,
        rate_step: float | None = None,
    ) -> Rupture:
        """Break the fault: a random earthquake after Graves and Pitarka (2016).

        Args:
            crust: The crust, for the stiffness and the shear wave speed at the fault.
            seed: Number that chooses the earthquake; the same seed gives the same one.
            hypocenter: Where it starts: share of the length from the first end (0 to 1) and share of the width from
                the top. Random in the middle of the lower half when left out.
            speed: Share of the shear wave speed at which the front runs; random between 0.725 and 0.825 when left out.
            slip_variation: Deviation of the slip over its mean.
            rake_variation: Deviation of the slip's direction in degrees.
            rate_step: Time step of the slip curves in s; a fortieth of the shortest rise time when left out.

        Returns:
            The rupture, with slip, rise times and grid in its `details`.
        """
        rng = np.random.default_rng(seed)
        along = (np.arange(self.columns) + 0.5) * self.length / self.columns
        down = (np.arange(self.rows) + 0.5) * self.width / self.rows
        dip, strike = np.radians(self.dip), np.radians(self.strike)
        depth = self.top + down * np.sin(dip)
        vs, stiffness = np.array([crust.vs(z) for z in depth]), np.array([crust.shear_modulus(z) for z in depth])
        share = rng.uniform(0.725, 0.825) if speed is None else float(speed)
        start = np.array([rng.uniform(0.2, 0.8), rng.uniform(0.5, 0.8)]) if hypocenter is None else np.asarray(hypocenter, float)

        pattern = self._field(rng)
        slip = np.maximum(1 + slip_variation * pattern, 0.0)
        area = self.length * self.width / (self.rows * self.columns)
        moment = moment_of(self.magnitude)
        slip *= moment / (stiffness[:, None] * area * slip).sum()

        km = depth / 1000.0
        front = share * vs * np.interp(km, [5, 8, 15, 18], [0.6, 1, 1, 0.6])
        times = front_times(np.repeat(front[:, None], self.columns, 1), self.width / self.rows, self.length / self.columns, start[1] * self.width, start[0] * self.length)
        dyne = 1e7 * moment  # the recipe's constants are for dyne cm
        times = times - 1.1e-9 * dyne ** (1 / 3) * self._field(rng, 0.8, pattern)  # eq. A1, A2
        times = np.maximum(times, 0.0)
        times -= times.min()

        steep = 1 - (self.dip - 45) / 45 if self.dip > 45 else 1.0
        thrust = 1 - abs(self.rake - 90) / 90 if 0 <= self.rake <= 180 else 0.0
        mean_rise = 1.6e-9 * dyne ** (1 / 3) / (1 + 0.1 * steep * thrust)  # eq. A5 to A8
        rise = np.sqrt(np.maximum(1 + slip_variation * self._field(rng, 0.8, pattern), 0.05)) * np.interp(km, [5, 8, 15, 18], [2, 1, 1, 2])[:, None]
        rise *= mean_rise / rise.mean()

        rake = self.rake + rake_variation * self._field(rng)
        north = self.center[0] + np.cos(strike) * (along - self.length / 2) - np.sin(strike) * np.cos(dip) * down[:, None]
        east = self.center[1] + np.sin(strike) * (along - self.length / 2) + np.cos(strike) * np.cos(dip) * down[:, None]
        positions = np.stack([north, east, np.repeat(depth[:, None], self.columns, 1)], -1).reshape(-1, 3)
        moments = (stiffness[:, None] * area * slip).reshape(-1, 1) * moment_tensor(self.strike, self.dip, rake.ravel())

        step = rate_step or float(rise.min()) / 40
        t = np.arange(int(np.ceil(rise.max() / step)) + 2) * step
        rates = slip_rate(t, rise.ravel())
        rates /= rates.sum(1, keepdims=True) * step
        details = dict(slip=slip, rise=rise, rake=rake, times=times, along=along, down=down, hypocenter=start * [self.length, self.width], speed=share, fault=self)
        return Rupture(positions, moments, times.ravel(), rates, step, details=details)


def front_times(speed: np.ndarray, dz: float, dx: float, z: float, x: float) -> np.ndarray:
    """Return when a front that starts at one point reaches every cell of a plane (fast sweeping, Zhao 2005).

    Args:
        speed: Speed of the front in every cell in m/s: rows down, columns along.
        dz: Height of a cell in m.
        dx: Length of a cell in m.
        z: Start, measured down from the upper edge, in m.
        x: Start, measured from the first column's outer edge, in m.

    Returns:
        The times in s, in the shape of `speed`.
    """
    n, m = speed.shape
    zc, xc = (np.arange(n) + 0.5) * dz, (np.arange(m) + 0.5) * dx
    far = np.hypot(zc[:, None] - z, xc[None, :] - x)
    i0, j0 = min(n - 1, int(z / dz)), min(m - 1, int(x / dx))
    near = far <= 3 * max(dz, dx)
    t = np.full((n + 2, m + 2), np.inf)
    t[1:-1, 1:-1][near] = (far / speed[i0, j0])[near]
    slow = 1 / speed
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    diagonals = [np.nonzero((i + j) == d) for d in range(n + m - 1)]
    for _ in range(50):
        before = t.copy()
        for flip_z, flip_x in ((False, False), (True, False), (False, True), (True, True)):
            for a, b in diagonals:
                p, q = (n - 1 - a if flip_z else a), (m - 1 - b if flip_x else b)
                u = np.minimum(t[p, q + 1], t[p + 2, q + 1])
                v = np.minimum(t[p + 1, q], t[p + 1, q + 2])
                s = slow[p, q]
                one = np.minimum(u + dz * s, v + dx * s)
                with np.errstate(invalid="ignore"):
                    root = (1 / dz**2 + 1 / dx**2) * s**2 - ((u - v) / (dz * dx)) ** 2
                    both = (u / dz**2 + v / dx**2 + np.sqrt(np.maximum(root, 0))) / (1 / dz**2 + 1 / dx**2)
                good = np.isfinite(both) & (root > 0) & (both >= np.maximum(u, v))
                t[p + 1, q + 1] = np.minimum(t[p + 1, q + 1], np.where(good, both, one))
        done = np.isfinite(t) & np.isfinite(before)
        if done[1:-1, 1:-1].all() and np.abs(t[1:-1, 1:-1] - before[1:-1, 1:-1]).max() < 1e-9 * t[1:-1, 1:-1].max():
            break
    return t[1:-1, 1:-1]
