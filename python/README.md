# FemoraX

FemoraX is the finite element solver behind [Femora](https://github.com/GeotechUW/Femora).
Femora builds a model of soil, piles and structures; FemoraX runs it on all the cores
of a CPU (this package) or on a GPU, and writes VTKHDF results that Femora reads.

Most users install it through Femora:

```bash
pip install femora
```

which installs this package too. It holds a ready `femorax` program for the machine,
built with OpenMP, so nothing is compiled during installation. On its own:

```bash
pip install femorax
femorax --version
femorax run model.femorax.h5
```

By default a run uses every core; set `OMP_NUM_THREADS` to use fewer. Runs on several
nodes (MPI) need a build from source on the cluster.

## License

FemoraX includes code derived from OpenSees and is distributed under OpenSees' terms:
free for noncommercial educational, research and non-profit use. See the `COPYRIGHT`
file in this distribution.
