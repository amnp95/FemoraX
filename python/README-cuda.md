# femorax-cuda

FemoraX's GPU programs for NVIDIA cards: the GPU solver of
[Femora](https://github.com/GeotechUW/Femora). Install it with Femora:

```
pip install "femora[cuda]" --extra-index-url https://femora.io/whl/
```

Femora then runs models on the GPU when the card is supported, and on the CPU otherwise, with a
message saying why. The wheel holds one program per GPU generation; the package chooses the one
for the card (`python -m femorax_cuda` runs it, `femorax_cuda.select()` says which). The NVIDIA
driver must be version 580 or newer; no CUDA installation is needed.

FemoraX is research software for noncommercial use under OpenSees' terms (the COPYRIGHT file).
