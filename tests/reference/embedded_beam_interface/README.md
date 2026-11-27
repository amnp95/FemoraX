# OpenSees' embedded beam interface on FemoraX's shaking test

The comparison of FemoraX's pile-soil spring with the interface Femora writes for OpenSees
(`EmbeddedBeamSolidInterface`: `generateInterfacePoints -gPenalty -shape circle -nP 8 -nL 10
-penaltyParam 1e12`, OpenSees' `EmbeddedBeamInterfaceP`), on the model of
`tests/unit/test_pile_shake.cpp` (the 7 m box, one pile, the 0.5 s base pulse; docs/design.md,
"Against OpenSees' embedded beam interface").

    make_tcl.py el7 7 7 1.0 0 1e-3 1.2        # elastic clay, 1 m bricks, Newmark at 1e-3 s
    make_tcl.py pl7 7 7 1.0 1 1e-3 1.2        # yielding clay (PressureIndependMultiYield)
    build/reference-vista/OpenSees.sh el7.tcl
    peaks.py el7_disp.txt                     # the head's peak and the largest moment

Not part of the regular check (OpenSees runs for minutes); the results are recorded in
docs/design.md.
