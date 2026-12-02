# Milestone 4 review: findings and a cleanup plan (2026-12-02, for the user's decision)

Milestone 4 (DRM basin, dynamic pile-soil interaction) and the goal's first three parts (activation, multi-node) are
built. As agreed (2026-11-30: "review the code when we reach a milestone"), this is the findings list first; nothing
below is changed until the user picks what to do. Measured on a2285bb (branch `dynamic-relaxation`, 2026-12-02):
src 32,200 lines (physics 10,600, compile 8,200, exec 7,700, io 4,000, solvers 1,100, parallel 250), unit tests
24,300 lines (378 tests), docs 9,000 lines.

## What is in good shape (keep)

- The layering held through the milestone: physics is framework-free (the purity tests pass), Kokkos stays in
  exec/solvers, MPI stays in `src/parallel/` (250 lines) and reaches the solvers only through `solvers::Pieces`.
- Verification: every component against closed forms, OpenSees drivers or system runs; the pieces test compares 9
  models on 2-4 processes with one process, CPU and H200; bit-identity across kernel variants is still tested.
- Determinism survived multi-node: shared equations summed in piece order, every dot product summed in process order.

## Findings (most important first)

1. **Long functions.** `run_model` 712 lines (514 on 2026-11-30: the pieces, activation and relaxation went into it),
   `add_pile_springs` 742 (the hidden spring), `ImplicitStage::run` 459, `check_supported` 293, `compile_model` 293,
   `add_embedded_beam_interfaces` 229. `run_model` now does model preparation (interfaces, the cut), the stage loop,
   the whole explicit stage (both schemes, LTS, mass blocks, the stable-step checks, recorders) and the actions.
   *Proposal:* split `run_model` with no behaviour change: preparation (interfaces, pieces), an `ExplicitStage` class
   beside `ImplicitStage`, the actions (material stage, activation, loadConst, setTime), the stage loop. Guard: the
   full check bit for bit, the stored OpenSees comparisons unchanged.
2. **Shelved code in the main path.** Local time stepping (shelved 2026-11-26) has 57 references inside
   `explicit_analysis.cpp`; FemoraX's pile spring (hidden 2026-11-28) is about 3,900 lines of src (pile_setup, pile_table,
   pile_slice, pile_patch, physics/interfaces) and 7,600 lines of tests (11 files). *Decision for the user:* keep each as a developer option
   behind one call and its own files (the default), move it to a branch, or delete it.
3. **Developer switches in the app.** `FEMORAX_STATIC_RELAXATION` is redundant since schema 1.14 is read (its comment
   says "until schema 1.14 is read"; the converter has `--relaxation`): remove. `FEMORAX_ACTIVATE_AFTER` and
   `FEMORAX_PILE_CONNECT_AFTER` go when schema 1.16 is read (waiting for the text's approval). `FEMORAX_PILE_SPRING`
   follows decision 2.
4. **Study code in the unit tests.** 40 disabled study tests (the pile studies, LTS timing, truth references) and about
   60 environment switches live in `femorax_unit_tests`. *Proposal:* move them to a separate `femorax_studies` target
   (built, not run by ctest), each with the log folder it produced; the unit binary keeps only tests that run.
5. **`io/model_reader.cpp` is 2,111 lines** for every schema part. *Proposal:* one file per group (nodes and elements,
   materials and sections, constraints, damping, patterns and series, recorders, process, interfaces), the rules and
   fixtures unchanged.
6. **docs/design.md is 5,193 lines and handoff.md 2,277:** a dated log more than a design. *Proposal:* design.md
   becomes the current design (decisions, contracts, the numbers that justify them: about 1,000 lines);
   the dated study and step records move to `docs/log/` by subject (piles, LTS, damping, beams, multi-node); handoff.md
   keeps only the current state and the owed items.
7. **Multi-node limits (not bugs, known):** every process reads the whole model file; reductions are an `Allgather` of
   one value per process (deterministic, cost grows with the process count); recorders are gathered to one process
   (int counts: a single gather is limited to 2^31 values, whole-domain recorders of very large models need parallel
   HDF5); the cutter bisects coordinates without minimizing borders; the exchange is not overlapped with interior work.
   Each is to be revisited when the two-node numbers (owed) or a large model show it.
8. **Correctness items open:** todo 24 (CentralDifference with Rayleigh stiffness damping on solids is unstable; refuse
   or give the stable step the damping's limit: the user's decision); static stages with exact ties need relaxation (no
   multigrid yet; the long-term static solver).

## Proposed order (after the user's choice)

(a) Finding 3 (small); (b) finding 1 (`run_model` split, `ExplicitStage`); (c) decision 2 carried out; (d) finding 4;
(e) finding 5; (f) finding 6. Each one commit, each with the full check, no behaviour change. The new design work
(stages by purpose, the direct export) waits until (b) is done, since both touch `run_model`.
