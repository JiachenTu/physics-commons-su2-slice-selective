# Continuum-certified slice-selective SU(2) pulses: checker and certified (T, E) frontier

Public materials for the Physics Commons problem "Continuum-certified slice-selective broadband and B1+-robust universal SU(2) spin-control pulses" (https://github.com/OpenRSI-Foundation/physics-commons/issues/1443).

## Problem in brief

A piecewise-constant complex RF pulse `Omega(t) = Omega_x(t) + i Omega_y(t)` of duration `T` on `N` uniform slices (`16 <= N <= 512`, `dt = T/N`) drives the rotating-frame propagator

    dU/dt = -(i/2) [ lam * Omega_x sigma_x + lam * Omega_y sigma_y + Delta * sigma_z ] U,    U(0) = I

in normalized units (`Omega_max = 1`). Write `U = q0 I - i (q1 sigma_x + q2 sigma_y + q3 sigma_z)` with the unit quaternion `q`. The two figures of merit are

- `F_gate = |<q_target, q>|` (equal to `|Tr(U_target^H U)| / 2`), with `q_target = (cos(pi/4), sin(pi/4), 0, 0)` for `rx90` and `(0, 1, 0, 0)` for `rx180`;
- `F_z = |U_00| = sqrt(q0^2 + q3^2)`. `F_z >= 0.995` means the out-of-slice transverse excitation `|M_xy| = 2 F_z sqrt(1 - F_z^2)` is at most `0.199`.

A pulse is admissible for `rx90` or `rx180` if all of the following hold exactly:

1. `|Omega_k| <= 1` for every slice.
2. `|Omega_{k+1} - Omega_k| / dt <= 10`. At every `N` used here this limit does not bind; it can only bind when `N > 5T`.
3. Zero end slices: `Omega_0 = Omega_{N-1} = 0`.
4. Passband: `F_gate >= 0.997` over the closed box `Delta in [-0.55, 0.55]`, `lam in [0.85, 1.15]`.
5. Stopband: `F_z >= 0.995` over both closed boxes `|Delta| in [1.30, 3.20]`, `lam in [0.85, 1.15]`.

The RF energy is `E = sum_k |Omega_k|^2 dt`. All numeric limits are in `spec.json`, which `checker.py` pins by SHA-256 and refuses to run without.

## Acceptance criterion

A certified candidate `(T', E')` improves a reference point `(T, E)` of the same target if

- `T' <= T` and `E' <= E - 0.1`, or
- `T' <= T - 0.5` and `E' <= E`.

The margins (`min_delta_E = 0.1`, `min_delta_T = 0.5` in `spec.json`) exclude trivial improvements: keeping a reference waveform and shrinking `T` by a tiny factor lowers both `T` and `E` slightly, but also shifts the effective `(Delta, lam)` boxes. `python checker.py --spec spec.json --pulse <file>.json --frontier frontier/frontier_summary.json` reports which reference points a candidate improves and exits 0 only if the candidate is certified and improves at least one.

## Certifier

`checker.py` propagates the exact SU(2) quaternion per slice (closed-form Rodrigues rotation) with analytic derivatives with respect to `Delta` and `lam`. Each box is certified by adaptive branch-and-bound. Because the interaction-picture propagator is unitary, the second-order remainder on a cell is bounded by `0.5 * (L_Delta h_Delta + L_lam h_lam)^2` with `L_Delta = T/2`, `L_lam = (1/2) sum_k |Omega_k| dt` and cell half-widths `h`. The bound is rigorous in exact arithmetic. It is evaluated in IEEE-754 float64 with a `1e-10` safety allowance subtracted from every cell lower bound; there is no interval arithmetic. `--self-test` cross-checks the propagator against `scipy.linalg.expm` and the Jacobians against finite differences.

Tested with Python 3.12, numpy 2.5.5, scipy 1.18.1 (scipy is only needed for `--self-test`).

## Verify

    python checker.py --self-test
    python checker.py --spec spec.json --frontier frontier/frontier_summary.json
    python checker.py --spec spec.json --pulse frontier/rx90_T31_N128.json
    python checker.py --spec spec.json --pulse <candidate>.json --frontier frontier/frontier_summary.json

`--frontier` re-certifies every waveform listed in `frontier/frontier_summary.json`, checks each file's SHA-256 and the summary's `spec_sha256`, checks that the stored values match the live result, and fails on any duplicate or mutually dominated point. A passing run ends with `ALL CERTIFIED`. A waveform file is JSON of the form `{"target": "rx90" | "rx180", "T": <number>, "ox": [...], "oy": [...]}`.

## Certified frontier

Every point below is hardware-admissible and continuum-certified by `checker.py`: `inf F_gate >= 0.997` over the passband box and `inf F_z >= 0.995` over both stopband boxes. The columns `min sampled F_gate` and `min sampled F_z` are the smallest values found at the evaluated branch-and-bound cell centers. They are upper bounds on the true infima, so they are not themselves certified minima; the certified guarantee is the pair of thresholds above (`certified_pass_lb` and `certified_stop_lb` in `frontier_summary.json`). Each point is the lowest-energy certified waveform found at its duration, and the list contains only mutually nondominated points.

| target | T | E | N | min sampled F_gate | min sampled F_z | max slew |
|---|---|---|---|---|---|---|
| rx90 | 30 | 17.3168 | 128 | 0.9972878 | 0.9952436 | 3.8205 |
| rx90 | 31 | 15.8879 | 128 | 0.9972726 | 0.9953822 | 2.9433 |
| rx90 | 38 | 15.1785 | 160 | 0.9972931 | 0.9952858 | 2.9791 |
| rx90 | 44 | 13.2827 | 160 | 0.9973901 | 0.9950219 | 2.9583 |
| rx180 | 34 | 16.1353 | 160 | 0.9972020 | 0.9952342 | 2.5935 |
| rx180 | 36 | 15.7559 | 160 | 0.9972892 | 0.9951023 | 1.1219 |
| rx180 | 40 | 15.6389 | 160 | 0.9972893 | 0.9953584 | 1.1842 |
| rx180 | 42 | 12.6196 | 160 | 0.9970123 | 0.9950343 | 0.8063 |

These points are an upper bound on the frontier: the true frontier lies on or below them. Pulses were found with symmetric (time-reversal) parametrizations and gradient-based energy descent.

## License

Code (`checker.py`) is released under Apache-2.0 (see `LICENSE`). Waveform files, `spec.json` and the documentation are released under CC BY 4.0 (see `DATA_LICENSE.md`).
