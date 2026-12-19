# Continuum-certified slice-selective SU(2) pulses: checker and certified (T, E) frontier

Public materials for the Physics Commons problem "Continuum-certified slice-selective broadband and B1+-robust universal SU(2) spin-control pulses".

## Problem in brief

A piecewise-constant complex RF pulse `Omega(t) = Omega_x(t) + i Omega_y(t)` of duration `T` on `N` uniform slices (`16 <= N <= 512`) drives the rotating-frame propagator

    dU/dt = -(i/2) [ lam * Omega_x sigma_x + lam * Omega_y sigma_y + Delta * sigma_z ] U,    U(0) = I

in normalized units (`Omega_max = 1`). A pulse is admissible for `rx90` or `rx180` if it satisfies all of:

1. `|Omega_k| <= 1` for every slice.
2. `|Omega_{k+1} - Omega_k| / dt <= 10`.
3. `Omega_0 = Omega_{N-1} = 0`.
4. Passband: `F_gate >= 0.997` over the closed box `Delta in [-0.55, 0.55]`, `lam in [0.85, 1.15]`.
5. Stopband: `F_z >= 0.995` over both closed boxes `|Delta| in [1.30, 3.20]`, `lam in [0.85, 1.15]`.

The RF energy is `E = sum_k |Omega_k|^2 dt`. A certified point `(T', E')` strictly dominates `(T, E)` for the same target if `T' <= T` and `E' <= E` with at least one strict inequality. All numeric limits are in `spec.json` and are read by `checker.py`.

## Certifier

`checker.py` propagates the exact SU(2) quaternion per slice (closed-form Rodrigues rotation) with analytic derivatives with respect to `Delta` and `lam`. It certifies each box by adaptive branch-and-bound, bounding the second-order remainder with `L_Delta = T/2` and `L_lam = (1/2) sum_k |Omega_k| dt`, and subtracts a `1e-10` float64 safety margin from every cell lower bound. `--self-test` cross-checks the propagator against `scipy.linalg.expm` and the Jacobians against finite differences.

## Verify

Requires Python 3 with `numpy` (`scipy` only for `--self-test`).

    python checker.py --self-test
    python checker.py --spec spec.json --frontier frontier/frontier_summary.json
    python checker.py --spec spec.json --pulse frontier/rx90_T31_N128.json

`--frontier` re-certifies every waveform listed in `frontier/frontier_summary.json`, checks each file's SHA-256, checks that the stored energy, duration, `N`, peak amplitude, slew and fidelities match the live result, and fails on any duplicate or mutually dominated point. A passing run ends with `ALL CERTIFIED`. A waveform file is JSON of the form `{"target": "rx90" | "rx180", "T": <number>, "ox": [...], "oy": [...]}`.

## Certified frontier

Every point below is hardware-admissible and continuum-certified by `checker.py`. `Fp` is the certified minimum passband fidelity and `Fs` the certified minimum stopband `F_z`. Each point is the lowest-energy certified waveform found at its duration, and the list contains only mutually nondominated points.

| target | T | E | N | Fp | Fs | max slew |
|---|---|---|---|---|---|---|
| rx90 | 30 | 17.3168 | 128 | 0.9972878 | 0.9952436 | 3.8205 |
| rx90 | 31 | 15.8879 | 128 | 0.9972726 | 0.9953822 | 2.9433 |
| rx90 | 38 | 15.1785 | 160 | 0.9972931 | 0.9952858 | 2.9791 |
| rx90 | 44 | 13.2827 | 160 | 0.9973901 | 0.9950219 | 2.9583 |
| rx180 | 34 | 16.1353 | 160 | 0.9972020 | 0.9952342 | 2.5935 |
| rx180 | 36 | 15.7559 | 160 | 0.9972892 | 0.9951023 | 1.1219 |
| rx180 | 40 | 15.6389 | 160 | 0.9972893 | 0.9953584 | 1.1842 |
| rx180 | 42 | 12.6196 | 160 | 0.9970123 | 0.9950343 | 0.8063 |
| rx180 | 46 | 12.5860 | 160 | 0.9972797 | 0.9953081 | 1.2896 |

These points are an upper bound on the frontier, not a claim of optimality. Pulses were found with symmetric (time-reversal) parametrizations and gradient-based energy descent; a waveform that certifies at lower `E` for the same or shorter `T` is a valid improvement.

## License

Code (`checker.py`) is released under Apache-2.0 (see `LICENSE`). Waveform files, `spec.json` and this text are released under CC BY 4.0.
