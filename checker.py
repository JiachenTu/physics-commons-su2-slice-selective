"""Exact 2nd-Order Dyson Operator-Norm Continuum SU(2) Slice-Selective Spin-Control Certifier
for the Physics Commons SU(2) slice-selective pulse problem.

Verifies a piecewise-constant complex RF control pulse Omega(t) = Omega_x(t) + i*Omega_y(t)
on N uniform slices of width dt = T / N against continuous-time rotating-frame Bloch / SU(2)
dynamics:
    dU/dt = -(i/2) * [lam * Omega_x(t) sigma_x + lam * Omega_y(t) sigma_y + Delta sigma_z] U(t)
with:
    1. Peak amplitude limit: |Omega_k| <= Omega_max (normalized Omega_max = 1.0)
    2. Slew-rate limit: |Omega_{k+1} - Omega_k| <= S_max * dt
    3. Zero end slices: Omega_0 = Omega_{N-1} = 0 (exact)
    4. Continuous 2D Passband universal SU(2) gate certification over
       B_pass = [-Delta_pass, +Delta_pass] x [1 - lam_delta, 1 + lam_delta]:
           inf_{(Delta, lam) in B_pass} F_gate(U(T; Delta, lam), U_target) >= 1 - eps_pass,
       where F_gate(U, V) = 0.5 * |Tr(V^H U)| = |<q_target, q>|.
    5. Continuous 2D Dual-Stopband longitudinal preservation certification over
       B_stop^- = [-Delta_stop_max, -Delta_stop_min] x [1 - lam_delta, 1 + lam_delta] and
       B_stop^+ = [+Delta_stop_min, +Delta_stop_max] x [1 - lam_delta, 1 + lam_delta]:
           inf_{(Delta, lam) in B_stop^+-} F_z(U(T; Delta, lam)) >= 1 - eps_stop,
       where F_z(U) = |U_00| = sqrt(q_0^2 + q_3^2) (exact longitudinal z-axis return, suppressing
       out-of-slice transverse excitation |M_xy| = 2 * sqrt((q_1^2+q_2^2)*(q_0^2+q_3^2))).

Both certificates use adaptive branch-and-bound over (Delta, lam) cells. The interaction-picture
propagator is unitary, so the second-order Taylor remainder of U satisfies
    ||R_2||_op <= 0.5 * (L_Delta * h_Delta + L_lam * h_lam)^2,
where L_Delta = T / 2, L_lam = 0.5 * sum_k |Omega_k| * dt, and h_* are the cell half-widths.
Projecting onto the cell-centre direction gives the one-sided lower bound on a cell
    F(c + d) >= F(c) - |dF/dDelta(c)| h_Delta - |dF/dlam(c)| h_lam
                - 0.5 * (L_Delta * h_Delta + L_lam * h_lam)^2,
with exact analytic first derivatives at the cell centre. The bound is rigorous in exact
arithmetic; it is evaluated in IEEE-754 float64 with a 1e-10 safety allowance subtracted from
each cell lower bound (no interval arithmetic).

spec.json is pinned by SHA-256 (SPEC_SHA256 below); --pulse and --frontier refuse any other spec.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SPEC_SHA256 = "472a5bc1dbdc98d1386d832924014405bfd09b2b40809dee2649280efd4a1015"


def _qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
        p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
        p0 * q2 + p2 * q0 + p3 * q1 - p1 * q3,
        p0 * q3 + p3 * q0 + p1 * q2 - p2 * q1,
    ], axis=-1)


def propagate_su2_batch(ox: np.ndarray, oy: np.ndarray, dt: float, deltas: np.ndarray, lams: np.ndarray):
    """Exact closed-form quaternion / SU(2) Rodrigues propagation for M (Delta, lam) points."""
    M = len(deltas)
    q0 = np.ones(M, dtype=np.float64)
    q1 = np.zeros(M, dtype=np.float64)
    q2 = np.zeros(M, dtype=np.float64)
    q3 = np.zeros(M, dtype=np.float64)

    half_dt = 0.5 * dt
    for k in range(len(ox)):
        wx = lams * ox[k]
        wy = lams * oy[k]
        wz = deltas
        wnorm = np.sqrt(wx * wx + wy * wy + wz * wz)
        ang = wnorm * half_dt
        c = np.cos(ang)
        s_over_w = np.where(wnorm > 1e-12, np.sin(ang) / np.where(wnorm > 1e-12, wnorm, 1.0), half_dt)
        p0 = c
        p1 = s_over_w * wx
        p2 = s_over_w * wy
        p3 = s_over_w * wz
        r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
        r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
        r2 = p0 * q2 + p2 * q0 + p3 * q1 - p1 * q3
        r3 = p0 * q3 + p3 * q0 + p1 * q2 - p2 * q1
        q0, q1, q2, q3 = r0, r1, r2, r3
    return np.stack([q0, q1, q2, q3], axis=-1)


def propagate_su2_quat_and_jac(
    ox: np.ndarray, oy: np.ndarray, dt: float, deltas: np.ndarray, lams: np.ndarray
):
    """Exact analytical SU(2) quaternion propagation returning Q, dQ/dDelta, and dQ/dlam (M, 4)."""
    M = len(deltas)
    Q = np.zeros((M, 4), dtype=np.float64)
    Q[:, 0] = 1.0
    dQ_dD = np.zeros((M, 4), dtype=np.float64)
    dQ_dL = np.zeros((M, 4), dtype=np.float64)
    half_dt = 0.5 * dt

    for k in range(len(ox)):
        wx = lams * ox[k]
        wy = lams * oy[k]
        wz = deltas
        wn = np.sqrt(wx * wx + wy * wy + wz * wz)
        sw = np.where(wn > 1e-9, wn, 1.0)
        ang = wn * half_dt
        c = np.cos(ang)
        s = np.sin(ang)
        sinc_a = np.where(wn > 1e-9, s / sw, half_dt * (1.0 - ang * ang / 6.0))
        alpha = np.where(wn > 1e-6, (half_dt * c * sw - s) / (sw ** 3), -(half_dt ** 3) / 3.0)
        P = np.stack([c, sinc_a * wx, sinc_a * wy, sinc_a * wz], axis=-1)

        dP_dD = np.stack([
            -half_dt * sinc_a * wz,
            alpha * wz * wx,
            alpha * wz * wy,
            sinc_a + alpha * wz * wz,
        ], axis=-1)
        wxy = ox[k] * wx + oy[k] * wy
        dP_dL = np.stack([
            -half_dt * sinc_a * wxy,
            sinc_a * ox[k] + alpha * wxy * wx,
            sinc_a * oy[k] + alpha * wxy * wy,
            alpha * wxy * wz,
        ], axis=-1)

        dQ_dD = _qmul(dP_dD, Q) + _qmul(P, dQ_dD)
        dQ_dL = _qmul(dP_dL, Q) + _qmul(P, dQ_dL)
        Q = _qmul(P, Q)

    return Q, dQ_dD, dQ_dL


def propagate_su2_with_param_jac(
    ox: np.ndarray, oy: np.ndarray, dt: float, deltas: np.ndarray, lams: np.ndarray, q_target: np.ndarray
):
    """Exact analytical SU(2) propagation returning g = <q_target, Q>, dg/dDelta, and dg/dlam."""
    Q, dQ_dD, dQ_dL = propagate_su2_quat_and_jac(ox, oy, dt, deltas, lams)
    return Q @ q_target, dQ_dD @ q_target, dQ_dL @ q_target


def fidelity_to_target(Q: np.ndarray, q_target: np.ndarray) -> np.ndarray:
    """Passband universal SU(2) gate fidelity F(U, V) = 0.5 * |Tr(V^H U)| = |<q_target, q>|."""
    return np.abs(Q @ q_target)


def stopband_z_fidelity(Q: np.ndarray) -> np.ndarray:
    """Stopband longitudinal preservation fidelity F_z(U) = |U_00| = sqrt(q_0^2 + q_3^2)."""
    return np.hypot(Q[:, 0], Q[:, 3])


def _certify_box(
    ox: np.ndarray,
    oy: np.ndarray,
    dt: float,
    d_lo: float,
    d_hi: float,
    l_lo: float,
    l_hi: float,
    L_delta: float,
    L_lam: float,
    target_f: float,
    q_target: np.ndarray | None,
    nd0: int,
    nl0: int,
    max_subdiv: int,
    max_cells: int,
    return_top_k: int,
    safety_margin: float = 1e-10,
) -> dict:
    d_edges = np.linspace(d_lo, d_hi, nd0 + 1)
    l_edges = np.linspace(l_lo, l_hi, nl0 + 1)
    d0 = 0.5 * (d_edges[:-1] + d_edges[1:])
    l0 = 0.5 * (l_edges[:-1] + l_edges[1:])
    dd0 = 0.5 * (d_edges[1] - d_edges[0])
    dl0 = 0.5 * (l_edges[1] - l_edges[0])
    D, L = np.meshgrid(d0, l0, indexing="ij")
    c_d = D.ravel()
    c_l = L.ravel()
    h_d = np.full_like(c_d, dd0)
    h_l = np.full_like(c_l, dl0)

    min_center_f = 1.0
    min_certified_lb = 1.0
    worst_point = (0.5 * (d_lo + d_hi), 0.5 * (l_lo + l_hi))
    worst_candidates = []
    certified = False
    total_evals = 0

    for depth in range(max_subdiv):
        if len(c_d) == 0:
            break
        total_evals += len(c_d)
        Q, dQ_dD, dQ_dL = propagate_su2_quat_and_jac(ox, oy, dt, c_d, c_l)
        if q_target is not None:
            g = Q @ q_target
            F = np.abs(g)
            dg_d = dQ_dD @ q_target
            dg_l = dQ_dL @ q_target
            # Exact Cauchy-Schwarz projection onto unit vector sign(g) * q_target
            margin = np.abs(dg_d) * h_d + np.abs(dg_l) * h_l + 0.5 * (L_delta * h_d + L_lam * h_l) ** 2
        else:
            # Exact Cauchy-Schwarz projection onto unit vector u = (q0, 0, 0, q3) / F_z:
            # F_z(c+d) >= Re(u^H z(c+d)) >= F_z(c) - |dF_z/dD| h_D - |dF_z/dL| h_L - 0.5 * r^2
            F = np.hypot(Q[:, 0], Q[:, 3])
            safe_F = np.where(F > 1e-12, F, 1.0)
            u0 = np.where(F > 1e-12, Q[:, 0] / safe_F, 1.0)
            u3 = np.where(F > 1e-12, Q[:, 3] / safe_F, 0.0)
            dF_d = u0 * dQ_dD[:, 0] + u3 * dQ_dD[:, 3]
            dF_l = u0 * dQ_dL[:, 0] + u3 * dQ_dL[:, 3]
            margin = np.abs(dF_d) * h_d + np.abs(dF_l) * h_l + 0.5 * (L_delta * h_d + L_lam * h_l) ** 2

        lb = F - margin - safety_margin
        idx_min = int(np.argmin(F))
        if float(F[idx_min]) < min_center_f:
            min_center_f = float(F[idx_min])
            worst_point = (float(c_d[idx_min]), float(c_l[idx_min]))
        if return_top_k > 0:
            order = np.argsort(F if float(F[idx_min]) < target_f else lb)[:return_top_k]
            worst_candidates = [(float(c_d[i]), float(c_l[i])) for i in order]
        if float(F[idx_min]) < target_f:
            certified = False
            break
        unresolved = lb < target_f
        if np.any(~unresolved):
            min_certified_lb = min(min_certified_lb, float(np.min(lb[~unresolved])))
        if not np.any(unresolved):
            certified = True
            break
        if depth == max_subdiv - 1:
            certified = False
            break
        ud, ul, uhd, uhl = c_d[unresolved], c_l[unresolved], 0.5 * h_d[unresolved], 0.5 * h_l[unresolved]
        if 4 * len(ud) > max_cells:
            certified = False
            break
        c_d = np.concatenate([ud - uhd, ud - uhd, ud + uhd, ud + uhd])
        c_l = np.concatenate([ul - uhl, ul + uhl, ul - uhl, ul + uhl])
        h_d = np.concatenate([uhd, uhd, uhd, uhd])
        h_l = np.concatenate([uhl, uhl, uhl, uhl])

    res = {
        "certified": bool(certified),
        "min_center_fidelity": round(min_center_f, 7),
        "min_certified_lb": round(min_certified_lb, 7) if certified else None,
        "worst_point": [round(worst_point[0], 5), round(worst_point[1], 5)],
        "cells_evaluated": total_evals,
    }
    if return_top_k > 0:
        res["worst_candidates"] = worst_candidates
    return res


def extract_pulse(sub: dict, axis: str, n_min: int = 16, n_max: int = 512) -> tuple[np.ndarray, np.ndarray, float]:
    """Validate the JSON types before converting pulse values to float64."""
    if not isinstance(sub, dict) or not isinstance(sub.get(axis), dict):
        raise ValueError(f"Missing '{axis}' object")
    entry = sub[axis]
    # Exact types exclude JSON booleans, which Python represents as a subclass of int.
    if type(entry.get("T")) not in (int, float):
        raise ValueError(f"{axis} T must be a JSON number")
    T = float(entry["T"])
    if not np.isfinite(T) or T <= 0.0:
        raise ValueError(f"{axis} T must be finite and positive")
    for key in ("ox", "oy"):
        values = entry.get(key)
        if not isinstance(values, list) or not n_min <= len(values) <= n_max:
            raise ValueError(f"{axis} {key} must be a JSON array of length {n_min} to {n_max}")
        if any(type(value) not in (int, float) for value in values):
            raise ValueError(f"{axis} {key} entries must be JSON numbers")
    if len(entry["ox"]) != len(entry["oy"]):
        raise ValueError(f"{axis} ox and oy must have equal lengths")
    ox = np.asarray(entry["ox"], dtype=np.float64)
    oy = np.asarray(entry["oy"], dtype=np.float64)
    if not (np.all(np.isfinite(ox)) and np.all(np.isfinite(oy))):
        raise ValueError(f"{axis} ox and oy must be finite")
    return ox, oy, T


def verify_pulse(
    ox: np.ndarray,
    oy: np.ndarray,
    T: float,
    target_axis: str = "rx90",
    delta_max: float = 0.55,
    lam_delta: float = 0.15,
    omega_max: float = 1.0,
    slew_max: float = 10.0,
    eps: float = 3e-3,
    stop_delta_min: float = 1.30,
    stop_delta_max: float = 3.20,
    eps_stop: float = 5e-3,
    max_subdiv: int = 11,
    max_cells: int = 350000,
    return_top_k: int = 0,
    safety_margin: float = 1e-10,
) -> dict:
    ox = np.asarray(ox, dtype=np.float64).ravel()
    oy = np.asarray(oy, dtype=np.float64).ravel()
    N = len(ox)
    assert N >= 8 and len(oy) == N and T > 0
    dt = float(T) / N

    q_target = {
        "rx90": np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0, 0.0]),
        "rx180": np.array([0.0, 1.0, 0.0, 0.0]),
    }[target_axis]

    amp = np.sqrt(ox * ox + oy * oy)
    max_amp = float(np.max(amp))
    slew = np.sqrt(np.diff(ox) ** 2 + np.diff(oy) ** 2) / dt
    max_slew = float(np.max(slew))
    end_err = float(max(amp[0], amp[-1]))
    energy = float(np.sum(amp * amp) * dt)

    hw_ok = (max_amp <= omega_max) and (max_slew <= slew_max) and (end_err == 0.0)
    L_delta = 0.5 * float(T)
    L_lam = 0.5 * float(np.sum(amp) * dt)

    pass_res = _certify_box(
        ox, oy, dt, -delta_max, delta_max, 1.0 - lam_delta, 1.0 + lam_delta,
        L_delta, L_lam, 1.0 - eps, q_target,
        nd0=48, nl0=20, max_subdiv=max_subdiv, max_cells=max_cells, return_top_k=return_top_k,
        safety_margin=safety_margin,
    )
    total_evals = pass_res["cells_evaluated"]
    stop_ok = True
    min_stop_f = 1.0
    min_stop_lb = 1.0
    worst_stop_pt = [0.0, 1.0]
    stop_cands = []

    if stop_delta_max > stop_delta_min > 0.0:
        for s_lo, s_hi in [(-stop_delta_max, -stop_delta_min), (stop_delta_min, stop_delta_max)]:
            sr = _certify_box(
                ox, oy, dt, s_lo, s_hi, 1.0 - lam_delta, 1.0 + lam_delta,
                L_delta, L_lam, 1.0 - eps_stop, None,
                nd0=48, nl0=16, max_subdiv=max_subdiv, max_cells=max_cells, return_top_k=return_top_k,
                safety_margin=safety_margin,
            )
            total_evals += sr["cells_evaluated"]
            if not sr["certified"]:
                stop_ok = False
            elif sr["min_certified_lb"] is not None:
                min_stop_lb = min(min_stop_lb, sr["min_certified_lb"])
            if sr["min_center_fidelity"] < min_stop_f:
                min_stop_f = sr["min_center_fidelity"]
                worst_stop_pt = sr["worst_point"]
            if return_top_k > 0:
                stop_cands.extend(sr.get("worst_candidates", []))

    out = {
        "hardware_ok": bool(hw_ok),
        "passband_certified": bool(pass_res["certified"]),
        "stopband_certified": bool(stop_ok),
        "continuum_certified": bool(hw_ok and pass_res["certified"] and stop_ok),
        "energy": round(energy, 6),
        "duration_T": round(float(T), 6),
        "N": N,
        "max_amp": round(max_amp, 6),
        "max_slew": round(max_slew, 6),
        "end_err": round(end_err, 9),
        "min_sampled_pass_fidelity": pass_res["min_center_fidelity"],
        "certified_pass_lb": pass_res["min_certified_lb"],
        "worst_point": pass_res["worst_point"],
        "min_sampled_stop_fidelity": round(min_stop_f, 7),
        "certified_stop_lb": round(min_stop_lb, 7) if stop_ok else None,
        "worst_stop_point": worst_stop_pt,
        "L_delta": round(L_delta, 4),
        "L_lam": round(L_lam, 4),
        "cells_evaluated": total_evals,
    }
    if return_top_k > 0:
        out["worst_candidates"] = pass_res.get("worst_candidates", [])
        out["worst_stop_candidates"] = stop_cands
    return out


def _spec_kwargs(spec: dict) -> dict:
    return dict(
        delta_max=float(spec["delta_max"]), lam_delta=float(spec["lam_delta"]),
        omega_max=float(spec["omega_max"]), slew_max=float(spec["slew_max"]),
        eps=float(spec["eps"]), stop_delta_min=float(spec["stop_delta_min"]),
        stop_delta_max=float(spec["stop_delta_max"]), eps_stop=float(spec["eps_stop"]),
        max_subdiv=int(spec.get("max_subdiv", 11)), max_cells=int(spec.get("max_cells", 350000)),
        safety_margin=float(spec.get("safety_margin", 1e-10)),
    )


def _verify_file(spec: dict, path, target: str | None = None) -> dict:
    rec = json.loads(Path(path).read_text())
    file_tgt = rec.get("target")
    if target is not None and file_tgt is not None and target != file_tgt:
        raise ValueError(f"target mismatch: expected {target!r}, file has {file_tgt!r}")
    tgt = target or file_tgt
    if tgt not in ("rx90", "rx180"):
        raise ValueError("target must be rx90 or rx180")
    ox, oy, T = extract_pulse({tgt: rec}, tgt, int(spec.get("n_min", 16)), int(spec.get("n_max", 512)))
    ver = verify_pulse(ox, oy, T, target_axis=tgt, **_spec_kwargs(spec))
    ver["target"] = tgt
    return ver


def _self_test() -> None:
    sample = {"T": 1, "ox": [0] * 16, "oy": [0.0] * 16}
    extract_pulse({"rx90": sample}, "rx90")
    for key in ("T", "ox", "oy"):
        for invalid in (True, "1", None, [1], float("inf")):
            value = invalid if key == "T" else [invalid] + sample[key][1:]
            try:
                extract_pulse({"rx90": {**sample, key: value}}, "rx90")
            except ValueError:
                continue
            raise AssertionError(f"Accepted invalid {key} value {invalid!r}")
    print("Pulse JSON schema checks passed")

    from scipy.linalg import expm
    rng = np.random.default_rng(42)
    ox_t = rng.uniform(-1, 1, 16)
    oy_t = rng.uniform(-1, 1, 16)
    dt_t = 0.25
    deltas_t = np.array([-2.2, -0.5, 0.0, 0.6, 2.4])
    lams_t = np.array([0.85, 0.92, 1.0, 1.08, 1.15])
    Q = propagate_su2_batch(ox_t, oy_t, dt_t, deltas_t, lams_t)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    max_err = 0.0
    max_fz_err = 0.0
    for m in range(len(deltas_t)):
        U = I2.copy()
        for k in range(len(ox_t)):
            H = 0.5 * (lams_t[m] * ox_t[k] * sx + lams_t[m] * oy_t[k] * sy + deltas_t[m] * sz)
            U = expm(-1j * H * dt_t) @ U
        U_q = Q[m, 0] * I2 - 1j * (Q[m, 1] * sx + Q[m, 2] * sy + Q[m, 3] * sz)
        max_err = max(max_err, float(np.linalg.norm(U - U_q)))
        max_fz_err = max(max_fz_err, abs(abs(U[0, 0]) - float(np.hypot(Q[m, 0], Q[m, 3]))))
    print(f"SU(2) quaternion vs expm max_err={max_err:.3e}, F_z max_err={max_fz_err:.3e}")
    assert max_err < 1e-13 and max_fz_err < 1e-14

    qt = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0, 0.0])
    g0, gd, gl = propagate_su2_with_param_jac(ox_t, oy_t, dt_t, deltas_t, lams_t, qt)
    h = 1e-7
    gd_fd = (propagate_su2_with_param_jac(ox_t, oy_t, dt_t, deltas_t + h, lams_t, qt)[0] -
             propagate_su2_with_param_jac(ox_t, oy_t, dt_t, deltas_t - h, lams_t, qt)[0]) / (2.0 * h)
    gl_fd = (propagate_su2_with_param_jac(ox_t, oy_t, dt_t, deltas_t, lams_t + h, qt)[0] -
             propagate_su2_with_param_jac(ox_t, oy_t, dt_t, deltas_t, lams_t - h, qt)[0]) / (2.0 * h)
    jac_err = max(float(np.max(np.abs(gd - gd_fd))), float(np.max(np.abs(gl - gl_fd))))
    # Also verify F_z analytical Jacobian against FD
    Q0, dQd, dQl = propagate_su2_quat_and_jac(ox_t, oy_t, dt_t, deltas_t, lams_t)
    F0 = np.hypot(Q0[:, 0], Q0[:, 3])
    dFd = (Q0[:, 0] * dQd[:, 0] + Q0[:, 3] * dQd[:, 3]) / F0
    dFl = (Q0[:, 0] * dQl[:, 0] + Q0[:, 3] * dQl[:, 3]) / F0
    dFd_fd = (stopband_z_fidelity(propagate_su2_batch(ox_t, oy_t, dt_t, deltas_t + h, lams_t)) -
              stopband_z_fidelity(propagate_su2_batch(ox_t, oy_t, dt_t, deltas_t - h, lams_t))) / (2.0 * h)
    dFl_fd = (stopband_z_fidelity(propagate_su2_batch(ox_t, oy_t, dt_t, deltas_t, lams_t + h)) -
              stopband_z_fidelity(propagate_su2_batch(ox_t, oy_t, dt_t, deltas_t, lams_t - h))) / (2.0 * h)
    fz_jac_err = max(float(np.max(np.abs(dFd - dFd_fd))), float(np.max(np.abs(dFl - dFl_fd))))
    print(f"SU(2) Dyson Jacobian vs FD: passband={jac_err:.3e}, stopband_Fz={fz_jac_err:.3e}")
    assert jac_err < 1e-6 and fz_jac_err < 1e-6



def improves_point(t_cand: float, e_cand: float, t_ref: float, e_ref: float, min_dt: float, min_de: float) -> bool:
    """A candidate improves a reference point if it is at least min_de lower in E at no longer T,
    or at least min_dt shorter in T at no higher E."""
    return (t_cand <= t_ref and e_cand <= e_ref - min_de) or (t_cand <= t_ref - min_dt and e_cand <= e_ref)


def _check_spec_hash(spec_path: Path) -> None:
    digest = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    if digest != SPEC_SHA256:
        print(f"FAIL spec.json: sha256 {digest} != pinned {SPEC_SHA256}")
        raise SystemExit(1)


def _load_summary(path: Path) -> dict:
    summ = json.loads(path.read_text())
    if summ.get("spec_sha256") != SPEC_SHA256:
        print(f"FAIL {path.name}: spec_sha256 {summ.get('spec_sha256')} != pinned {SPEC_SHA256}")
        raise SystemExit(1)
    return summ


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Continuum SU(2) slice-selective pulse certifier")
    ap.add_argument("--spec", type=Path, default=None, help="Path to spec.json")
    ap.add_argument("--pulse", type=Path, default=None, help="Waveform JSON {target,T,ox,oy}")
    ap.add_argument("--target", choices=["rx90", "rx180"], default=None)
    ap.add_argument("--frontier", type=Path, default=None, help="frontier/frontier_summary.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        sys.exit(0)
    if args.spec is None:
        ap.error("--spec is required unless --self-test is given")
    _check_spec_hash(args.spec)
    spec = json.loads(args.spec.read_text())

    if args.pulse is not None:
        ver = _verify_file(spec, args.pulse, args.target)
        if args.frontier is None:
            print(json.dumps(ver, indent=2))
            sys.exit(0 if ver["continuum_certified"] else 1)
        summ = _load_summary(args.frontier)
        beaten = [
            {"file": pt["file"], "T": pt["T"], "E": pt["E"]}
            for pt in summ["points"]
            if pt["target"] == ver["target"]
            and improves_point(ver["duration_T"], ver["energy"], float(pt["T"]), float(pt["E"]),
                               float(spec["min_delta_T"]), float(spec["min_delta_E"]))
        ]
        ver["improves_frontier"] = bool(beaten)
        ver["improved_reference_points"] = beaten
        print(json.dumps(ver, indent=2))
        sys.exit(0 if (ver["continuum_certified"] and beaten) else 1)

    if args.frontier is not None:
        summ = _load_summary(args.frontier)
        base = args.frontier.parent
        ok = True
        per_target: dict[str, list] = {"rx90": [], "rx180": []}
        for pt in summ["points"]:
            name = pt.get("file", "<missing file field>")
            if pt.get("target") not in per_target:
                print(f"FAIL {name}: unknown target {pt.get('target')!r}"); ok = False; continue
            f = base / name
            if not f.is_file():
                print(f"FAIL {name}: file not found"); ok = False; continue
            if hashlib.sha256(f.read_bytes()).hexdigest() != pt["sha256"]:
                print(f"FAIL {name}: sha256 mismatch"); ok = False; continue
            try:
                ver = _verify_file(spec, f, pt["target"])
            except ValueError as exc:
                print(f"FAIL {name}: {exc}"); ok = False; continue
            problems = []
            if not ver["hardware_ok"]:
                problems.append("hardware limits violated")
            if not ver["continuum_certified"]:
                problems.append("not continuum-certified")
            if int(pt["N"]) != ver["N"]:
                problems.append(f"N {pt['N']} != {ver['N']}")
            for key in ("max_amp", "max_slew"):
                if abs(float(pt[key]) - float(ver[key])) > 1e-6:
                    problems.append(f"{key} {pt[key]} != {ver[key]}")
            if abs(float(pt["E"]) - ver["energy"]) > 1e-6:
                problems.append(f"E {pt['E']} != {ver['energy']}")
            if abs(float(pt["T"]) - ver["duration_T"]) > 1e-6:
                problems.append(f"T {pt['T']} != {ver['duration_T']}")
            for key in ("min_sampled_pass_fidelity", "min_sampled_stop_fidelity", "certified_pass_lb", "certified_stop_lb"):
                if ver[key] is None or abs(float(pt[key]) - float(ver[key])) > 1e-7:
                    problems.append(f"{key} {pt.get(key)} != {ver[key]}")
            status = "PASS" if not problems else "FAIL"
            print(f"{status} {name}: T={ver['duration_T']} E={ver['energy']} "
                  f"Fp_lb={ver['certified_pass_lb']} Fs_lb={ver['certified_stop_lb']} cells={ver['cells_evaluated']}"
                  + ("" if not problems else " :: " + "; ".join(problems)))
            ok &= not problems
            per_target[pt["target"]].append((float(pt["T"]), float(pt["E"])))
        for tgt, pts in per_target.items():
            if len(pts) < 1:
                print(f"FAIL {tgt}: no frontier points listed"); ok = False
            for i, (t1, e1) in enumerate(pts):
                for j, (t2, e2) in enumerate(pts):
                    if i < j and t1 == t2 and e1 == e2:
                        print(f"FAIL {tgt}: duplicate point ({t1},{e1})"); ok = False
                    elif i != j and t2 <= t1 and e2 <= e1 and (t2 < t1 or e2 < e1):
                        print(f"FAIL {tgt}: ({t1},{e1}) is dominated by ({t2},{e2})"); ok = False
        print("ALL CERTIFIED" if ok else "VERIFICATION FAILED")
        sys.exit(0 if ok else 1)
    ap.error("give --pulse or --frontier")
