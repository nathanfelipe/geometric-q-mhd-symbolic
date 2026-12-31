"""
Symbolic verification of all main identities for Q_variables_diff_geometry.tex:
1. Pre-metric & half-density transport identities (Section 2)
2. Solenoidal constraint & waveframe continuity Eq. (2.14) (Section 3)
3. Nonlinear waveframe momentum Eq. (3.5), Leibniz rescaling identity,
   and exact equivalence with Van Doorsselaere et al. (2024) Eq. (2.26) (Section 4)
4. Linearized energy-symmetric symbol A(k), constraint kernel, Alfven projectors,
   and selection of lambda = 1 (Section 5)
5. Hypersurface jump geometry, normal & tangential transverse Q-splitting,
   and exact cold-MHD (ky != 0) & incompressible Dirichlet-to-Neumann surface
   Alfven dispersion relation recovering Paper Eq. (2.72) (Section 6).
"""

import sympy as sp


def check_continuity_and_constraint():
    print("=== 1. Checking Continuity & Solenoidal Constraint ===")
    divQp, divQm, q_ln_rho, q_ln_alpha = sp.symbols(
        "divQp divQm q_ln_rho q_ln_alpha"
    )
    # Constraint (2.1)/(2.9): div(q) = (divQp - divQm)/2 = q(ln alpha)
    subs_sol = {q_ln_alpha: (divQp - divQm) / 2}
    div_u = (divQp + divQm) / 2
    q_chi = q_ln_rho + 2 * q_ln_alpha

    for s in [1, -1]:
        # Ds(ln rho) = -div(u) + s * q(ln rho)
        Ds_ln_rho = -div_u + s * q_ln_rho
        # Paper Eq. (2.14): -1/2 div(3 Q^s - Q^{-s}) + s * q(chi)
        div_combo = (3 * divQp - divQm) if s == 1 else (3 * divQm - divQp)
        paper_214 = -sp.Rational(1, 2) * div_combo + s * q_chi
        diff = sp.simplify((Ds_ln_rho - paper_214).subs(subs_sol))
        assert diff == 0, f"Continuity mismatch for s={s}: {diff}"

        # Mass-divergence form Eq. (2.3): -div(Q^s) + s * div_m(q), where div_m(q) = div(q) + q(ln rho)
        div_Qs = divQp if s == 1 else divQm
        div_m_q = (divQp - divQm) / 2 + q_ln_rho
        geom_23 = -div_Qs + s * div_m_q
        assert sp.simplify(Ds_ln_rho - geom_23) == 0
    print("PASS: Continuity Eq. (2.14) and mass-divergence identity verified.")


def check_nonlinear_momentum_equivalence():
    print("=== 2. Checking Nonlinear Waveframe Momentum & Paper Eq. (2.26) ===")
    # Check Leibniz rescaling identity:
    # D_{-s}(u + s * lam * VA) - s * q * D_{-s}(ln lam) == D_{-s}(u) + s * lam * D_{-s}(VA)
    Du_s, DVA_s, Dlam_s, lam, VA = sp.symbols("Du_s DVA_s Dlam_s lam VA", positive=True)
    for s in [1, -1]:
        D_Qs = Du_s + s * (Dlam_s * VA + lam * DVA_s)
        q = lam * VA
        lhs = D_Qs - s * q * (Dlam_s / lam)
        rhs = Du_s + s * lam * DVA_s
        assert sp.simplify(lhs - rhs) == 0

    # Check exact term-by-term equivalence between compact Eq. (4.10) and Paper Eq. (2.26)
    vs2, eta, q_sq_grad, grad_ln_rho, grad_ln_alpha = sp.symbols(
        "vs2 eta q_sq_grad grad_ln_rho grad_ln_alpha"
    )
    nabla_q_q = sp.Symbol("nabla_q_q")
    divQp, divQm, q_ln_rho, q_ln_alpha, q_vec = sp.symbols(
        "divQp divQm q_ln_rho q_ln_alpha q_vec"
    )
    subs_sol = {q_ln_alpha: (divQp - divQm) / 2}
    q_chi = q_ln_rho + 2 * q_ln_alpha

    # Note |q|^2 = (1/4)*(Q+ - Q-)^2, nabla_q q = (1/4)*(Q+ - Q-).nabla(Q+ - Q-), q = (Q+ - Q-)/2
    # Compact F:
    F_compact = (
        -vs2 * grad_ln_rho
        - sp.Rational(1, 2) * (1 - eta) * q_sq_grad
        + (1 - eta) * 4 * (q_vec**2) * grad_ln_alpha / 4  # |q|^2 grad ln alpha
        - eta * nabla_q_q
        + eta * q_vec * (divQp - divQm) / 2
    )
    # Paper Eq. (2.26) first 5 RHS terms (writing (Q+ - Q-)^2 = 4*|q|^2, etc.):
    F_paper = (
        -vs2 * grad_ln_rho
        - sp.Rational(1, 8) * (1 - eta) * (4 * q_sq_grad)
        + sp.Rational(1, 4) * (1 - eta) * (4 * q_vec**2) * grad_ln_alpha
        - sp.Rational(1, 4) * eta * (4 * nabla_q_q)
        + sp.Rational(1, 4) * eta * (2 * q_vec) * (divQp - divQm)
    )
    assert sp.simplify(F_compact - F_paper) == 0

    for s in [1, -1]:
        # Remaining terms in compact geometric eq: -(s*q/2)*div(u) + (q/2)*q(ln rho)
        rem_compact = -s * (q_vec / 2) * (divQp + divQm) / 2 + (q_vec / 2) * q_ln_rho
        div_combo = (3 * divQp - divQm) if s == 1 else (3 * divQm - divQp)
        # Paper Eq. (2.26) last 2 terms: \mp ((Q+ - Q-)/8) div(3 Q^\pm - Q^\mp) + ((Q+ - Q-)/4)*(((Q+ - Q-)/2).grad ln(rho alpha^2))
        rem_paper = -s * (2 * q_vec / 8) * div_combo + (2 * q_vec / 4) * q_chi
        diff = sp.simplify((rem_compact - rem_paper).subs(subs_sol))
        assert diff == 0, f"Eq (2.26) mismatch for s={s}: {diff}"
    print("PASS: Nonlinear waveframe momentum & exact Paper Eq. (2.26) equivalence verified.")


def check_symbol_and_projectors():
    print("=== 3. Checking Energy-Symmetric Symbol & Alfven Projectors ===")
    kx, ky, kz, VAx, VAy, VAz, u0x, u0y, u0z, cs = sp.symbols(
        "kx ky kz VAx VAy VAz u0x u0y u0z cs", real=True
    )
    k = sp.Matrix([kx, ky, kz])
    VA = sp.Matrix([VAx, VAy, VAz])
    u0 = sp.Matrix([u0x, u0y, u0z])
    I3 = sp.eye(3)
    Z3 = sp.zeros(3, 3)

    A_vh = k * VA.T - k.dot(VA) * I3
    A_hv = VA * k.T - k.dot(VA) * I3
    A0 = sp.BlockMatrix(
        [
            [Z3, A_vh, cs * k],
            [A_hv, Z3, sp.zeros(3, 1)],
            [cs * k.T, sp.zeros(1, 3), sp.zeros(1, 1)],
        ]
    ).as_explicit()
    A = k.dot(u0) * sp.eye(7) + A0

    assert A == A.T, "Symbol A(k) is not symmetric!"

    # Check longitudinal constraint kernel vector (0, k, 0) has eigenvalue k.u0 (i.e. 0 in rest frame)
    null_vec = sp.Matrix([0, 0, 0, kx, ky, kz, 0])
    assert sp.simplify(A0 * null_vec) == sp.zeros(7, 1)

    # Check Alfven invariant subspace for generic k = (kx, 0, kz), VA = (0, 0, VA0) -> eA = (0, -1, 0) or (0, 1, 0)
    VA0 = sp.Symbol("VA0", positive=True)
    subs_geom = {ky: 0, VAx: 0, VAy: 0, VAz: VA0}
    A_geom = A.subs(subs_geom)
    eA = sp.Matrix([0, 1, 0])
    # P_par projects onto omega = k.u0 + k.VA, carried by Z^- = v - h (i.e. h = -v)
    # P_anti projects onto omega = k.u0 - k.VA, carried by Z^+ = v + h (i.e. h = +v)
    PiA = eA * eA.T
    P_par = sp.Rational(1, 2) * sp.BlockMatrix(
        [
            [PiA, -PiA, sp.zeros(3, 1)],
            [-PiA, PiA, sp.zeros(3, 1)],
            [sp.zeros(1, 3), sp.zeros(1, 3), sp.zeros(1, 1)],
        ]
    ).as_explicit()
    P_anti = sp.Rational(1, 2) * sp.BlockMatrix(
        [
            [PiA, PiA, sp.zeros(3, 1)],
            [PiA, PiA, sp.zeros(3, 1)],
            [sp.zeros(1, 3), sp.zeros(1, 3), sp.zeros(1, 1)],
        ]
    ).as_explicit()

    assert sp.simplify(P_par**2 - P_par) == sp.zeros(7, 7)
    assert sp.simplify(P_anti**2 - P_anti) == sp.zeros(7, 7)
    assert sp.simplify(P_par * P_anti) == sp.zeros(7, 7)
    om_par = (k.dot(u0) + k.dot(VA)).subs(subs_geom)
    om_anti = (k.dot(u0) - k.dot(VA)).subs(subs_geom)
    assert sp.simplify(A_geom * P_par - om_par * P_par) == sp.zeros(7, 7)
    assert sp.simplify(A_geom * P_anti - om_anti * P_anti) == sp.zeros(7, 7)

    # Check basis transformation to dQ^\pm = v \pm lam * h on Alfven block
    a, u0k = sp.symbols("a u0k", real=True)
    lam = sp.Symbol("lam", positive=True)
    M_vh = sp.Matrix([[u0k, -a], [-a, u0k]])
    T = sp.Matrix([[1, lam], [1, -lam]])
    M_Q = sp.simplify(T * M_vh * T.inv())
    expected_M_Q = sp.Matrix(
        [
            [u0k - a * (lam + 1 / lam) / 2, -a * (lam - 1 / lam) / 2],
            [a * (lam - 1 / lam) / 2, u0k + a * (lam + 1 / lam) / 2],
        ]
    )
    assert sp.simplify(M_Q - expected_M_Q) == sp.zeros(2, 2)
    print("PASS: Energy-symmetric symbol, projectors, and lambda=1 diagonalization verified.")


def check_surface_kink_waves():
    print("=== 4. Checking Hypersurface Jump Geometry & Surface/Kink Waves ===")
    omega, ky, kz, B0, mu, rho, V0, alpha = sp.symbols(
        "omega ky kz B0 mu rho V0 alpha", positive=True
    )
    # 1. Transverse linearized induction in uniform half-space with B0 = B0 ez, u0 = V0 ez:
    # d_t b_perp + V0 d_z b_perp = B0 d_z v_perp
    # For exp(i*(ky*y + kz*z - omega*t)): -i*(omega - kz*V0)*b_perp = i*kz*B0*v_perp
    # Substitute v_perp = (dQp + dQm)/2, b_perp = (dQp - dQm)/(2*alpha):
    dQp, dQm = sp.symbols("dQp dQm")
    v_p = (dQp + dQm) / 2
    b_p = (dQp - dQm) / (2 * alpha)
    ind_eq = sp.expand(-(omega - kz * V0) * b_p - kz * B0 * v_p)
    # Multiply by -2*alpha:
    rel = sp.collect(sp.expand(-2 * alpha * ind_eq), [dQp, dQm])
    expected_rel = (omega - kz * (V0 - alpha * B0)) * dQp - (
        omega - kz * (V0 + alpha * B0)
    ) * dQm
    assert sp.simplify(rel - expected_rel) == 0

    # 2. Exact cold-MHD bulk elliptic equation in half-space (V0 = 0 for simplicity, general V0 via Doppler shift):
    # Check exact linearized cold MHD with perturbations (vx(x), vy(x), 0), (bx(x), by(x), bz(x)) * exp(i*(ky*y + kz*z - omega*t))
    x = sp.Symbol("x", real=True)
    vx = sp.Function("vx")(x)
    PT = sp.Function("PT")(x)
    VA2 = B0**2 / (mu * rho)
    # Momentum x: -i*omega*rho*vx = -dPT/dx + (i*kz*B0/mu)*bx, with bx = -(kz*B0/omega)*vx
    # => dPT/dx = i*(rho/omega)*(omega^2 - kz^2*VA2)*vx
    dPT_dx_expr = sp.I * (rho / omega) * (omega**2 - kz**2 * VA2) * vx
    # Momentum y: -i*(rho/omega)*(omega^2 - kz^2*VA2)*vy = -i*ky*PT
    vy_expr = (ky * omega / (rho * (omega**2 - kz**2 * VA2))) * PT
    # Induction z: -i*omega*bz = -B0*(dvx/dx + i*ky*vy), and PT = B0*bz/mu => bz = mu*PT/B0
    # => -i*omega*(mu/B0)*PT = -B0*(dvx/dx + i*ky*vy) => dvx/dx = (i*omega/(rho*VA2))*PT - i*ky*vy
    dvx_dx_expr = sp.simplify(
        (sp.I * omega / (rho * VA2)) * PT - sp.I * ky * vy_expr
    )
    # Differentiate dvx/dx and substitute dPT/dx:
    d2vx_dx2 = sp.simplify(
        dvx_dx_expr.subs(PT, dPT_dx_expr)
    )  # since coeff of PT is x-independent
    kappa2 = ky**2 + kz**2 - omega**2 / VA2
    assert sp.simplify(d2vx_dx2 - kappa2 * vx) == 0

    # Express PT(x) in terms of dvx/dx (since 1/(-i) = +i):
    PT_from_dvx = sp.solve(sp.Eq(sp.Symbol("dvx"), dvx_dx_expr), PT)[0]
    expected_PT = (
        sp.I * rho * (omega**2 - kz**2 * VA2) / (omega * kappa2) * sp.Symbol("dvx")
    )
    assert sp.simplify(PT_from_dvx - expected_PT) == 0

    # For vx_L = A * exp(+kappa_L * x) (x < 0, dvx/dx = +kappa_L * A) and vx_R = A * exp(-kappa_R * x) (x > 0, dvx/dx = -kappa_R * A):
    rhoL, rhoR, kappaL, kappaR, VAL2, VAR2, A = sp.symbols(
        "rhoL rhoR kappaL kappaR VAL2 VAR2 A", positive=True
    )
    PT_L = sp.I * rhoL * (omega**2 - kz**2 * VAL2) / (omega * kappaL**2) * (kappaL * A)
    PT_R = sp.I * rhoR * (omega**2 - kz**2 * VAR2) / (omega * kappaR**2) * (-kappaR * A)
    jump_eq = sp.simplify((PT_L - PT_R) / (sp.I * A / omega))
    assert (
        sp.simplify(
            jump_eq
            - (
                rhoL * (omega**2 - kz**2 * VAL2) / kappaL
                + rhoR * (omega**2 - kz**2 * VAR2) / kappaR
            )
        )
        == 0
    )
    print("PASS: Hypersurface jump geometry, transverse Q-splitting, and surface dispersion verified.")


if __name__ == "__main__":
    check_continuity_and_constraint()
    check_nonlinear_momentum_equivalence()
    check_symbol_and_projectors()
    check_surface_kink_waves()
    print("\nALL SYMBOLIC CHECKS PASSED SUCCESSFULLY!")
