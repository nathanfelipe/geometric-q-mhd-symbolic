[![Symbolic Verification](https://github.com/nathanfelipe/geometric-q-mhd-symbolic/actions/workflows/verify.yml/badge.svg)](https://github.com/nathanfelipe/geometric-q-mhd-symbolic/actions/workflows/verify.yml)

# Symbolic Verification for Geometric Waveframe ($Q$) Magnetohydrodynamics

Standalone Python (`SymPy`) symbolic verification suite for **Papers I and II** of our research programme on coordinate-free differential-geometric waveframe ($Q^\pm = u \pm \alpha B$) magnetohydrodynamics:

- **Paper I (Foundations):** *Differential-Geometric Formulation of Magnetohydrodynamic Waveframe ($Q$) Variables, Alfvén Spectral Projectors, and Surface-Wave Jump Geometry* — Zenodo: [10.5281/zenodo.25823875](https://doi.org/10.5281/zenodo.25823875)
- **Paper II (Applications):** *Applications of Geometric Waveframe (Q) Magnetohydrodynamics: Kink–Alfvén Cross-Coupling, Analytical Uniturbulence, Cylindrical Flux-Tube Curvature, and Energy-Orthogonal Spacecraft Diagnostics* — Zenodo: [10.5281/zenodo.25824990](https://doi.org/10.5281/zenodo.25824990)

## Contents

1. **`verify_Q_manuscript.py` (verifies Paper I):**
   - Solenoidal waveframe constraint ${div} q = q(\ln\alpha)$, mass-weighted divergence $div_m$, and waveframe continuity Eq. (2.14) of Van Doorsselaere et al. (2024, *J. Plasma Phys.* **90**, 905900113).
   - Leibniz rescaling connection for $\lambda = \alpha\sqrt{\mu\rho}$ and exact algebraic equivalence between our compact geometric evolution equation and VMSG24 Eq. (2.26) for both $s = \pm 1$.
   - Energy self-adjointness of the $7\times 7$ linearized MHD principal symbol $\mathsf{A}(k)$, solenoidal constraint kernel, Alfvén projectors $\mathsf{P}_{\mathrm{par/anti}}$, and spectral selection of $\lambda = 1$.
   - Hypersurface transverse $Q$-splitting and exact cold-MHD ($k_y \neq 0$) / incompressible Dirichlet-to-Neumann surface Alfvén dispersion relation.

2. **`verify_applications_paper.py` (verifies Paper II):**
   - **Section 2 (Kink–Alfvén Coupling):** Waveframe transition matrix ($\gamma_{kA} = \frac{1}{2}(1 - \lambda_k^{-1})$) and strict convex-hull bounds $V_{Ai} < v_{\mathrm{ph},+} < V_{Ae}$ for arbitrary positive driving wavenumbers/frequencies.
   - **Section 3 (Analytical Uniturbulence):** Detuning parameters $\eta_i = (\zeta - 1)/(2\zeta) > 0$, $\eta_e = -(\zeta - 1)/2 < 0$, boundary jump $[ \eta ]\Sigma = -(\zeta^2 - 1)/(2\zeta)$, and quadratic self-advection coefficients.
   - **Section 4 (Curved Cylindrical Flux Tubes):** Cylindrical Bessel/modified-Bessel bulk PDE, Dirichlet-to-Neumann boundary operator at $r = R$, and thin-tube ($k_z R \to 0$) logarithmic dispersion $z K_1'(z)/K_1(z) = -1 + z^2(\ln(z/2) + \gamma_{\mathrm{EM}}) + \mathcal{O}(z^4\ln^2 z)$.
   - **Section 5 (Six-Mode Spacecraft Projectors):** Sparse $4\times 4$ magnetoacoustic symbol $\mathsf{A}_{\mathcal{M}}(k)$, polynomial divisibility of eigenvectors, normalization $\mathcal{N}(c_\phi)^2$, modal Alfvén ratio $r_A(c_\phi)$, universal equipartition $|v|^2 = |h|^2 + r^2$, and $7\times 7$ resolution of the identity to $10^{-25}$ precision.

## Quick Start

```bash
pip install -r requirements.txt
python verify_Q_manuscript.py
python verify_applications_paper.py
```

## License

Released under the MIT License (see `LICENSE`).
