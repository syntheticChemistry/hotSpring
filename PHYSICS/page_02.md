# PHYSICS — page 2 of 2

## 12. Lattice QCD

hotSpring implements SU(3) pure gauge lattice field theory on CPU, validated
and ready for GPU promotion. This section covers the mathematical foundations
implemented in `barracuda/src/lattice/`.

**References**:
- Wilson, K. G., "Confinement of quarks," Phys. Rev. D **10**, 2445 (1974) [21].
- Bazavov, A. et al., "Equation of state in (2+1)-flavor QCD," Phys. Rev. D
  **90**, 094503 (2014) [22].
- Creutz, M., *Quarks, Gluons and Lattices*, Cambridge University Press (1983) [23].
- Gattringer, C. and Lang, C. B., *Quantum Chromodynamics on the Lattice*,
  Springer (2010) [24].

### 12.1 SU(3) Gauge Theory on the Lattice

The fundamental degrees of freedom are SU(3) link variables U_μ(x) — 3×3
unitary matrices with det = 1 — living on the links of a 4-dimensional
hypercubic lattice. Each link connects site x to site x + μ̂.

**SU(3) matrix properties:**
```
U† U = 1     (unitarity)
det(U) = 1   (special)
```

The link variables are elements of the Lie group SU(3), which has 8 generators
(Gell-Mann matrices λ_a, a=1..8). The corresponding Lie algebra su(3) consists
of traceless anti-Hermitian 3×3 matrices: H† = -H, Tr(H) = 0.

### 12.2 Wilson Gauge Action

The simplest gauge-invariant lattice action uses the plaquette — the smallest
closed loop on the lattice:

```
U_P(x,μ,ν) = U_μ(x) U_ν(x+μ̂) U_μ†(x+ν̂) U_ν†(x)
```

The Wilson action is:

```
S_W = β Σ_{x,μ<ν} [1 - (1/N_c) Re Tr U_P(x,μ,ν)]
```

where β = 2 N_c / g² is the inverse coupling (N_c = 3 for QCD) and g is the
bare gauge coupling constant.

**Plaquette expectation value**: In the weak-coupling (β → ∞) limit,
⟨P⟩ = ⟨(1/N_c) Re Tr U_P⟩ → 1. At finite coupling, the perturbative
prediction is ⟨P⟩ ≈ 1 - d(N_c²-1)/(4N_c β) + O(1/β²), where d=4
is the spacetime dimension. For β=6.0 (standard benchmark), this gives
⟨P⟩ ≈ 0.593.

### 12.3 Staples and Force

The derivative of the Wilson action with respect to U_μ(x) involves the
sum over all plaquettes containing that link. The **staple** Σ_μ(x) is:

```
Σ_μ(x) = Σ_{ν≠μ} [U_ν(x+μ̂) U_μ†(x+ν̂) U_ν†(x) + U_ν†(x+μ̂-ν̂) U_μ†(x-ν̂) U_ν(x-ν̂)]
```

The gauge force (for HMC molecular dynamics) is:

```
F_μ(x) = -(β/2N_c) × ta(U_μ(x) Σ_μ(x))
```

where ta(M) extracts the traceless anti-Hermitian part: ta(M) = (M - M†)/2 - Tr(M - M†)/(2N_c).

### 12.4 Hybrid Monte Carlo (HMC)

HMC generates gauge configurations by augmenting the system with conjugate
momenta and performing Hamiltonian dynamics:

1. **Momentum refresh**: Draw P_μ(x) from Gaussian distribution (su(3)-valued)
2. **Leapfrog integration**: Evolve (U, P) using Hamilton's equations
3. **Metropolis accept/reject**: Accept with probability min(1, exp(-ΔH))

**Hamiltonian:**
```
H[U, P] = (1/2) Σ_{x,μ} Tr(P_μ(x)²) + S_W[U]
```

**Leapfrog steps:**
```
P(τ + ε/2)   = P(τ) - (ε/2) F[U(τ)]
U(τ + ε)     = exp(ε P(τ+ε/2)) U(τ)
P(τ + ε)     = P(τ + ε/2) - (ε/2) F[U(τ+ε)]
```

**Cayley approximation for group exponential:**
```
exp(εP) ≈ (1 + εP/2)(1 - εP/2)^{-1}
```

This preserves unitarity exactly (the Cayley transform maps anti-Hermitian
matrices to unitary matrices). Implementation in `hmc.rs` uses explicit
3×3 matrix inverse via the adjugate formula.

### 12.5 Staggered Dirac Operator

The staggered (Kogut-Susskind) fermion formulation replaces spinor degrees
of freedom with staggered phases:

```
(D_st χ)(x) = (m/2) χ(x) + (1/2) Σ_μ η_μ(x) [U_μ(x) χ(x+μ̂) - U_μ†(x-μ̂) χ(x-μ̂)]
```

where η_μ(x) = (-1)^{x_0 + ... + x_{μ-1}} are the staggered sign factors
and m is the bare quark mass. Each component of χ is a color 3-vector.

### 12.6 Conjugate Gradient Solver

The Dirac equation D†D χ = b is solved by the conjugate gradient method,
since D†D is Hermitian positive-definite:

```
r₀ = b - D†D χ₀
p₀ = r₀
α_k = ⟨r_k, r_k⟩ / ⟨p_k, D†D p_k⟩
χ_{k+1} = χ_k + α_k p_k
r_{k+1} = r_k - α_k D†D p_k
β_k = ⟨r_{k+1}, r_{k+1}⟩ / ⟨r_k, r_k⟩
p_{k+1} = r_{k+1} + β_k p_k
```

Convergence criterion: |r_k|² / |b|² < tolerance (typically 1e-10).

### 12.7 Deterministic PRNG for Lattice

All random number generation uses a Linear Congruential Generator (Knuth MMIX
variant) for bitwise determinism across runs:

```
seed_{n+1} = (a × seed_n + c) mod 2^64
a = 6364136223846793005     (Knuth MMIX multiplier)
c = 1442695040888963407     (Knuth MMIX increment)
```

**Uniform [0, 1):** u = (seed >> 11) / 2^53 (53-bit precision).

**Gaussian (Box-Muller):** z = sqrt(-2 ln u₁) cos(2π u₂), where u₁, u₂
are independent uniform deviates. The ln argument is clamped to 1e-30 to
avoid ln(0).

All lattice modules share these constants and helpers via `lattice/constants.rs`.

### 12.8 HotQCD Equation of State

The HotQCD collaboration's EOS tables (Bazavov et al. 2014 [22]) provide
thermodynamic quantities as functions of temperature. hotSpring validates:

- **Trace anomaly** (I/T⁴): peaks near the crossover temperature T_c ≈ 155 MeV
- **Pressure** (p/T⁴): monotonically increasing, approaching Stefan-Boltzmann
  limit at high T
- **Entropy** (s/T³): related to p/T⁴ by thermodynamic identity
- **Speed of sound** (c_s²): approaches 1/3 (conformal limit) at high T

### 12.9 References (Lattice QCD)

[21] Wilson, K. G., "Confinement of quarks," Phys. Rev. D 10, 2445 (1974).

[22] Bazavov, A. et al. (HotQCD Collaboration), "Equation of state in (2+1)-flavor
     QCD," Phys. Rev. D 90, 094503 (2014). DOI: 10.1103/PhysRevD.90.094503.

[23] Creutz, M., *Quarks, Gluons and Lattices*, Cambridge University Press (1983).

[24] Gattringer, C. and Lang, C. B., *Quantum Chromodynamics on the Lattice: An
     Introductory Presentation*, Springer (2010).

---

## 13. Screened Coulomb Bound States

Paper 6: Murillo & Weisheit, Physics Reports 302, 1-65 (1998).

Source: `barracuda/src/physics/screened_coulomb.rs`.

### 13.1 Radial Schrödinger Equation

The screened Coulomb (Yukawa) potential for an electron bound to an ion:

```
V(r) = -Z exp(-κr) / r
```

where Z is the nuclear charge and κ is the screening parameter. The radial
Schrödinger equation for angular momentum quantum number l:

```
[-½ d²/dr² + l(l+1)/(2r²) + V(r)] R(r) = E R(r)
```

### 13.2 Finite-Difference Discretization

Uniform grid r_i = (i+1)h, h = r_max/(N+1), i = 0, ..., N-1.

Tridiagonal Hamiltonian:
```
H_{ii}    = 1/h² + l(l+1)/(2r_i²) - Z exp(-κr_i)/r_i
H_{i,i±1} = -1/(2h²)
```

### 13.3 Sturm Bisection Eigensolve

Count eigenvalues below energy E via Sturm sequence:
```
d_0 = H_{00} - E
d_i = (H_{ii} - E) - H_{i,i-1}² / d_{i-1}
```

The number of sign changes in {d_0, d_1, ..., d_{N-1}} equals the number of
eigenvalues below E. Binary bisection on E yields individual eigenvalues to
machine precision. Complexity: O(N) per eigenvalue.

### 13.4 Critical Screening

At critical screening κ_c, the last bound state unbinds (E → 0⁻).
Reference values from Lam & Varshni (1971):

```
κ_c(1s) = 1.1906   (Z=1)
κ_c(2s) = 0.3189
κ_c(2p) = 0.2202
```

### 13.5 Screening Models

Three models implemented in `screened_coulomb.rs`:
- **Debye**: κ_D = sqrt(4π n_e e² / k_B T_e)
- **Thomas-Fermi**: κ_TF = sqrt(4π n_e e² / (2/3 E_F))
- **Ion-sphere**: κ_is = Z^(1/3) / a_ws (Wigner-Seitz)

### 13.6 References (Screened Coulomb)

[25] Murillo, M. S. and Weisheit, J. C., "Dense plasmas, screened interactions,
     and atomic ionization," Physics Reports 302, 1-65 (1998).

[26] Lam, C. S. and Varshni, Y. P., "Energies of s eigenstates in a static
     screened Coulomb potential," Phys. Rev. A 4, 1875 (1971).

---

## 14. Abelian Higgs Model

Paper 13: Bazavov et al., Phys. Rev. D 92, 076003 (2015).

Source: `barracuda/src/lattice/abelian_higgs.rs`.

### 14.1 Model Definition

U(1) gauge field coupled to a complex scalar Higgs field on a (1+1)D lattice
with N_t temporal and N_s spatial sites and periodic boundaries.

**Link variables:** U_μ(x) = exp(iθ_μ(x)), θ_μ ∈ [-π, π)

**Higgs field:** φ(x) ∈ ℂ

### 14.2 Action

```
S = S_gauge + S_higgs

S_gauge = β_pl Σ_{plaq} (1 - Re U_p)

S_higgs = Σ_x [-2κ Σ_μ Re(φ*(x) U_μ(x) φ(x+μ̂)) + |φ(x)|² + λ(|φ(x)|² - 1)²]
```

where β_pl = 1/g² is the inverse gauge coupling, κ is the hopping parameter,
λ is the scalar self-coupling, and U_p is the plaquette:

```
U_p(x) = U_0(x) U_1(x+0̂) U_0†(x+1̂) U_1†(x)
```

### 14.3 HMC for Complex Fields

Momenta: real scalars π_μ(x) for link angles, complex p(x) for Higgs.

Kinetic energy: T = ½ Σ π² + ½ Σ |p|²

**Wirtinger derivative for complex fields:**

The equation of motion for the Higgs momentum requires careful treatment
of the complex field via Wirtinger calculus:

```
dp/dt = -2 ∂S/∂φ*
```

The factor of 2 arises because dp/dt = -(∂S/∂φ_R + i ∂S/∂φ_I) = -2 ∂S/∂φ*
when using the Wirtinger derivative ∂/∂φ* = ½(∂/∂φ_R + i ∂/∂φ_I).

**Gauge link force:**
```
d/dθ Re[φ*(x) e^{iθ} φ(x+μ̂)] = -Im[φ*(x) e^{iθ} φ(x+μ̂)]
```

So the force is F_θ = -dS/dθ = 2κ Im(hop) from the Higgs term, plus
the Wilson gauge force from plaquettes containing the link.

### 14.4 Phase Structure

In (1+1)D, the model has no true phase transition but smooth crossovers:

- **Confined** (small β, small κ): disordered links, small ⟨|φ|²⟩
- **Higgs** (large κ): Higgs condensation, ⟨|φ|²⟩ >> 1
- **Coulomb** (large β, small κ): ordered links, ⟨Re U_p⟩ → 1
- **Large λ limit**: |φ| frozen to 1, maps to compact XY model

### 14.5 Chemical Potential

Temporal hopping acquires a chemical potential weight:

```
S_kin = -κ Σ_x [e^μ φ*(x) U_0(x) φ(x+0̂) + e^{-μ} φ*(x+0̂) U_0†(x) φ(x) + spatial terms]
```

This allows study of finite-density phases.

### 14.6 References (Abelian Higgs)

[27] Bazavov, A. et al., "Gauge-invariant implementation of the Abelian-Higgs
     model on optical lattices," Phys. Rev. D 92, 076003 (2015).

---

*This document is part of the hotSpring validation suite. License: AGPL-3.0.*
*Last updated: 2026-02-20.*
