"""
Project 3: Variational Quantum Monte Carlo
Task 4: Hydrogen Molecule (H₂) Ground State

Two-electron, two-nuclei system
Wave function (Eq. 18):
    ψ = [exp(-θ₁(r₁ₐ + r₂ᵦ)) + exp(-θ₁(r₁ᵦ + r₂ₐ))] × exp(-θ₂/(1 + θ₃·r₁₂))
    
where:
    - q₁, q₂: positions of two protons (nuclei)
    - θ₁: orbital exponent (controls electron-nucleus distance decay)
    - θ₂: Jastrow numerator (cusp condition at r₁₂→0)
    - θ₃: Jastrow denominator (correlation range)
"""

import numpy as np
import matplotlib.pyplot as plt
import time


class HydrogenMolecule:
    """
    Hydrogen molecule (H₂) system with two electrons and two protons
    
    Hamiltonian: H = T + V
        T = -1/2(∇₁² + ∇₂²)
        V = -1/r₁ₐ - 1/r₁ᵦ - 1/r₂ₐ - 1/r₂ᵦ + 1/r₁₂ + 1/Rₐᵦ
    
    Wave function (Eq. 18):
        ψ = [exp(-θ₁(r₁ₐ + r₂ᵦ)) + exp(-θ₁(r₁ᵦ + r₂ₐ))] × exp(-θ₂/(1+θ₃·r₁₂))
    
    Notation:
        - r₁ₐ = |r⃗₁ - q⃗₁| : distance from electron 1 to nucleus A
        - r₂ᵦ = |r⃗₂ - q⃗₂| : distance from electron 2 to nucleus B
        - r₁₂ = |r⃗₁ - r⃗₂| : distance between two electrons
        - Rₐᵦ = |q⃗₁ - q⃗₂| : internuclear distance (fixed)
    """
    
    def __init__(self, R=1.4):
        """
        Initialize hydrogen molecule
        
        Parameters:
        -----------
        R : float
            Internuclear distance in Bohr radii (default: 1.4 ≈ equilibrium)
        """
        self.R = R  # Internuclear distance
        
        # Place nuclei along z-axis symmetrically
        self.q1 = np.array([0.0, 0.0, -R/2])  # Nucleus A at z = -R/2
        self.q2 = np.array([0.0, 0.0, +R/2])  # Nucleus B at z = +R/2
        
        # Exact ground state energy (approximate, depends on R)
        # For R=1.4: E ≈ -1.174 Ha
        self.E_exact = -1.174
    
    def distances(self, pos1, pos2):
        """
        Calculate all relevant distances
        
        Parameters:
        -----------
        pos1 : array (..., 3)
            Position of electron 1
        pos2 : array (..., 3)
            Position of electron 2
            
        Returns:
        --------
        r1a, r1b, r2a, r2b, r12 : arrays
            All distances needed for wave function and energy
        """
        # Electron-nucleus distances
        r1a = np.linalg.norm(pos1 - self.q1, axis=-1)  # |r₁ - qₐ|
        r1b = np.linalg.norm(pos1 - self.q2, axis=-1)  # |r₁ - qᵦ|
        r2a = np.linalg.norm(pos2 - self.q1, axis=-1)  # |r₂ - qₐ|
        r2b = np.linalg.norm(pos2 - self.q2, axis=-1)  # |r₂ - qᵦ|
        
        # Electron-electron distance
        r12 = np.linalg.norm(pos1 - pos2, axis=-1)  # |r₁ - r₂|
        
        return r1a, r1b, r2a, r2b, r12
    
    def orbital_part(self, pos1, pos2, theta1):
        """
        Orbital part with exchange symmetry (Eq. 18)
        
        φ = exp(-θ₁(r₁ₐ + r₂ᵦ)) + exp(-θ₁(r₁ᵦ + r₂ₐ))
        
        This represents bonding orbital with proper symmetry
        """
        r1a, r1b, r2a, r2b, _ = self.distances(pos1, pos2)
        
        # Configuration 1: electron 1 near A, electron 2 near B
        term1 = np.exp(-theta1 * (r1a + r2b))
        
        # Configuration 2: electron 1 near B, electron 2 near A (exchange)
        term2 = np.exp(-theta1 * (r1b + r2a))
        
        return term1 + term2
    
    def jastrow_factor(self, pos1, pos2, theta2, theta3):
        """
        Padé-Jastrow correlation factor (Eq. 18)
        
        J = exp(-θ₂ / (1 + θ₃·r₁₂))
        
        This describes electron-electron correlation
        """
        _, _, _, _, r12 = self.distances(pos1, pos2)
        
        # Padé form: prevents divergence at large r₁₂
        return np.exp(-theta2 / (1.0 + theta3 * r12))
    
    def wavefunction(self, pos1, pos2, theta1, theta2, theta3):
        """
        Complete trial wave function (Eq. 18)
        
        ψ = φ(orbital) × J(Jastrow)
        """
        phi = self.orbital_part(pos1, pos2, theta1)
        J = self.jastrow_factor(pos1, pos2, theta2, theta3)
        return phi * J
    
    def probability_density(self, pos1, pos2, theta1, theta2, theta3):
        """
        Probability density ρ = |ψ|²
        
        Parameters:
        -----------
        pos1, pos2 : array (..., 3)
            Positions of electrons
        theta1, theta2, theta3 : float
            Variational parameters
            
        Returns:
        --------
        ρ : array
            Probability density
        """
        psi = self.wavefunction(pos1, pos2, theta1, theta2, theta3)
        return psi**2
    
    def kinetic_energy(self, pos1, pos2, theta1, theta2, theta3, h=1e-5):
        """
        Kinetic energy using numerical Laplacian
        
        T = -1/2 (∇₁² + ∇₂²) ψ / ψ
        
        Parameters:
        -----------
        pos1, pos2 : array (..., 3)
            Positions of electrons
        theta1, theta2, theta3 : float
            Variational parameters
        h : float
            Step size for finite difference
            
        Returns:
        --------
        T : array
            Kinetic energy values
        """
        psi_center = self.wavefunction(pos1, pos2, theta1, theta2, theta3)
        
        # Laplacian for electron 1: ∇₁²ψ
        laplacian1 = 0.0
        for dim in range(3):
            pos1_plus = pos1.copy()
            pos1_minus = pos1.copy()
            pos1_plus[..., dim] += h
            pos1_minus[..., dim] -= h
            
            psi_plus = self.wavefunction(pos1_plus, pos2, theta1, theta2, theta3)
            psi_minus = self.wavefunction(pos1_minus, pos2, theta1, theta2, theta3)
            
            laplacian1 += (psi_plus - 2*psi_center + psi_minus) / h**2
        
        # Laplacian for electron 2: ∇₂²ψ
        laplacian2 = 0.0
        for dim in range(3):
            pos2_plus = pos2.copy()
            pos2_minus = pos2.copy()
            pos2_plus[..., dim] += h
            pos2_minus[..., dim] -= h
            
            psi_plus = self.wavefunction(pos1, pos2_plus, theta1, theta2, theta3)
            psi_minus = self.wavefunction(pos1, pos2_minus, theta1, theta2, theta3)
            
            laplacian2 += (psi_plus - 2*psi_center + psi_minus) / h**2
        
        # T = -1/2 (∇₁² + ∇₂²)ψ / ψ
        psi_safe = np.where(np.abs(psi_center) > 1e-15, psi_center, 1e-15)
        kinetic = -0.5 * (laplacian1 + laplacian2) / psi_safe
        
        return kinetic
    
    def potential_energy(self, pos1, pos2):
        """
        Potential energy for H₂
        
        V = -1/r₁ₐ - 1/r₁ᵦ - 1/r₂ₐ - 1/r₂ᵦ + 1/r₁₂ + 1/Rₐᵦ
        
        Terms:
            - Electron-nucleus attractions: -1/r₁ₐ - 1/r₁ᵦ - 1/r₂ₐ - 1/r₂ᵦ
            - Electron-electron repulsion: +1/r₁₂
            - Nuclear-nuclear repulsion: +1/Rₐᵦ (constant)
        
        Parameters:
        -----------
        pos1, pos2 : array (..., 3)
            Positions of electrons
            
        Returns:
        --------
        V : array
            Potential energy values
        """
        r1a, r1b, r2a, r2b, r12 = self.distances(pos1, pos2)
        
        # Avoid division by zero
        r1a_safe = np.maximum(r1a, 1e-10)
        r1b_safe = np.maximum(r1b, 1e-10)
        r2a_safe = np.maximum(r2a, 1e-10)
        r2b_safe = np.maximum(r2b, 1e-10)
        r12_safe = np.maximum(r12, 1e-10)
        
        # Electron-nucleus attractions (4 terms)
        V_en = -1.0/r1a_safe - 1.0/r1b_safe - 1.0/r2a_safe - 1.0/r2b_safe
        
        # Electron-electron repulsion
        V_ee = 1.0 / r12_safe
        
        # Nuclear-nuclear repulsion (constant)
        V_nn = 1.0 / self.R
        
        return V_en + V_ee + V_nn
    
    def local_energy(self, pos1, pos2, theta1, theta2, theta3, h=1e-5):
        """
        Local energy E_L = T + V
        
        Parameters:
        -----------
        pos1, pos2 : array (..., 3)
            Positions of electrons
        theta1, theta2, theta3 : float
            Variational parameters
        h : float
            Step size for kinetic energy calculation
            
        Returns:
        --------
        E_L : array
            Local energy values
        """
        T = self.kinetic_energy(pos1, pos2, theta1, theta2, theta3, h)
        V = self.potential_energy(pos1, pos2)
        return T + V


def metropolis_sampler_h2(h2, theta1, theta2, theta3,
                         n_samples=10000, n_burn=1000, 
                         step_size=1.0, pos_init=None):
    """
    Metropolis-Hastings sampler for H₂ molecule
    
    Parameters:
    -----------
    h2 : HydrogenMolecule
        H₂ molecule instance
    theta1, theta2, theta3 : float
        Variational parameters
    n_samples : int
        Number of samples to collect
    n_burn : int
        Burn-in steps
    step_size : float
        Step size for random walk
    pos_init : tuple or None
        Initial positions (pos1, pos2), each shape (3,)
        
    Returns:
    --------
    positions1 : array (n_samples, 3)
        Positions of electron 1
    positions2 : array (n_samples, 3)
        Positions of electron 2
    acceptance_rate : float
        Acceptance rate
    """
    # Initialize positions
    if pos_init is None:
        # Start near the two nuclei
        pos1_current = h2.q1.copy() + np.array([0.5, 0.0, 0.0])
        pos2_current = h2.q2.copy() + np.array([-0.5, 0.0, 0.0])
    else:
        pos1_current = pos_init[0].copy()
        pos2_current = pos_init[1].copy()
    
    positions1 = []
    positions2 = []
    n_accepted = 0
    total_steps = n_burn + n_samples
    
    print(f"\nMetropolis sampling:")
    print(f"  Parameters: θ1={theta1:.4f}, θ2={theta2:.4f}, θ3={theta3:.4f}")
    print(f"  Samples: {n_samples}, Burn-in: {n_burn}, Step size: {step_size}")
    
    start_time = time.time()
    
    for i in range(total_steps):
        # Propose new positions (move both electrons)
        pos1_proposed = pos1_current + np.random.normal(0, step_size, size=3)
        pos2_proposed = pos2_current + np.random.normal(0, step_size, size=3)
        
        # Calculate acceptance probability
        rho_current = h2.probability_density(pos1_current, pos2_current, 
                                            theta1, theta2, theta3)
        rho_proposed = h2.probability_density(pos1_proposed, pos2_proposed, 
                                             theta1, theta2, theta3)
        
        if rho_current > 0:
            acceptance_prob = min(1.0, rho_proposed / rho_current)
        else:
            acceptance_prob = 1.0
        
        # Accept or reject
        if np.random.random() < acceptance_prob:
            pos1_current = pos1_proposed
            pos2_current = pos2_proposed
            n_accepted += 1
        
        # Collect samples after burn-in
        if i >= n_burn:
            positions1.append(pos1_current.copy())
            positions2.append(pos2_current.copy())
        
        # Progress indicator
        if (i + 1) % 1000 == 0:
            progress = (i + 1) / total_steps * 100
            elapsed = time.time() - start_time
            print(f"  Progress: {progress:.1f}% ({i+1}/{total_steps}), "
                  f"Time: {elapsed:.2f}s", end='\r')
    
    acceptance_rate = n_accepted / total_steps
    elapsed = time.time() - start_time
    
    print(f"\n  Completed! Acceptance rate: {acceptance_rate:.2%}, "
          f"Total time: {elapsed:.2f}s")
    
    return np.array(positions1), np.array(positions2), acceptance_rate


def evaluate_energy(helium, theta1, theta2, q, n_samples=10000, h=1e-5):
    """
    Evaluate energy for given parameters
    
    Parameters:
    -----------
    helium : HeliumAtom
        Helium atom instance
    theta1, theta2, q : float
        Variational parameters
    n_samples : int
        Number of MC samples
    h : float
        Step size for kinetic energy
        
    Returns:
    --------
    results : dict
        Energy statistics
    """
    print("\n" + "="*80)
    print(f"Energy Evaluation: θ1={theta1:.4f}, θ2={theta2:.4f}, q={q:.4f}")
    print("="*80)
    
    # Sample configurations
    pos1, pos2, accept_rate = metropolis_sampler_helium(
        helium, theta1, theta2, q, 
        n_samples=n_samples, n_burn=1000, step_size=1.0
    )
    
    # Calculate local energies
    print("\nCalculating local energies...")
    E_local = helium.local_energy(pos1, pos2, theta1, theta2, q, h)
    
    # Statistics
    E_mean = np.mean(E_local)
    E_std = np.std(E_local)
    E_sem = E_std / np.sqrt(n_samples)
    E_min = np.min(E_local)
    E_max = np.max(E_local)
    
    print("\n" + "-"*80)
    print("Energy Results:")
    print("-"*80)
    print(f"  ⟨E⟩ = {E_mean:.6f} ± {E_sem:.6f}")
    print(f"  σ(E) = {E_std:.6f}")
    print(f"  Range: [{E_min:.4f}, {E_max:.4f}]")
    print(f"\nComparison to exact:")
    print(f"  E_exact = {helium.E_exact:.6f}")
    print(f"  Error = {abs(E_mean - helium.E_exact):.6f}")
    print(f"  Relative error = {abs(E_mean - helium.E_exact) / abs(helium.E_exact) * 100:.2f}%")
    print("="*80)
    
    return {
        'theta1': theta1,
        'theta2': theta2,
        'q': q,
        'E_mean': E_mean,
        'E_std': E_std,
        'E_sem': E_sem,
        'E_min': E_min,
        'E_max': E_max,
        'n_samples': n_samples,
        'acceptance_rate': accept_rate,
        'E_local': E_local
    }


def compute_energy_fast(helium, theta1, theta2, q, n_samples=5000, h=1e-5):
    """
    Fast energy calculation (no printing, for gradient computation)
    
    Parameters:
    -----------
    helium : HeliumAtom
        Helium atom instance
    theta1, theta2, q : float
        Variational parameters
    n_samples : int
        Number of MC samples (smaller for speed)
    h : float
        Step size for kinetic energy
        
    Returns:
    --------
    E_mean : float
        Mean energy
    """
    # Sample configurations
    pos1, pos2, _ = metropolis_sampler_helium(
        helium, theta1, theta2, q, 
        n_samples=n_samples, n_burn=500, step_size=1.0
    )
    
    # Calculate local energies
    E_local = helium.local_energy(pos1, pos2, theta1, theta2, q, h)
    return np.mean(E_local)


def numerical_gradient(helium, theta1, theta2, q, epsilon=1e-4, n_samples=5000):
    """
    Compute gradient using numerical differentiation
    
    For each parameter θᵢ:
        ∂E/∂θᵢ ≈ [E(θᵢ + ε) - E(θᵢ - ε)] / (2ε)
    
    Parameters:
    -----------
    helium : HeliumAtom
        Helium atom instance
    theta1, theta2, q : float
        Current parameter values
    epsilon : float
        Perturbation size for numerical derivative
    n_samples : int
        Number of samples for each energy evaluation
        
    Returns:
    --------
    grad : array [grad_theta1, grad_theta2, grad_q]
        Gradient vector
    """
    print(f"\n  Computing numerical gradient (ε={epsilon})...")
    
    # Current energy (for reference, not needed for gradient)
    # E_center = compute_energy_fast(helium, theta1, theta2, q, n_samples)
    
    gradients = []
    param_names = ['θ1', 'θ2', 'q']
    params = [theta1, theta2, q]
    
    for i, (name, param) in enumerate(zip(param_names, params)):
        # Perturb parameter positively
        params_plus = params.copy()
        params_plus[i] = param + epsilon
        E_plus = compute_energy_fast(helium, params_plus[0], params_plus[1], 
                                     params_plus[2], n_samples)
        
        # Perturb parameter negatively
        params_minus = params.copy()
        params_minus[i] = param - epsilon
        E_minus = compute_energy_fast(helium, params_minus[0], params_minus[1], 
                                      params_minus[2], n_samples)
        
        # Central difference
        grad_i = (E_plus - E_minus) / (2 * epsilon)
        gradients.append(grad_i)
        
        print(f"    ∂E/∂{name}: E(+ε)={E_plus:.6f}, E(-ε)={E_minus:.6f}, "
              f"grad={grad_i:.6f}")
    
    return np.array(gradients)


def gradient_descent_helium(helium, theta1_init, theta2_init, q_init,
                           eta=0.01, n_iterations=50, n_samples=5000,
                           epsilon=1e-4, patience=10, verbose=True):
    """
    Gradient descent optimization with numerical gradients
    
    Parameters:
    -----------
    helium : HeliumAtom
        Helium atom instance
    theta1_init, theta2_init, q_init : float
        Initial parameter values
    eta : float
        Learning rate
    n_iterations : int
        Maximum number of iterations
    n_samples : int
        Number of MC samples per energy evaluation
    epsilon : float
        Perturbation size for numerical gradient
    patience : int
        Early stopping patience
    verbose : bool
        Print detailed progress
        
    Returns:
    --------
    results : dict
        Optimization results and history
    """
    print("\n" + "="*80)
    print("Gradient Descent Optimization - Helium Atom")
    print("="*80)
    print(f"\nInitial parameters:")
    print(f"  θ1 = {theta1_init:.6f}")
    print(f"  θ2 = {theta2_init:.6f}")
    print(f"  q  = {q_init:.6f}")
    print(f"\nOptimization settings:")
    print(f"  Learning rate: η = {eta}")
    print(f"  Max iterations: {n_iterations}")
    print(f"  Samples per iteration: {n_samples}")
    print(f"  Gradient epsilon: {epsilon}")
    print(f"  Early stopping patience: {patience}")
    print(f"\nTarget: E_exact = {helium.E_exact:.6f}")
    print("-"*80)
    
    # Initialize
    theta1, theta2, q = theta1_init, theta2_init, q_init
    
    history = {
        'iteration': [],
        'theta1': [],
        'theta2': [],
        'q': [],
        'energy': [],
        'energy_std': [],
        'grad_theta1': [],
        'grad_theta2': [],
        'grad_q': [],
        'grad_norm': [],
        'time': []
    }
    
    best_energy = float('inf')
    patience_counter = 0
    start_time = time.time()
    
    if verbose:
        print(f"\n{'Iter':<6} {'θ1':<10} {'θ2':<10} {'q':<10} {'⟨E⟩':<12} "
              f"{'|∇E|':<10} {'Time(s)':<8}")
        print("-"*80)
    
    for iteration in range(n_iterations):
        iter_start = time.time()
        
        # Evaluate energy at current parameters
        pos1, pos2, _ = metropolis_sampler_helium(
            helium, theta1, theta2, q,
            n_samples=n_samples, n_burn=500, step_size=1.0
        )
        E_local = helium.local_energy(pos1, pos2, theta1, theta2, q)
        E_mean = np.mean(E_local)
        E_std = np.std(E_local)
        
        # Compute numerical gradient
        grad = numerical_gradient(helium, theta1, theta2, q, epsilon, n_samples)
        grad_norm = np.linalg.norm(grad)
        
        # Gradient descent step
        theta1_new = theta1 - eta * grad[0]
        theta2_new = theta2 - eta * grad[1]
        q_new = q - eta * grad[2]
        
        # Enforce constraints (keep parameters reasonable)
        theta1_new = max(theta1_new, 0.5)  # θ > 0.5 (avoid too small values)
        theta2_new = max(theta2_new, 0.5)
        q_new = np.clip(q_new, -0.5, 0.5)  # q in reasonable range
        
        iter_time = time.time() - iter_start
        
        # Store history
        history['iteration'].append(iteration)
        history['theta1'].append(theta1)
        history['theta2'].append(theta2)
        history['q'].append(q)
        history['energy'].append(E_mean)
        history['energy_std'].append(E_std)
        history['grad_theta1'].append(grad[0])
        history['grad_theta2'].append(grad[1])
        history['grad_q'].append(grad[2])
        history['grad_norm'].append(grad_norm)
        history['time'].append(iter_time)
        
        if verbose:
            print(f"{iteration:<6} {theta1:<10.6f} {theta2:<10.6f} {q:<10.6f} "
                  f"{E_mean:<12.6f} {grad_norm:<10.6f} {iter_time:<8.1f}")
        
        # Early stopping check
        if E_mean < best_energy:
            best_energy = E_mean
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"\nEarly stopping: no improvement for {patience} iterations")
            break
        
        # Convergence check
        if grad_norm < 1e-5:
            print(f"\nConverged: gradient norm < 1e-5")
            break
        
        # Update parameters
        theta1, theta2, q = theta1_new, theta2_new, q_new
    
    total_time = time.time() - start_time
    
    print("\n" + "-"*80)
    print("Optimization completed!")
    print("-"*80)
    print(f"Total time: {total_time:.2f} s")
    print(f"Total iterations: {len(history['iteration'])}")
    print(f"\nFinal parameters:")
    print(f"  θ1_opt = {theta1:.6f}")
    print(f"  θ2_opt = {theta2:.6f}")
    print(f"  q_opt  = {q:.6f}")
    print(f"\nFinal energy:")
    print(f"  E_opt = {E_mean:.6f}")
    print(f"  E_exact = {helium.E_exact:.6f}")
    print(f"  Error = {abs(E_mean - helium.E_exact):.6f}")
    print(f"  Relative error = {abs(E_mean - helium.E_exact) / abs(helium.E_exact) * 100:.2f}%")
    print("="*80)
    
    return {
        'theta1_opt': theta1,
        'theta2_opt': theta2,
        'q_opt': q,
        'energy_opt': E_mean,
        'history': history,
        'total_time': total_time
    }


def scan_R_range(helium, theta1, theta2, R_values, n_samples=10000):
    """
    Scan over different R = r12 distances to study electron correlation
    
    For each R, fix r12 and evaluate energy
    
    Parameters:
    -----------
    helium : HeliumAtom
        Helium atom instance
    theta1, theta2 : float
        Optimized parameters
    R_values : array
        Array of R (r12) values to scan
    n_samples : int
        Number of samples
        
    Returns:
    --------
    results : dict
        R scan results
    """
    print("\n" + "="*80)
    print(f"Scanning R (r12) range with θ1={theta1:.4f}, θ2={theta2:.4f}")
    print("="*80)
    
    energies = []
    energies_std = []
    
    print(f"\n{'R':<10} {'⟨E⟩':<12} {'σ(E)':<10}")
    print("-"*40)
    
    for R in R_values:
        # For fixed R, we need a different sampling strategy
        # Here we'll use constrained sampling or direct calculation
        # Simple approach: scan q parameter
        # More complex: actually constrain r12 = R in sampling
        
        # For now, let's evaluate energy at different q values
        # where q relates to the correlation at distance R
        # This is a placeholder - you may want to implement proper R-constrained sampling
        
        q_test = 1.0 / (1.0 + R)  # Simple heuristic for q(R)
        
        pos1, pos2, _ = metropolis_sampler_helium(
            helium, theta1, theta2, q_test,
            n_samples=n_samples, n_burn=500, step_size=1.0
        )
        
        # Filter samples close to target R
        r1, r2, r12 = helium.distances(pos1, pos2)
        mask = np.abs(r12 - R) < 0.1  # Within 0.1 of target R
        
        if np.sum(mask) > 100:  # Need enough samples
            E_local = helium.local_energy(pos1[mask], pos2[mask], theta1, theta2, q_test)
            E_mean = np.mean(E_local)
            E_std = np.std(E_local)
        else:
            E_mean = np.nan
            E_std = np.nan
        
        energies.append(E_mean)
        energies_std.append(E_std)
        
        if not np.isnan(E_mean):
            print(f"{R:<10.4f} {E_mean:<12.6f} {E_std:<10.6f}")
        else:
            print(f"{R:<10.4f} {'N/A':<12} {'N/A':<10}")
    
    print("="*80)
    
    return {
        'R_values': R_values,
        'energies': np.array(energies),
        'energies_std': np.array(energies_std)
    }


# ============================================================================
# Main execution
# ============================================================================

if __name__ == "__main__":
    np.random.seed(42)
    
    print("\n" + "="*80)
    print("Task 4: Helium Atom Ground State")
    print("Variational Monte Carlo for Two-Electron System")
    print("="*80)
    
    # Create helium atom instance
    helium = HeliumAtom()
    
    # ========== Part 1: Initial Energy Evaluation ==========
    print("\n[Part 1] Initial Parameter Test")
    
    # Starting guess: similar to hydrogen θ≈1, and small correlation q
    theta1_init = 1.8  # For He, expect θ closer to Z=2 but less due to screening
    theta2_init = 1.8  # Symmetric system
    q_init = 0.2       # Small positive correlation (cusp condition)
    
    # Evaluate energy at initial parameters
    results_init = evaluate_energy(
        helium, 
        theta1=theta1_init, 
        theta2=theta2_init, 
        q=q_init,
        n_samples=10000,
        h=1e-5
    )
    
    # ========== Part 2: Gradient Descent Optimization ==========
    print("\n[Part 2] Gradient Descent Optimization")
    
    opt_results = gradient_descent_helium(
        helium,
        theta1_init=theta1_init,
        theta2_init=theta2_init,
        q_init=q_init,
        eta=0.005,          # Smaller learning rate for stability
        n_iterations=30,    # Number of iterations
        n_samples=5000,     # Samples per iteration (smaller for speed)
        epsilon=1e-3,       # Larger epsilon for more robust gradient
        patience=15,        # More patience
        verbose=True
    )
    
    # ========== Part 3: Final Energy Evaluation ==========
    print("\n[Part 3] Final Energy Evaluation with Optimized Parameters")
    
    results_final = evaluate_energy(
        helium,
        theta1=opt_results['theta1_opt'],
        theta2=opt_results['theta2_opt'],
        q=opt_results['q_opt'],
        n_samples=20000,    # More samples for final accuracy
        h=1e-5
    )
    
    # ========== Part 4: R Range Scan ==========
    print("\n[Part 4] Scanning R (electron-electron distance) Range")
    
    R_values = np.linspace(0.5, 5.0, 10)  # Scan from 0.5 to 5.0 Bohr radii
    
    R_scan_results = scan_R_range(
        helium,
        theta1=opt_results['theta1_opt'],
        theta2=opt_results['theta2_opt'],
        R_values=R_values,
        n_samples=10000
    )
    
    # ========== Summary ==========
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nInitial parameters:")
    print(f"  θ1 = {theta1_init:.6f}, θ2 = {theta2_init:.6f}, q = {q_init:.6f}")
    print(f"  Energy = {results_init['E_mean']:.6f}")
    print(f"\nOptimized parameters:")
    print(f"  θ1 = {opt_results['theta1_opt']:.6f}")
    print(f"  θ2 = {opt_results['theta2_opt']:.6f}")
    print(f"  q  = {opt_results['q_opt']:.6f}")
    print(f"  Energy = {results_final['E_mean']:.6f} ± {results_final['E_sem']:.6f}")
    print(f"\nComparison:")
    print(f"  Exact energy: {helium.E_exact:.6f}")
    print(f"  Error: {abs(results_final['E_mean'] - helium.E_exact):.6f}")
    print(f"  Relative error: {abs(results_final['E_mean'] - helium.E_exact) / abs(helium.E_exact) * 100:.2f}%")
    print(f"\nOptimization time: {opt_results['total_time']:.2f} s")
    print(f"Total iterations: {len(opt_results['history']['iteration'])}")
    print("="*80)
    print("\nTask 4 Complete!")
    print("="*80)

