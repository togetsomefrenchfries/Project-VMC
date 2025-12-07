"""
Project 3: Variational Quantum Monte Carlo
Task 4: The Hydrogen Molecule (H₂)

Implementing the Padé-Jastrow wavefunction (Eq. 18) with 3 variational parameters.

System:
- 2 electrons at positions r1, r2 (3D vectors)
- 2 nuclei at fixed positions q1, q2
- Inter-electron distance: r12 = |r1 - r2|

Ansatz (Eq. 18):
ψ(r1, r2; θ) = [exp(-θ₁(|r1-q1| + |r2-q2|)) + exp(-θ₁(|r1-q2| + |r2-q1|))] 
               × exp(-θ₂/(1 + θ₃·r12))

Hamiltonian (Eq. 17):
H = -½∇₁² - ½∇₂² - 1/|r1-q1| - 1/|r1-q2| - 1/|r2-q1| - 1/|r2-q2| 
    + 1/r12 + 1/|q1-q2|

Author: [Your Name]
Date: December 7, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import time


class HydrogenMolecule:
    """
    H₂ molecule VMC system
    
    Uses Padé-Jastrow wavefunction with 3 variational parameters:
    - θ₁: orbital exponent
    - θ₂: correlation strength
    - θ₃: correlation range
    """
    
    def __init__(self, nuclear_separation):
        """
        Initialize H₂ molecule with fixed nuclear positions
        
        Parameters:
        -----------
        nuclear_separation : float
            Distance between two nuclei |q1 - q2| (atomic units)
        """
        self.R = nuclear_separation  # Nuclear separation
        
        # Place nuclei symmetrically along z-axis
        # q1 at -R/2, q2 at +R/2
        self.q1 = np.array([0.0, 0.0, -self.R/2.0])
        self.q2 = np.array([0.0, 0.0, +self.R/2.0])
        
        # Nuclear-nuclear repulsion (constant for fixed R)
        self.V_nn = 1.0 / self.R if self.R > 1e-10 else 0.0
        
    def wavefunction(self, r1, r2, theta):
        """
        Padé-Jastrow wavefunction (Eq. 18)
        
        ψ = [exp(-θ₁·d1a) + exp(-θ₁·d1b)] × exp(-θ₂/(1 + θ₃·r12))
        
        where:
        - d1a = |r1-q1| + |r2-q2| (both electrons close to respective nuclei)
        - d1b = |r1-q2| + |r2-q1| (electrons swapped)
        - r12 = |r1 - r2| (inter-electron distance)
        
        Parameters:
        -----------
        r1, r2 : array (3,)
            Electron positions
        theta : array (3,)
            [θ₁, θ₂, θ₃]
            
        Returns:
        --------
        psi : float
            Wavefunction value
        """
        theta1, theta2, theta3 = theta
        
        # Electron-nucleus distances
        r1_q1 = np.linalg.norm(r1 - self.q1)
        r1_q2 = np.linalg.norm(r1 - self.q2)
        r2_q1 = np.linalg.norm(r2 - self.q1)
        r2_q2 = np.linalg.norm(r2 - self.q2)
        
        # Inter-electron distance
        r12 = np.linalg.norm(r1 - r2)
        
        # Orbital part (symmetric + antisymmetric combination)
        d1a = r1_q1 + r2_q2  # Configuration A
        d1b = r1_q2 + r2_q1  # Configuration B (exchange)
        orbital_part = np.exp(-theta1 * d1a) + np.exp(-theta1 * d1b)
        
        # Jastrow correlation factor (Padé form)
        jastrow_part = np.exp(-theta2 / (1.0 + theta3 * r12))
        
        return orbital_part * jastrow_part
    
    def probability_density(self, r1, r2, theta):
        """
        Probability density ρ = |ψ|²
        
        Parameters:
        -----------
        r1, r2 : array (3,)
            Electron positions
        theta : array (3,)
            Variational parameters
            
        Returns:
        --------
        rho : float
            Probability density
        """
        psi = self.wavefunction(r1, r2, theta)
        return psi**2
    
    def laplacian_numerical(self, r1, r2, theta, h=1e-5):
        """
        Numerical Laplacian using finite differences
        
        ∇₁²ψ + ∇₂²ψ ≈ Σᵢ [ψ(rᵢ+h) - 2ψ(rᵢ) + ψ(rᵢ-h)] / h²
        
        Parameters:
        -----------
        r1, r2 : array (3,)
            Electron positions
        theta : array (3,)
            Variational parameters
        h : float
            Finite difference step size
            
        Returns:
        --------
        laplacian : float
            ∇₁²ψ + ∇₂²ψ
        """
        psi_center = self.wavefunction(r1, r2, theta)
        laplacian = 0.0
        
        # Laplacian for electron 1 (∇₁²)
        for dim in range(3):
            r1_plus = r1.copy()
            r1_minus = r1.copy()
            r1_plus[dim] += h
            r1_minus[dim] -= h
            
            psi_plus = self.wavefunction(r1_plus, r2, theta)
            psi_minus = self.wavefunction(r1_minus, r2, theta)
            
            laplacian += (psi_plus - 2*psi_center + psi_minus) / h**2
        
        # Laplacian for electron 2 (∇₂²)
        for dim in range(3):
            r2_plus = r2.copy()
            r2_minus = r2.copy()
            r2_plus[dim] += h
            r2_minus[dim] -= h
            
            psi_plus = self.wavefunction(r1, r2_plus, theta)
            psi_minus = self.wavefunction(r1, r2_minus, theta)
            
            laplacian += (psi_plus - 2*psi_center + psi_minus) / h**2
        
        return laplacian
    
    def local_energy(self, r1, r2, theta, h=1e-5):
        """
        Local energy E_L = (Hψ)/ψ
        
        Hamiltonian (Eq. 17):
        H = -½∇₁² - ½∇₂² + V
        
        where V includes:
        - Electron-nucleus attraction: -1/|r1-q1| - 1/|r1-q2| - 1/|r2-q1| - 1/|r2-q2|
        - Electron-electron repulsion: +1/r12
        - Nuclear-nuclear repulsion: +1/R (constant)
        
        Parameters:
        -----------
        r1, r2 : array (3,)
            Electron positions
        theta : array (3,)
            Variational parameters
        h : float
            Finite difference step for Laplacian
            
        Returns:
        --------
        E_L : float
            Local energy
        """
        # Kinetic energy: T = -½(∇₁² + ∇₂²)ψ / ψ
        psi = self.wavefunction(r1, r2, theta)
        laplacian = self.laplacian_numerical(r1, r2, theta, h=h)
        kinetic = -0.5 * laplacian / psi
        
        # Electron-nucleus distances (avoid division by zero)
        r1_q1 = max(np.linalg.norm(r1 - self.q1), 1e-10)
        r1_q2 = max(np.linalg.norm(r1 - self.q2), 1e-10)
        r2_q1 = max(np.linalg.norm(r2 - self.q1), 1e-10)
        r2_q2 = max(np.linalg.norm(r2 - self.q2), 1e-10)
        
        # Inter-electron distance
        r12 = max(np.linalg.norm(r1 - r2), 1e-10)
        
        # Potential energy
        V_en = -1.0/r1_q1 - 1.0/r1_q2 - 1.0/r2_q1 - 1.0/r2_q2  # Electron-nucleus
        V_ee = 1.0/r12  # Electron-electron
        
        potential = V_en + V_ee + self.V_nn
        
        return kinetic + potential


def metropolis_sample(molecule, theta, n_steps=10000, n_burn=1000, step_size=0.5):
    """
    Metropolis-Hastings sampling for 2-electron system
    
    Samples electron configurations from probability density ρ = |ψ|²
    
    Parameters:
    -----------
    molecule : HydrogenMolecule
        H₂ molecule instance
    theta : array (3,)
        Variational parameters [θ₁, θ₂, θ₃]
    n_steps : int
        Number of MC steps (after burn-in)
    n_burn : int
        Burn-in steps
    step_size : float
        Step size for random walk
        
    Returns:
    --------
    samples : list of tuples
        List of (r1, r2) electron configurations
    acceptance_rate : float
        Fraction of accepted moves
    """
    # Initialize electrons near nuclei
    r1_current = molecule.q1 + np.random.randn(3) * 0.5
    r2_current = molecule.q2 + np.random.randn(3) * 0.5
    
    samples = []
    n_accepted = 0
    total_steps = n_burn + n_steps
    
    for step in range(total_steps):
        # Propose new configuration (move both electrons)
        r1_proposed = r1_current + np.random.normal(0, step_size, size=3)
        r2_proposed = r2_current + np.random.normal(0, step_size, size=3)
        
        # Calculate acceptance probability
        rho_current = molecule.probability_density(r1_current, r2_current, theta)
        rho_proposed = molecule.probability_density(r1_proposed, r2_proposed, theta)
        
        acceptance_prob = min(1.0, rho_proposed / rho_current) if rho_current > 0 else 1.0
        
        # Accept or reject
        if np.random.random() < acceptance_prob:
            r1_current = r1_proposed
            r2_current = r2_proposed
            n_accepted += 1
        
        # Collect samples after burn-in
        if step >= n_burn:
            samples.append((r1_current.copy(), r2_current.copy()))
    
    acceptance_rate = n_accepted / total_steps
    
    return samples, acceptance_rate


def calculate_energy(molecule, theta, n_samples=10000, n_burn=1000, step_size=0.5, h=1e-5):
    """
    Calculate expectation value <H> for given parameters
    
    This is Step 1: The VMC Engine (Sampling & Energy)
    
    Parameters:
    -----------
    molecule : HydrogenMolecule
        H₂ molecule instance with fixed nuclear separation
    theta : array (3,)
        Variational parameters [θ₁, θ₂, θ₃]
    n_samples : int
        Number of MC samples
    n_burn : int
        Burn-in steps
    step_size : float
        Metropolis step size
    h : float
        Finite difference step for Laplacian
        
    Returns:
    --------
    results : dict
        Contains:
        - E_mean: Average energy <H>
        - E_std: Standard deviation
        - E_sem: Standard error of mean
        - acceptance_rate: MC acceptance rate
        - samples: Electron configurations (if requested)
    """
    print(f"\nSampling {n_samples} configurations...")
    print(f"  Parameters: θ = [{theta[0]:.4f}, {theta[1]:.4f}, {theta[2]:.4f}]")
    print(f"  Nuclear separation: R = {molecule.R:.4f} a.u.")
    
    start_time = time.time()
    
    # Generate samples
    samples, acceptance_rate = metropolis_sample(
        molecule, theta, n_steps=n_samples, n_burn=n_burn, step_size=step_size
    )
    
    # Calculate local energies
    E_local = []
    for r1, r2 in samples:
        E_L = molecule.local_energy(r1, r2, theta, h=h)
        E_local.append(E_L)
    
    E_local = np.array(E_local)
    
    # Statistics
    E_mean = np.mean(E_local)
    E_std = np.std(E_local)
    E_sem = E_std / np.sqrt(n_samples)
    
    elapsed_time = time.time() - start_time
    
    print(f"\n  Sampling completed in {elapsed_time:.2f} s")
    print(f"  Acceptance rate: {acceptance_rate:.2%}")
    print(f"  <H> = {E_mean:.6f} ± {E_sem:.6f}")
    print(f"  σ(H) = {E_std:.6f}")
    
    return {
        'E_mean': E_mean,
        'E_std': E_std,
        'E_sem': E_sem,
        'acceptance_rate': acceptance_rate,
        'E_local': E_local,
        'n_samples': n_samples,
        'sampling_time': elapsed_time
    }


def calculate_gradient_numerical(molecule, theta, n_samples=5000, epsilon=0.01, h=1e-5):
    """
    Calculate numerical gradient of energy with respect to parameters
    
    Uses central difference:
    ∂E/∂θᵢ ≈ [E(θ + εeᵢ) - E(θ - εeᵢ)] / (2ε)
    
    Parameters:
    -----------
    molecule : HydrogenMolecule
        H₂ molecule instance
    theta : array (3,)
        Current parameters [θ₁, θ₂, θ₃]
    n_samples : int
        Number of MC samples for each energy evaluation
    epsilon : float
        Perturbation size for numerical derivative
    h : float
        Finite difference step for Laplacian
        
    Returns:
    --------
    gradient : array (3,)
        Numerical gradient [∂E/∂θ₁, ∂E/∂θ₂, ∂E/∂θ₃]
    """
    gradient = np.zeros(3)
    
    for i in range(3):
        # Perturb parameter i
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[i] += epsilon
        theta_minus[i] -= epsilon
        
        # Ensure parameters stay positive
        theta_plus[i] = max(theta_plus[i], 0.01)
        theta_minus[i] = max(theta_minus[i], 0.01)
        
        # Calculate energies
        result_plus = calculate_energy(molecule, theta_plus, n_samples=n_samples, 
                                       n_burn=500, step_size=0.5, h=h)
        result_minus = calculate_energy(molecule, theta_minus, n_samples=n_samples,
                                        n_burn=500, step_size=0.5, h=h)
        
        # Central difference
        gradient[i] = (result_plus['E_mean'] - result_minus['E_mean']) / (2 * epsilon)
    
    return gradient


def optimize_parameters(molecule, theta_init, n_iterations=20, learning_rate=0.05,
                       n_samples_opt=5000, epsilon=0.01, patience=5, verbose=True):
    """
    Optimize variational parameters using gradient descent
    
    This is Step 2: Optimization Loop
    
    Parameters:
    -----------
    molecule : HydrogenMolecule
        H₂ molecule instance with fixed nuclear separation
    theta_init : array (3,)
        Initial parameters [θ₁, θ₂, θ₃]
    n_iterations : int
        Maximum number of optimization iterations
    learning_rate : float
        Gradient descent step size
    n_samples_opt : int
        MC samples per gradient evaluation
    epsilon : float
        Perturbation for numerical gradient
    patience : int
        Early stopping patience
    verbose : bool
        Print progress
        
    Returns:
    --------
    results : dict
        Contains optimization history and final parameters
    """
    print("\n" + "="*80)
    print(f"Optimizing Parameters for R = {molecule.R:.4f} a.u.")
    print("="*80)
    print(f"Initial θ = [{theta_init[0]:.4f}, {theta_init[1]:.4f}, {theta_init[2]:.4f}]")
    print(f"Learning rate: {learning_rate:.4f}")
    print(f"Max iterations: {n_iterations}")
    print("-"*80)
    
    theta = theta_init.copy()
    history = {
        'iteration': [],
        'theta': [],
        'energy': [],
        'energy_sem': [],
        'gradient': []
    }
    
    best_energy = float('inf')
    patience_counter = 0
    
    if verbose:
        print(f"{'Iter':<6} {'θ₁':<10} {'θ₂':<10} {'θ₃':<10} {'Energy':<12} {'|grad|':<10}")
        print("-"*80)
    
    for iteration in range(n_iterations):
        # Calculate current energy
        result = calculate_energy(molecule, theta, n_samples=n_samples_opt*2,
                                 n_burn=1000, step_size=0.5, h=1e-5)
        E_current = result['E_mean']
        E_sem = result['E_sem']
        
        # Calculate gradient
        print(f"\n  Calculating gradient at iteration {iteration}...")
        gradient = calculate_gradient_numerical(molecule, theta, 
                                               n_samples=n_samples_opt,
                                               epsilon=epsilon, h=1e-5)
        grad_norm = np.linalg.norm(gradient)
        
        # Store history
        history['iteration'].append(iteration)
        history['theta'].append(theta.copy())
        history['energy'].append(E_current)
        history['energy_sem'].append(E_sem)
        history['gradient'].append(gradient.copy())
        
        if verbose:
            print(f"{iteration:<6} {theta[0]:<10.4f} {theta[1]:<10.4f} {theta[2]:<10.4f} "
                  f"{E_current:<12.6f} {grad_norm:<10.4f}")
        
        # Early stopping check
        if E_current < best_energy:
            best_energy = E_current
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"\nEarly stopping: No improvement for {patience} iterations")
            break
        
        # Gradient descent update
        theta_new = theta - learning_rate * gradient
        
        # Ensure parameters stay positive and reasonable
        theta_new[0] = np.clip(theta_new[0], 0.1, 3.0)  # θ₁: orbital exponent
        theta_new[1] = np.clip(theta_new[1], 0.01, 2.0)  # θ₂: correlation strength
        theta_new[2] = np.clip(theta_new[2], 0.01, 2.0)  # θ₃: correlation range
        
        theta = theta_new
    
    # Final evaluation with more samples
    print("\n" + "-"*80)
    print("Final evaluation with high precision...")
    final_result = calculate_energy(molecule, theta, n_samples=20000,
                                    n_burn=2000, step_size=0.5, h=1e-5)
    
    print("\n" + "="*80)
    print("Optimization Complete!")
    print("="*80)
    print(f"Optimal θ = [{theta[0]:.6f}, {theta[1]:.6f}, {theta[2]:.6f}]")
    print(f"Final energy: E = {final_result['E_mean']:.6f} ± {final_result['E_sem']:.6f} a.u.")
    print(f"Iterations: {len(history['iteration'])}")
    print("="*80)
    
    return {
        'theta_optimal': theta,
        'E_optimal': final_result['E_mean'],
        'E_sem': final_result['E_sem'],
        'history': history,
        'final_result': final_result
    }


def scan_bond_distances(R_values, theta_init, n_iterations=15, learning_rate=0.05,
                       n_samples_opt=5000, verbose=True):
    """
    Scan potential energy curve over different nuclear separations
    
    This is the outer loop of Step 2: Data Collection
    
    Parameters:
    -----------
    R_values : array
        Nuclear separations to scan (atomic units)
    theta_init : array (3,)
        Initial guess for parameters
    n_iterations : int
        Optimization iterations per distance
    learning_rate : float
        Gradient descent learning rate
    n_samples_opt : int
        MC samples for optimization
    verbose : bool
        Print progress
        
    Returns:
    --------
    results : dict
        Contains R values, energies, and optimal parameters
    """
    print("\n" + "="*80)
    print("STEP 2: POTENTIAL ENERGY CURVE SCAN")
    print("="*80)
    print(f"Scanning {len(R_values)} bond distances: R = {R_values[0]:.2f} to {R_values[-1]:.2f} a.u.")
    print(f"Initial guess: θ = [{theta_init[0]:.4f}, {theta_init[1]:.4f}, {theta_init[2]:.4f}]")
    print("="*80)
    
    results = {
        'R_values': R_values,
        'energies': [],
        'energy_sems': [],
        'optimal_thetas': [],
        'optimization_results': []
    }
    
    for i, R in enumerate(R_values):
        print(f"\n{'='*80}")
        print(f"Progress: {i+1}/{len(R_values)} - R = {R:.4f} a.u.")
        print(f"{'='*80}")
        
        # Create molecule at this separation
        molecule = HydrogenMolecule(R)
        
        # Use previous optimal theta as initial guess (warm start)
        if i > 0:
            theta_init = results['optimal_thetas'][-1].copy()
            print(f"Warm start from previous optimal: θ = [{theta_init[0]:.4f}, {theta_init[1]:.4f}, {theta_init[2]:.4f}]")
        
        # Optimize parameters
        opt_result = optimize_parameters(
            molecule, theta_init,
            n_iterations=n_iterations,
            learning_rate=learning_rate,
            n_samples_opt=n_samples_opt,
            epsilon=0.01,
            patience=5,
            verbose=verbose
        )
        
        # Store results
        results['energies'].append(opt_result['E_optimal'])
        results['energy_sems'].append(opt_result['E_sem'])
        results['optimal_thetas'].append(opt_result['theta_optimal'])
        results['optimization_results'].append(opt_result)
    
    return results


def plot_potential_curve(scan_results):
    """
    Plot the potential energy curve E(R)
    
    Parameters:
    -----------
    scan_results : dict
        Results from scan_bond_distances
    """
    R_values = scan_results['R_values']
    energies = np.array(scan_results['energies'])
    energy_sems = np.array(scan_results['energy_sems'])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Potential energy curve
    ax1.errorbar(R_values, energies, yerr=energy_sems, 
                fmt='o-', linewidth=2, markersize=8, capsize=5,
                color='blue', label='VMC calculation')
    
    # Find equilibrium
    min_idx = np.argmin(energies)
    R_eq = R_values[min_idx]
    E_min = energies[min_idx]
    
    ax1.plot(R_eq, E_min, 'r*', markersize=20, 
            label=f'Equilibrium: R={R_eq:.3f} a.u., E={E_min:.4f} a.u.')
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Nuclear Separation R (a.u.)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Energy (a.u.)', fontsize=12, fontweight='bold')
    ax1.set_title('H₂ Potential Energy Curve', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Optimal parameters vs R
    thetas = np.array(scan_results['optimal_thetas'])
    ax2.plot(R_values, thetas[:, 0], 'o-', label='θ₁ (orbital)', linewidth=2, markersize=6)
    ax2.plot(R_values, thetas[:, 1], 's-', label='θ₂ (correlation)', linewidth=2, markersize=6)
    ax2.plot(R_values, thetas[:, 2], '^-', label='θ₃ (range)', linewidth=2, markersize=6)
    ax2.set_xlabel('Nuclear Separation R (a.u.)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Parameter Value', fontsize=12, fontweight='bold')
    ax2.set_title('Optimal Parameters vs R', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "="*80)
    print("POTENTIAL ENERGY CURVE SUMMARY")
    print("="*80)
    print(f"\nEquilibrium bond length: R_eq = {R_eq:.4f} a.u. ({R_eq*0.529177:.4f} Å)")
    print(f"Ground state energy: E₀ = {E_min:.6f} a.u. ({E_min*27.2114:.4f} eV)")
    print(f"\nDissociation limit (R→∞): E ≈ {energies[-1]:.6f} a.u.")
    print(f"Binding energy: E_bind = {energies[-1] - E_min:.6f} a.u. ({(energies[-1] - E_min)*27.2114:.4f} eV)")
    
    print(f"\nOptimal parameters at equilibrium:")
    print(f"  θ₁ = {thetas[min_idx, 0]:.6f}")
    print(f"  θ₂ = {thetas[min_idx, 1]:.6f}")
    print(f"  θ₃ = {thetas[min_idx, 2]:.6f}")
    print("="*80)


# ============================================================================
# Main Program
# ============================================================================

if __name__ == "__main__":
    np.random.seed(42)
    
    print("="*80)
    print("Task 4: Hydrogen Molecule (H₂)")
    print("="*80)
    print("\nImplementing Padé-Jastrow wavefunction (Eq. 18)")
    print("ψ = [exp(-θ₁·d1) + exp(-θ₁·d2)] × exp(-θ₂/(1 + θ₃·r12))")
    print("\nStep 1: VMC Engine (Sampling & Energy)")
    print("Step 2: Optimization & Potential Energy Curve")
    print("="*80)
    
    # ========================================================================
    # STEP 1: Test VMC Engine
    # ========================================================================
    print("\n" + "#"*80)
    print("# STEP 1: TESTING VMC ENGINE")
    print("#"*80)
    
    # Test configuration
    nuclear_separation = 1.4  # Approximate equilibrium bond length (a.u.)
    theta_initial = np.array([1.2, 0.5, 0.3])
    
    print(f"\nTest Configuration:")
    print(f"  Nuclear separation: R = {nuclear_separation} a.u.")
    print(f"  Initial parameters: θ = [{theta_initial[0]:.4f}, {theta_initial[1]:.4f}, {theta_initial[2]:.4f}]")
    
    # Create molecule
    molecule = HydrogenMolecule(nuclear_separation)
    
    print(f"\nNuclei positions:")
    print(f"  q1 = {molecule.q1}")
    print(f"  q2 = {molecule.q2}")
    print(f"  Nuclear-nuclear repulsion: V_nn = {molecule.V_nn:.6f}")
    
    # Test wavefunction evaluation
    print("\n" + "-"*80)
    print("Testing wavefunction evaluation...")
    print("-"*80)
    
    r1_test = np.array([0.0, 0.5, -0.7])  # Near nucleus 1 (slightly offset)
    r2_test = np.array([0.0, 0.5, +0.7])  # Near nucleus 2 (slightly offset)
    
    psi_test = molecule.wavefunction(r1_test, r2_test, theta_initial)
    rho_test = molecule.probability_density(r1_test, r2_test, theta_initial)
    E_L_test = molecule.local_energy(r1_test, r2_test, theta_initial)
    
    print(f"\nTest point:")
    print(f"  r1 = {r1_test}")
    print(f"  r2 = {r2_test}")
    print(f"  ψ(r1,r2) = {psi_test:.6f}")
    print(f"  ρ(r1,r2) = {rho_test:.6e}")
    print(f"  E_L(r1,r2) = {E_L_test:.6f}")
    
    # Run quick VMC test
    print("\n" + "-"*80)
    print("Running quick VMC test...")
    print("-"*80)
    
    test_result = calculate_energy(
        molecule, 
        theta_initial,
        n_samples=5000,
        n_burn=500,
        step_size=0.5,
        h=1e-5
    )
    
    print("\n" + "="*80)
    print("Step 1 Complete: VMC Engine is working!")
    print("="*80)
    
    # ========================================================================
    # STEP 2: Optimization and Potential Energy Curve
    # ========================================================================
    print("\n" + "#"*80)
    print("# STEP 2: OPTIMIZATION & POTENTIAL ENERGY CURVE")
    print("#"*80)
    
    # Option 1: Single point optimization (for testing)
    print("\n[Option 1] Testing optimization at single bond distance...")
    
    test_opt_result = optimize_parameters(
        molecule,
        theta_init=theta_initial,
        n_iterations=10,
        learning_rate=0.05,
        n_samples_opt=3000,
        epsilon=0.01,
        patience=5,
        verbose=True
    )
    
    # Option 2: Full potential energy curve scan
    print("\n[Option 2] Full potential energy curve scan...")
    user_input = input("\nDo you want to run full scan? This takes ~30-60 min (y/n): ")
    
    if user_input.lower() == 'y':
        # Define scan range
        R_values = np.linspace(0.6, 3.0, 13)  # 13 points from 0.6 to 3.0 a.u.
        
        # Use optimized theta from single point as initial guess
        theta_init_scan = test_opt_result['theta_optimal']
        
        # Run scan
        scan_results = scan_bond_distances(
            R_values,
            theta_init=theta_init_scan,
            n_iterations=15,
            learning_rate=0.05,
            n_samples_opt=5000,
            verbose=True
        )
        
        # Plot results
        plot_potential_curve(scan_results)
        
        # Save results
        np.savez('H2_potential_curve.npz',
                R_values=scan_results['R_values'],
                energies=scan_results['energies'],
                energy_sems=scan_results['energy_sems'],
                optimal_thetas=scan_results['optimal_thetas'])
        
        print("\nResults saved to 'H2_potential_curve.npz'")
    else:
        print("\nSkipping full scan. Use saved results or run manually.")
    
    print("\n" + "="*80)
    print("Task 4 Complete!")
    print("="*80)

