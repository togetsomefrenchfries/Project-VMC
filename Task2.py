"""
Project 3: Variational Quantum Monte Carlo
Part 2: 1D Simple Harmonic Oscillator

Author: [Your Name]
Date: December 2, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hermite


class QuantumHarmonicOscillator:
    """
    1D Quantum Harmonic Oscillator using Variational Monte Carlo
    """
    
    def __init__(self, n=0):
        """
        Initialize the QHO for quantum number n
        
        Parameters:
        -----------
        n : int
            Quantum number (n = 0, 1, 2, ...)
        """
        self.n = n
        self.E_exact = n + 0.5  # Exact energy eigenvalue
        
    def hermite_polynomial(self, x):
        """
        Calculate Hermite polynomial H_n(x)
        
        Parameters:
        -----------
        x : float or array
            Position
            
        Returns:
        --------
        H_n(x) : float or array
        """
        H = hermite(self.n)
        return H(x)
    
    def wavefunction(self, x):
        """
        Exact wavefunction: ψ_n(x) = H_n(x) * exp(-x²/2)
        
        Parameters:
        -----------
        x : float or array
            Position
            
        Returns:
        --------
        ψ_n(x) : float or array
        """
        return self.hermite_polynomial(x) * np.exp(-x**2 / 2)
    
    def probability_density(self, x):
        """
        Probability density: ρ(x) = |ψ_n(x)|²
        (Unnormalized - normalization handled in Metropolis)
        
        Parameters:
        -----------
        x : float or array
            Position
            
        Returns:
        --------
        |ψ_n(x)|² : float or array
        """
        psi = self.wavefunction(x)
        return psi**2
    
    def second_derivative_fd(self, x, h=1e-5, order=2):
        """
        Calculate second derivative of wavefunction using finite difference
        
        d²ψ/dx² ≈ [ψ(x+h) - 2ψ(x) + ψ(x-h)] / h²  (2nd order)
        d²ψ/dx² ≈ [-ψ(x+2h) + 16ψ(x+h) - 30ψ(x) + 16ψ(x-h) - ψ(x-2h)] / (12h²)  (4th order)
        
        Parameters:
        -----------
        x : float or array
            Position
        h : float
            Step size
        order : int
            Order of approximation (2 or 4)
            
        Returns:
        --------
        d²ψ/dx² : float or array
        """
        if order == 2:
            # 2nd order finite difference
            d2psi = (self.wavefunction(x + h) - 2*self.wavefunction(x) + 
                     self.wavefunction(x - h)) / h**2
        elif order == 4:
            # 4th order finite difference
            d2psi = (-self.wavefunction(x + 2*h) + 16*self.wavefunction(x + h) - 
                     30*self.wavefunction(x) + 16*self.wavefunction(x - h) - 
                     self.wavefunction(x - 2*h)) / (12 * h**2)
        else:
            raise ValueError("Order must be 2 or 4")
        
        return d2psi
    
    def local_energy(self, x, h=1e-5, order=2):
        """
        Calculate local energy: E_L(x) = -1/2 * (1/ψ) * d²ψ/dx² + 1/2 * x²
        
        Parameters:
        -----------
        x : float or array
            Position
        h : float
            Step size for finite difference
        order : int
            Order of approximation (2 or 4)
            
        Returns:
        --------
        E_L(x) : float or array
        """
        psi = self.wavefunction(x)
        d2psi = self.second_derivative_fd(x, h, order)
        
        # Kinetic energy term
        E_kinetic = -0.5 * d2psi / psi
        
        # Potential energy term
        E_potential = 0.5 * x**2
        
        return E_kinetic + E_potential


def metropolis_sampler(probability_func, n_samples=10000, n_burn=1000, 
                       step_size=1.0, x_init=0.0):
    """
    Metropolis-Hastings algorithm for sampling from a probability distribution
    
    Parameters:
    -----------
    probability_func : callable
        Function that returns the (unnormalized) probability density at position x
    n_samples : int
        Number of samples to generate (after burn-in)
    n_burn : int
        Number of burn-in steps to discard
    step_size : float
        Step size for proposal distribution (Gaussian random walk)
    x_init : float
        Initial position
        
    Returns:
    --------
    samples : array
        Array of sampled positions
    acceptance_rate : float
        Fraction of accepted moves
    """
    samples = []
    x_current = x_init
    n_accepted = 0
    
    # Total iterations = burn-in + sampling
    total_steps = n_burn + n_samples
    
    for i in range(total_steps):
        # Propose new position using Gaussian random walk
        x_proposed = x_current + np.random.normal(0, step_size)
        
        # Calculate acceptance probability
        # A = min(1, ρ(x_proposed) / ρ(x_current))
        rho_current = probability_func(x_current)
        rho_proposed = probability_func(x_proposed)
        
        # Handle numerical issues (avoid division by zero)
        if rho_current == 0:
            acceptance_prob = 1.0
        else:
            acceptance_prob = min(1.0, rho_proposed / rho_current)
        
        # Accept or reject
        if np.random.random() < acceptance_prob:
            x_current = x_proposed
            n_accepted += 1
        
        # Store sample after burn-in period
        if i >= n_burn:
            samples.append(x_current)
    
    acceptance_rate = n_accepted / total_steps
    
    return np.array(samples), acceptance_rate


def verify_energy(n=0, n_samples=10000, n_burn=1000, step_size=1.0, 
                  h=1e-5, order=2):
    """
    Verify that the exact wavefunction gives the correct energy eigenvalue
    
    Parameters:
    -----------
    n : int
        Quantum number
    n_samples : int
        Number of Monte Carlo samples
    n_burn : int
        Number of burn-in steps
    step_size : float
        Metropolis step size
    h : float
        Step size for finite difference
    order : int
        Order of finite difference approximation
        
    Returns:
    --------
    energy_mean : float
        Monte Carlo estimate of <H>
    energy_std : float
        Standard deviation of energy samples
    samples : array
        Position samples
    """
    # Create QHO instance
    qho = QuantumHarmonicOscillator(n)
    
    print(f"\n{'='*60}")
    print(f"Verifying Energy for n = {n}")
    print(f"Exact energy: E_{n} = {qho.E_exact}")
    print(f"{'='*60}")
    
    # Generate samples using Metropolis-Hastings
    print(f"Generating {n_samples} samples using Metropolis-Hastings...")
    samples, acceptance_rate = metropolis_sampler(
        qho.probability_density, 
        n_samples=n_samples,
        n_burn=n_burn,
        step_size=step_size
    )
    print(f"Acceptance rate: {acceptance_rate:.2%}")
    
    # Calculate local energy for each sample
    print(f"Calculating local energies (h={h}, order={order})...")
    local_energies = qho.local_energy(samples, h=h, order=order)
    
    # Calculate expectation value
    energy_mean = np.mean(local_energies)
    energy_std = np.std(local_energies)
    energy_err = energy_std / np.sqrt(n_samples)
    
    print(f"\nResults:")
    print(f"  Monte Carlo estimate: <H> = {energy_mean:.6f} ± {energy_err:.6f}")
    print(f"  Exact energy:         E_{n}  = {qho.E_exact:.6f}")
    print(f"  Difference:                 = {abs(energy_mean - qho.E_exact):.6f}")
    print(f"  Standard deviation:         = {energy_std:.6f}")
    
    return energy_mean, energy_std, samples


def plot_sampling_results(samples, n=0):
    """
    Plot histogram of samples vs exact probability density
    
    Parameters:
    -----------
    samples : array
        Position samples from Metropolis
    n : int
        Quantum number
    """
    qho = QuantumHarmonicOscillator(n)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Histogram of samples
    ax.hist(samples, bins=50, density=True, alpha=0.6, 
            label=f'Metropolis samples (N={len(samples)})')
    
    # Exact probability density
    x = np.linspace(samples.min(), samples.max(), 500)
    psi = qho.wavefunction(x)
    rho_exact = psi**2
    # Normalize
    from scipy.integrate import simps
    norm = simps(rho_exact, x)
    rho_exact /= norm
    
    ax.plot(x, rho_exact, 'r-', linewidth=2, label=f'Exact |ψ_{n}(x)|²')
    
    ax.set_xlabel('Position x', fontsize=12)
    ax.set_ylabel('Probability Density ρ(x)', fontsize=12)
    ax.set_title(f'1D Harmonic Oscillator - Metropolis Sampling (n={n})', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_energy_comparison(max_n=5, n_samples=10000, n_burn=1000, step_size=1.5):
    """
    Compare Monte Carlo estimated energies with exact eigenvalues for n=0 to max_n
    
    Parameters:
    -----------
    max_n : int
        Maximum quantum number to test
    n_samples : int
        Number of Monte Carlo samples per state
    n_burn : int
        Burn-in steps
    step_size : float
        Metropolis step size
    """
    print("\n" + "="*60)
    print(f"Energy Comparison: Monte Carlo vs Exact (n=0 to {max_n})")
    print("="*60)
    
    quantum_numbers = np.arange(0, max_n + 1)
    energies_mc = []
    energies_exact = []
    errors = []
    
    for n in quantum_numbers:
        qho = QuantumHarmonicOscillator(n)
        
        # Generate samples
        samples, acceptance_rate = metropolis_sampler(
            qho.probability_density,
            n_samples=n_samples,
            n_burn=n_burn,
            step_size=step_size
        )
        
        # Calculate local energies
        local_energies = qho.local_energy(samples, h=1e-5, order=4)
        
        # Get statistics
        E_mc = np.mean(local_energies)
        E_std = np.std(local_energies)
        E_err = E_std / np.sqrt(n_samples)
        E_exact = qho.E_exact
        
        energies_mc.append(E_mc)
        energies_exact.append(E_exact)
        errors.append(E_err)
        
        print(f"n={n}: MC={E_mc:.6f}±{E_err:.6f}, Exact={E_exact:.6f}, "
              f"Diff={abs(E_mc - E_exact):.2e}, Accept={acceptance_rate:.2%}")
    
    # Create comparison plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Top plot: Energy comparison
    ax1.errorbar(quantum_numbers, energies_mc, yerr=errors, 
                fmt='ro', markersize=10, capsize=5, capthick=2,
                label='Monte Carlo Estimate', alpha=0.8, linewidth=2)
    ax1.plot(quantum_numbers, energies_exact, 'b-', 
            linewidth=3, label='Exact: $E_n = n + 1/2$', alpha=0.8)
    ax1.plot(quantum_numbers, energies_exact, 'bs', 
            markersize=8, alpha=0.8)
    
    ax1.set_xlabel('Quantum Number n', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Energy $E_n$', fontsize=14, fontweight='bold')
    ax1.set_title('1D Harmonic Oscillator: Monte Carlo vs Exact Energies', 
                 fontsize=16, fontweight='bold')
    ax1.legend(fontsize=12, loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(quantum_numbers)
    
    # Bottom plot: Absolute error
    abs_errors = np.abs(np.array(energies_mc) - np.array(energies_exact))
    ax2.semilogy(quantum_numbers, abs_errors, 'go-', 
                markersize=10, linewidth=2.5, label='Absolute Error', alpha=0.8)
    ax2.axhline(np.mean(errors), color='red', linestyle='--', 
               linewidth=2, alpha=0.7, label=f'Avg Statistical Error: {np.mean(errors):.2e}')
    
    ax2.set_xlabel('Quantum Number n', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Absolute Error |$E_{MC} - E_{exact}$|', fontsize=14, fontweight='bold')
    ax2.set_title('Monte Carlo Error vs Quantum Number', fontsize=16, fontweight='bold')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_xticks(quantum_numbers)
    
    plt.tight_layout()
    plt.show()
    
    return quantum_numbers, energies_mc, energies_exact, errors


def explain_metropolis_sampling():
    """
    Print detailed explanation of Metropolis-Hastings algorithm
    """
    explanation = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                 METROPOLIS-HASTINGS SAMPLING EXPLAINED                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

🎯 GOAL: Generate samples from probability distribution ρ(x) = |ψ(x)|²

📋 ALGORITHM STEPS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1️⃣  INITIALIZATION
   • Start at random position: x₀ (e.g., x₀ = 0)
   • Set initial state: x_current = x₀

2️⃣  PROPOSAL STEP (Random Walk)
   • Generate proposed move: x_proposed = x_current + δx
   • δx ~ Normal(0, σ²) - Gaussian random step
   • σ = step_size parameter (controls exploration)

3️⃣  ACCEPTANCE CRITERION
   • Calculate probability ratio:
     
     A = min(1, ρ(x_proposed) / ρ(x_current))
       = min(1, |ψ(x_proposed)|² / |ψ(x_current)|²)
   
   • Generate random number: u ~ Uniform(0, 1)
   
   • Decision:
     ✓ If u < A:  ACCEPT → x_current = x_proposed
     ✗ If u ≥ A:  REJECT → x_current stays the same

4️⃣  ITERATION
   • Repeat steps 2-3 many times (N_burn + N_samples)
   
5️⃣  BURN-IN PERIOD
   • Discard first N_burn samples
   • Allows system to "forget" initial condition
   • Reach equilibrium distribution

6️⃣  SAMPLING PHASE
   • Collect next N_samples positions
   • These samples are distributed according to ρ(x)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔑 KEY PROPERTIES:

✓ Detailed Balance: The algorithm satisfies detailed balance, ensuring that
  the Markov chain converges to the target distribution ρ(x).

✓ Ergodicity: With proper step size, the algorithm explores the entire
  distribution support.

✓ No Normalization Needed: Works with unnormalized ρ(x) because we only
  need the ratio ρ(x')/ρ(x).

⚙️  TUNING PARAMETERS:

• step_size (σ):
  - Too large → Low acceptance rate, inefficient exploration
  - Too small → High acceptance rate, but slow mixing
  - Optimal: ~30-70% acceptance rate

• n_burn:
  - Should be large enough to reach equilibrium
  - Rule of thumb: 10-20% of total samples

• n_samples:
  - More samples → Better statistics
  - Trade-off with computational cost

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 WHY IT WORKS:

The Metropolis-Hastings algorithm creates a Markov chain whose stationary
distribution is exactly ρ(x). By the ergodic theorem, time averages equal
ensemble averages:

    ⟨H⟩ ≈ (1/N) Σᵢ E_L(xᵢ)   where xᵢ ~ ρ(x)

This allows us to evaluate expectation values without explicitly knowing
the normalization constant of ρ(x)!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💡 PRACTICAL EXAMPLE (Our Implementation):

For ψ₀(x) = exp(-x²/2):
• ρ(x) = |ψ₀(x)|² = exp(-x²) - Gaussian distribution!
• Starting from x₀=0, we random walk with step_size=1.5
• After ~1000 burn-in steps, samples follow exp(-x²)
• We then calculate E_L at each sampled position
• Average gives ⟨H⟩ ≈ 0.5 (ground state energy)

╚══════════════════════════════════════════════════════════════════════════════╝
"""
    print(explanation)


def test_finite_difference_accuracy():
    """
    Test the accuracy of finite difference approximation
    for different step sizes and orders
    """
    print("\n" + "="*60)
    print("Testing Finite Difference Accuracy")
    print("="*60)
    
    n = 0  # Ground state
    qho = QuantumHarmonicOscillator(n)
    x_test = 1.0  # Test point
    
    # Analytical second derivative for n=0: ψ_0(x) = exp(-x²/2)
    # dψ/dx = -x * exp(-x²/2)
    # d²ψ/dx² = (-1 + x²) * exp(-x²/2)
    d2psi_exact = (-1 + x_test**2) * np.exp(-x_test**2 / 2)
    
    print(f"\nTest point: x = {x_test}")
    print(f"Exact d²ψ/dx² = {d2psi_exact:.10f}")
    print(f"\n{'h':<12} {'Order 2':<20} {'Error (O2)':<15} {'Order 4':<20} {'Error (O4)'}")
    print("-" * 80)
    
    h_values = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    
    for h in h_values:
        d2psi_o2 = qho.second_derivative_fd(x_test, h=h, order=2)
        d2psi_o4 = qho.second_derivative_fd(x_test, h=h, order=4)
        
        error_o2 = abs(d2psi_o2 - d2psi_exact)
        error_o4 = abs(d2psi_o4 - d2psi_exact)
        
        print(f"{h:<12.1e} {d2psi_o2:<20.10f} {error_o2:<15.2e} "
              f"{d2psi_o4:<20.10f} {error_o4:<15.2e}")


# ============================================================================
# Main execution
# ============================================================================

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    print("\n" + "="*60)
    print("1D Quantum Harmonic Oscillator - Variational Monte Carlo")
    print("="*60)
    
    # Explain Metropolis-Hastings algorithm first
    explain_metropolis_sampling()
    input("\nPress Enter to continue to Task 2.1...")
    
    # Task 2.1: Test finite difference accuracy
    test_finite_difference_accuracy()
    
    # Task 2.2: Verify energy for different quantum states
    print("\n" + "="*60)
    print("Task 2.2: Energy Verification for n=0, 1, 2")
    print("="*60)
    
    quantum_numbers = [0, 1, 2]  # Test n=0, 1, 2
    
    for n in quantum_numbers:
        energy_mean, energy_std, samples = verify_energy(
            n=n,
            n_samples=10000,
            n_burn=1000,
            step_size=1.5,  # Adjust for good acceptance rate (~50%)
            h=4e-5,
            order=2  # Use 4th order for better accuracy
        )
        
        # Plot sampling results
        plot_sampling_results(samples, n=n)
    
    # New: Energy comparison plot for n=0 to 5
    print("\n" + "="*60)
    print("Additional Analysis: Energy Comparison (n=0 to 5)")
    print("="*60)
    
    quantum_numbers, energies_mc, energies_exact, errors = plot_energy_comparison(
        max_n=5,
        n_samples=10000,
        n_burn=1000,
        step_size=1.5
    )
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
