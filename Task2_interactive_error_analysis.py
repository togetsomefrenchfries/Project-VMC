"""
Interactive Error Analysis for Finite Difference Methods
Task 2.1: Analyzing second derivative approximation errors

This script allows interactive selection of:
- Order of finite difference (2nd or 4th order)
- Step sizes h (1e-4, 5e-5, 3e-5, 1e-5, 5e-6, 1e-6)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons
import sys

# Import from Task2
sys.path.append(r'c:\Users\Thinkpad\OneDrive - Imperial College London\Year 3\Computational Physics\Project VMC')
from Task2 import QuantumHarmonicOscillator


class FiniteDifferenceErrorAnalyzer:
    """
    Analyze finite difference errors for ground state wavefunction
    """
    
    def __init__(self, n_points=30, x_range=(-4, 4)):
        """
        Initialize analyzer
        
        Parameters:
        -----------
        n_points : int
            Number of points to evaluate
        x_range : tuple
            (x_min, x_max) for evaluation
        """
        self.n_points = n_points
        self.x = np.linspace(x_range[0], x_range[1], n_points)
        self.qho = QuantumHarmonicOscillator(n=0)  # Ground state
        
        # Step sizes for interactive plot (5 values)
        self.h_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        self.h_labels = ['1e-1', '1e-2', '1e-3', '1e-4', '1e-5']
        
        # Step sizes for error vs h plot (13 values from 0.1 to 1e-7)
        self.h_values_full = [1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 
                              5e-5, 1e-5, 5e-6, 1e-6, 5e-7, 1e-7]
        self.h_labels_full = ['1e-1', '5e-2', '1e-2', '5e-3', '1e-3', '5e-4', '1e-4',
                              '5e-5', '1e-5', '5e-6', '1e-6', '5e-7', '1e-7']
        
        # Calculate analytical reference
        self.d2psi_analytical = self._analytical_second_derivative()
        
        # Calculate all finite difference approximations
        self.results = self._calculate_all_approximations()
        
    def _analytical_second_derivative(self):
        """
        Analytical second derivative for ψ_0(x) = exp(-x²/2)
        
        ψ_0(x) = exp(-x²/2)
        dψ/dx = -x * exp(-x²/2)
        d²ψ/dx² = (x² - 1) * exp(-x²/2)
        
        Returns:
        --------
        d²ψ/dx² : array
        """
        return (self.x**2 - 1) * np.exp(-self.x**2 / 2)
    
    def _calculate_all_approximations(self):
        """
        Calculate finite difference approximations for all configurations
        
        Returns:
        --------
        results : dict
            Dictionary with keys like 'order2_1e-4', 'order4_5e-5', etc.
        """
        results = {}
        
        for order in [2, 4]:
            for h, h_label in zip(self.h_values, self.h_labels):
                key = f'order{order}_{h_label}'
                d2psi_fd = self.qho.second_derivative_fd(self.x, h=h, order=order)
                error = np.abs(d2psi_fd - self.d2psi_analytical)
                results[key] = {
                    'approximation': d2psi_fd,
                    'error': error,
                    'h': h,
                    'h_label': h_label,
                    'order': order
                }
        
        return results
    
    def create_interactive_plot(self):
        """
        Create interactive plot with checkboxes for selecting which curves to display
        """
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, 
                             left=0.3, right=0.95, top=0.95, bottom=0.05)
        
        # Main plots
        ax1 = fig.add_subplot(gs[0, :])  # Second derivative comparison
        ax2 = fig.add_subplot(gs[1, 0])  # Error vs x (2nd order)
        ax3 = fig.add_subplot(gs[1, 1])  # Error vs x (4th order)
        ax4 = fig.add_subplot(gs[1, 2])  # Error vs h at specific point
        
        # Plot analytical reference with MORE points for smooth curve (200 points)
        # Make reference line THINNER
        x_analytical = np.linspace(self.x.min(), self.x.max(), 200)
        d2psi_analytical_smooth = (x_analytical**2 - 1) * np.exp(-x_analytical**2 / 2)
        line_ref, = ax1.plot(x_analytical, d2psi_analytical_smooth, 'k-', 
                            linewidth=1.5, label='Analytical (200 points)', zorder=10, alpha=0.8)
        
        # Initialize empty lines for finite difference results
        lines = {}
        colors_o2 = plt.cm.Reds(np.linspace(0.4, 0.9, len(self.h_values)))
        colors_o4 = plt.cm.Blues(np.linspace(0.4, 0.9, len(self.h_values)))
        
        # Create lines for each configuration
        # Use 'o' and 's' only (no connecting lines)
        line_idx = 0
        for i, (h, h_label) in enumerate(zip(self.h_values, self.h_labels)):
            # Order 2 - only markers, no line
            key_o2 = f'order2_{h_label}'
            line, = ax1.plot([], [], 'o', color=colors_o2[i], 
                           markersize=7, alpha=0.8, 
                           label=f'O2, h={h_label}')
            lines[key_o2] = {
                'line_main': line,
                'visible': False
            }
            
            # Order 4 - only markers, no line
            key_o4 = f'order4_{h_label}'
            line, = ax1.plot([], [], 's', color=colors_o4[i], 
                           markersize=7, alpha=0.8,
                           label=f'O4, h={h_label}')
            lines[key_o4] = {
                'line_main': line,
                'visible': False
            }
        
        # Setup axes
        ax1.set_xlabel('Position x', fontsize=12)
        ax1.set_ylabel('d²ψ₀/dx²', fontsize=12)
        ax1.set_title('Second Derivative of Ground State Wavefunction (30 evaluation points)', 
                     fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        # NO LEGEND in top plot
        
        ax2.set_xlabel('Position x', fontsize=11)
        ax2.set_ylabel('Absolute Error', fontsize=11)
        ax2.set_title('Error: 2nd Order Finite Difference', fontsize=12, fontweight='bold')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        ax3.set_xlabel('Position x', fontsize=11)
        ax3.set_ylabel('Absolute Error', fontsize=11)
        ax3.set_title('Error: 4th Order Finite Difference', fontsize=12, fontweight='bold')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        ax4.set_xlabel('Step size h', fontsize=11)
        ax4.set_ylabel('Absolute Error at x=1', fontsize=11)
        ax4.set_title('Error vs Step Size (x=1)', fontsize=12, fontweight='bold')
        ax4.set_xscale('log')
        ax4.set_yscale('log')
        ax4.grid(True, alpha=0.3)
        
        # Create checkboxes
        checkbox_ax = fig.add_axes([0.02, 0.05, 0.22, 0.9])
        checkbox_ax.set_title('Select configurations:', fontsize=11, fontweight='bold', loc='left')
        
        # Checkbox labels
        labels = []
        for h_label in self.h_labels:
            labels.append(f'Order 2, h={h_label}')
        for h_label in self.h_labels:
            labels.append(f'Order 4, h={h_label}')
        
        # Initialize all as unchecked
        visibility = [False] * len(labels)
        
        check = CheckButtons(checkbox_ax, labels, visibility)
        
        # Style checkboxes (handle different matplotlib versions)
        try:
            # Newer matplotlib versions
            for i, rect in enumerate(check.rectangles):
                if i < len(self.h_values):  # Order 2
                    rect.set_facecolor(colors_o2[i])
                else:  # Order 4
                    rect.set_facecolor(colors_o4[i - len(self.h_values)])
                rect.set_alpha(0.3)
        except AttributeError:
            # Older matplotlib versions - skip styling
            pass
        
        def update_plots(label):
            """Update plot when checkbox is clicked"""
            # Determine which configuration was toggled
            if 'Order 2' in label:
                h_label = label.split('h=')[1]
                key = f'order2_{h_label}'
                order = 2
                ax_error = ax2
                color_idx = self.h_labels.index(h_label)
                color = colors_o2[color_idx]
            else:  # Order 4
                h_label = label.split('h=')[1]
                key = f'order4_{h_label}'
                order = 4
                ax_error = ax3
                color_idx = self.h_labels.index(h_label)
                color = colors_o4[color_idx]
            
            # Toggle visibility
            lines[key]['visible'] = not lines[key]['visible']
            
            # Update main plot (use 30 evaluation points from self.x)
            if lines[key]['visible']:
                data = self.results[key]
                lines[key]['line_main'].set_data(self.x, data['approximation'])
            else:
                lines[key]['line_main'].set_data([], [])
            
            # Redraw error plots
            ax2.clear()
            ax3.clear()
            
            # Replot visible error curves - with connecting lines
            for k, line_dict in lines.items():
                if line_dict['visible']:
                    data = self.results[k]
                    if data['order'] == 2:
                        color_idx = self.h_labels.index(data['h_label'])
                        ax2.plot(self.x, data['error'], 'o-', color=colors_o2[color_idx],
                               linewidth=2, markersize=5, label=f"h={data['h_label']}", alpha=0.7)
                    else:
                        color_idx = self.h_labels.index(data['h_label'])
                        ax3.plot(self.x, data['error'], 's-', color=colors_o4[color_idx],
                               linewidth=2, markersize=5, label=f"h={data['h_label']}", alpha=0.7)
            
            # Restore axis properties
            ax2.set_xlabel('Position x', fontsize=11)
            ax2.set_ylabel('Absolute Error', fontsize=11)
            ax2.set_title('Error: 2nd Order Finite Difference', fontsize=12, fontweight='bold')
            ax2.set_yscale('log')
            ax2.grid(True, alpha=0.3)
            if ax2.get_lines():
                ax2.legend(fontsize=9)
            
            ax3.set_xlabel('Position x', fontsize=11)
            ax3.set_ylabel('Absolute Error', fontsize=11)
            ax3.set_title('Error: 4th Order Finite Difference', fontsize=12, fontweight='bold')
            ax3.set_yscale('log')
            ax3.grid(True, alpha=0.3)
            if ax3.get_lines():
                ax3.legend(fontsize=9)
            
            # Update error vs h plot (at x=1)
            ax4.clear()
            x_test_idx = np.argmin(np.abs(self.x - 1.0))  # Find index closest to x=1
            
            errors_o2 = []
            errors_o4 = []
            h_vals_o2 = []
            h_vals_o4 = []
            
            for k, line_dict in lines.items():
                if line_dict['visible']:
                    data = self.results[k]
                    error_at_x1 = data['error'][x_test_idx]
                    if data['order'] == 2:
                        errors_o2.append(error_at_x1)
                        h_vals_o2.append(data['h'])
                    else:
                        errors_o4.append(error_at_x1)
                        h_vals_o4.append(data['h'])
            
            if errors_o2:
                ax4.plot(h_vals_o2, errors_o2, 'o--', color='red', 
                        markersize=8, linewidth=2, label='Order 2', alpha=0.7)
            if errors_o4:
                ax4.plot(h_vals_o4, errors_o4, 's-', color='blue', 
                        markersize=8, linewidth=2, label='Order 4', alpha=0.7)
            
            # Add reference scaling lines
            if errors_o2 or errors_o4:
                h_ref = np.array([1e-6, 1e-4])
                if errors_o2:
                    # O(h²) scaling
                    ax4.plot(h_ref, 1e-2 * (h_ref/1e-5)**2, ':', color='red', 
                            alpha=0.5, linewidth=1.5, label='O(h²) scaling')
                if errors_o4:
                    # O(h⁴) scaling
                    ax4.plot(h_ref, 1e-6 * (h_ref/1e-5)**4, ':', color='blue', 
                            alpha=0.5, linewidth=1.5, label='O(h⁴) scaling')
            
            ax4.set_xlabel('Step size h', fontsize=11)
            ax4.set_ylabel('Absolute Error at x=1', fontsize=11)
            ax4.set_title('Error vs Step Size (x=1)', fontsize=12, fontweight='bold')
            ax4.set_xscale('log')
            ax4.set_yscale('log')
            ax4.grid(True, alpha=0.3)
            if ax4.get_lines():
                ax4.legend(fontsize=9)
            
            fig.canvas.draw_idle()
        
        # Connect checkbox callback
        check.on_clicked(update_plots)
        
        plt.suptitle('Interactive Finite Difference Error Analysis - Ground State ψ₀(x)', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.show()
    
    def print_error_summary(self):
        """
        Print summary of errors for all configurations
        """
        x_test_idx = np.argmin(np.abs(self.x - 1.0))
        x_actual = self.x[x_test_idx]
        analytical_val = self.d2psi_analytical[x_test_idx]
        
        print("\n" + "="*80)
        print(f"Error Summary at x ≈ {x_actual:.6f} (closest to x=1.0 in 30-point grid)")
        print("="*80)
        print(f"{'Order':<8} {'h':<12} {'Error':<20} {'Analytical':<20} {'FD Approx':<20}")
        print("-"*80)
        
        for order in [2, 4]:
            for h_label in self.h_labels:
                key = f'order{order}_{h_label}'
                data = self.results[key]
                error = data['error'][x_test_idx]
                fd_val = data['approximation'][x_test_idx]
                
                print(f"{order:<8} {h_label:<12} {error:<20.10e} "
                      f"{analytical_val:<20.10f} {fd_val:<20.10f}")
        
        print("="*80 + "\n")
    
    def plot_error_vs_h(self, x_test=1.0):
        """
        Create a standalone plot of error vs step size h
        Shows the convergence rate for both 2nd and 4th order methods
        Uses 13 h values from 0.1 to 1e-7
        
        Parameters:
        -----------
        x_test : float
            Position at which to evaluate the error
        """
        # Find index closest to x_test
        x_test_idx = np.argmin(np.abs(self.x - x_test))
        
        # Collect errors for each h (using full range)
        h_vals = []
        errors_o2 = []
        errors_o4 = []
        
        for h in self.h_values_full:
            h_vals.append(h)
            
            # Calculate d2psi for this h
            d2psi_o2 = self.qho.second_derivative_fd(self.x[x_test_idx], h=h, order=2)
            d2psi_o4 = self.qho.second_derivative_fd(self.x[x_test_idx], h=h, order=4)
            
            # Calculate errors
            error_o2 = abs(d2psi_o2 - self.d2psi_analytical[x_test_idx])
            error_o4 = abs(d2psi_o4 - self.d2psi_analytical[x_test_idx])
            
            errors_o2.append(error_o2)
            errors_o4.append(error_o4)
        
        h_vals = np.array(h_vals)
        errors_o2 = np.array(errors_o2)
        errors_o4 = np.array(errors_o4)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Plot errors
        ax.plot(h_vals, errors_o2, 'ro-', markersize=10, linewidth=2.5, 
               label='2nd Order Finite Difference', alpha=0.8)
        ax.plot(h_vals, errors_o4, 'bs-', markersize=10, linewidth=2.5, 
               label='4th Order Finite Difference', alpha=0.8)
        
        # Add reference lines for O(h²) and O(h⁴) scaling
        h_ref = np.logspace(-7, -3, 100)  # From 1e-7 to 1e-3
        

        # Styling
        ax.set_xlabel('Step size h', fontsize=14, fontweight='bold')
        ax.set_ylabel('Absolute Error |Numerical - Analytical|', fontsize=14, fontweight='bold')
        ax.set_title(f'Finite Difference Error vs Step Size\n' + 
                    f'Ground State ψ₀(x), evaluated at x = {x_test}',
                    fontsize=16, fontweight='bold')
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1e-7, 1e-1)  # Set x-axis range from 1e-7 (left) to 1e-1 (right)
        ax.invert_xaxis()  # Invert so 1e-1 is on the left, 1e-7 on the right
        ax.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
        ax.legend(fontsize=12, loc='best', framealpha=0.9)
        
        # Add text annotation explaining the round-off error region
        textstr = f'ψ₀(x) = exp(-x²/2)\n'
        textstr += f'd²ψ₀/dx²|ₓ₌₁ = {self.d2psi_analytical[x_test_idx]:.6f}\n\n'
        textstr += 'Note: Error increases for very small h\n'
        textstr += 'due to round-off/floating-point precision'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.65, 0.95, textstr, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        plt.show()


# ============================================================================
# Main execution
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("Interactive Finite Difference Error Analysis")
    print("Ground State Wavefunction ψ₀(x) = exp(-x²/2)")
    print("="*80)
    
    # Create analyzer
    analyzer = FiniteDifferenceErrorAnalyzer(n_points=30, x_range=(-4, 4))
    
    # Print error summary
    analyzer.print_error_summary()
    
    # First: Show error vs h plot
    print("\nPlot 1: Error vs Step Size")
    print("This plot shows how the error decreases with smaller step sizes.")
    print("Close the plot window to continue to the interactive plot.\n")
    analyzer.plot_error_vs_h(x_test=1.0)
    
    # Second: Create interactive plot
    print("\nPlot 2: Interactive Error Analysis")
    print("Use checkboxes to select which finite difference configurations to display.")
    print("You can select multiple configurations simultaneously.")
    analyzer.create_interactive_plot()
