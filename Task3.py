"""
Project 3: Variational Quantum Monte Carlo
Task 3: The Hydrogen Atom - Finding Ground State

使用梯度下降法优化变分参数 θ，找到氢原子基态能量

Author: [Your Name]
Date: December 3, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
import time


class HydrogenAtom:
    """
    氢原子系统 - 使用变分蒙特卡洛方法
    
    Hamiltonian: H = -1/2 ∇² - 1/r
    Ansatz: ψ(r; θ) = exp(-θr)
    """
    
    def __init__(self):
        """初始化氢原子"""
        self.E_exact = -0.5  # 基态精确能量（理论值）
        
    def wavefunction(self, r, theta):
        """
        试探波函数: ψ(r; θ) = exp(-θr)
        
        Parameters:
        -----------
        r : array
            距离原点的距离 r = sqrt(x² + y² + z²)
        theta : float
            变分参数
            
        Returns:
        --------
        ψ(r; θ) : array
        """
        return np.exp(-theta * r)
    
    def probability_density(self, r, theta):
        """
        概率密度: ρ(r; θ) = |ψ(r; θ)|²
        
        Parameters:
        -----------
        r : array
            距离
        theta : float
            变分参数
            
        Returns:
        --------
        ρ(r; θ) : array
        """
        psi = self.wavefunction(r, theta)
        return psi**2
    
    def local_energy(self, r, theta):
        """
        局部能量: E_L(r; θ) = (1/ψ) H ψ
        
        对于 ψ = exp(-θr):
        ∇²ψ = (θ² - 2θ/r) ψ
        
        E_L = -1/2 * (1/ψ) * ∇²ψ - 1/r
            = -1/2 * (θ² - 2θ/r) - 1/r
            = -θ²/2 + θ/r - 1/r
            = -θ²/2 + (θ-1)/r
        
        Parameters:
        -----------
        r : array
            距离
        theta : float
            变分参数
            
        Returns:
        --------
        E_L(r; θ) : array
        """
        # 避免除以零
        r_safe = np.maximum(r, 1e-10)
        
        # 动能项: T = -1/2 * (1/ψ) * ∇²ψ = -1/2 * (θ² - 2θ/r) = -θ²/2 + θ/r
        kinetic = -theta**2 / 2.0
        potential_coulomb = -1.0 / r_safe  # 库仑势能: -1/r
        potential_theta = theta / r_safe   # 来自动能项的 θ/r 部分
        
        return kinetic + potential_theta + potential_coulomb
    
    def gradient_local_energy(self, r, theta):
        """
        局部能量关于 θ 的梯度: ∂E_L/∂θ
        
        E_L = -θ²/2 + (θ-1)/r
        
        ∂E_L/∂θ = -θ + 1/r
        
        Parameters:
        -----------
        r : array
            距离
        theta : float
            变分参数
            
        Returns:
        --------
        ∂E_L/∂θ : array
        """
        r_safe = np.maximum(r, 1e-10)
        return -theta + 1.0 / r_safe
    
    def gradient_log_psi(self, r, theta):
        """
        ln|ψ| 关于 θ 的梯度: ∂ln|ψ|/∂θ
        
        ψ = exp(-θr)
        ln|ψ| = -θr
        
        ∂ln|ψ|/∂θ = -r
        
        Parameters:
        -----------
        r : array
            距离
        theta : float
            变分参数
            
        Returns:
        --------
        ∂ln|ψ|/∂θ : array
        """
        return -r


def metropolis_sampler_3d(probability_func, n_samples=10000, n_burn=1000, 
                          step_size=1.0, x_init=None):
    """
    3D Metropolis-Hastings 采样器
    
    从概率分布 ρ(x, y, z) 中生成样本
    
    Parameters:
    -----------
    probability_func : callable
        函数 probability_func(r) 返回距离 r 处的概率密度
    n_samples : int
        采样数量
    n_burn : int
        Burn-in 步数
    step_size : float
        提议步长
    x_init : array or None
        初始位置 [x, y, z]
        
    Returns:
    --------
    positions : array (n_samples, 3)
        位置样本
    distances : array (n_samples,)
        距离样本 r = sqrt(x² + y² + z²)
    acceptance_rate : float
        接受率
    """
    if x_init is None:
        x_init = np.array([0.0, 0.0, 0.0])
    
    positions = []
    distances = []
    x_current = x_init.copy()
    r_current = np.linalg.norm(x_current)
    n_accepted = 0
    
    total_steps = n_burn + n_samples
    
    for i in range(total_steps):
        # 提议新位置（3D 高斯随机游走）
        x_proposed = x_current + np.random.normal(0, step_size, size=3)
        r_proposed = np.linalg.norm(x_proposed)
        
        # 计算接受概率
        rho_current = probability_func(r_current)
        rho_proposed = probability_func(r_proposed)
        
        if rho_current == 0:
            acceptance_prob = 1.0
        else:
            acceptance_prob = min(1.0, rho_proposed / rho_current)
        
        # 接受或拒绝
        if np.random.random() < acceptance_prob:
            x_current = x_proposed
            r_current = r_proposed
            n_accepted += 1
        
        # Burn-in 后收集样本
        if i >= n_burn:
            positions.append(x_current.copy())
            distances.append(r_current)
    
    acceptance_rate = n_accepted / total_steps
    
    return np.array(positions), np.array(distances), acceptance_rate


def verify_laplacian_3d(hydrogen, theta=1.0, n_test_points=100):
    """
    Feature 1: 验证数值 3D Laplacian 的准确性
    
    比较数值方法和解析方法计算的 Laplacian，测试不同的有限差分步长 h
    
    Parameters:
    -----------
    hydrogen : HydrogenAtom
        氢原子实例
    theta : float
        测试用的变分参数
    n_test_points : int
        测试点数量
        
    Returns:
    --------
    results : dict
        包含测试结果的字典
    """
    print("\n" + "="*80)
    print("3D Laplacian 验证")
    print("="*80)
    
    # 生成随机测试点
    np.random.seed(123)
    positions = np.random.randn(n_test_points, 3) * 2.0
    distances = np.linalg.norm(positions, axis=1)
    
    # 解析 Laplacian: ∇²ψ = (θ² - 2θ/r) ψ
    psi = hydrogen.wavefunction(distances, theta)
    laplacian_analytical = (theta**2 - 2*theta/distances) * psi
    
    # 测试不同的 h 值
    h_values = [1e-3, 1e-4, 1e-5, 1e-6]
    results = {'h_values': h_values, 'errors': [], 'relative_errors': []}
    
    print(f"\n在 {n_test_points} 个随机点上测试，θ = {theta}")
    print(f"{'h':<12} {'最大误差':<15} {'平均误差':<15} {'相对误差':<15}")
    print("-"*80)
    
    for h in h_values:
        # 数值 Laplacian（使用中心差分）
        laplacian_numerical = np.zeros_like(distances)
        for dim in range(3):  # x, y, z
            pos_plus = positions.copy()
            pos_minus = positions.copy()
            pos_plus[:, dim] += h
            pos_minus[:, dim] -= h
            
            r_plus = np.linalg.norm(pos_plus, axis=1)
            r_minus = np.linalg.norm(pos_minus, axis=1)
            
            psi_plus = hydrogen.wavefunction(r_plus, theta)
            psi_minus = hydrogen.wavefunction(r_minus, theta)
            
            # ∂²ψ/∂x² ≈ (ψ(x+h) - 2ψ(x) + ψ(x-h)) / h²
            laplacian_numerical += (psi_plus - 2*psi + psi_minus) / h**2
        
        # 计算误差
        errors = np.abs(laplacian_numerical - laplacian_analytical)
        max_error = np.max(errors)
        mean_error = np.mean(errors)
        relative_error = mean_error / np.mean(np.abs(laplacian_analytical))
        
        results['errors'].append(mean_error)
        results['relative_errors'].append(relative_error)
        
        print(f"{h:<12.1e} {max_error:<15.6e} {mean_error:<15.6e} {relative_error:<15.6e}")
    
    optimal_idx = np.argmin(results['errors'])
    print(f"\n最优 h = {h_values[optimal_idx]:.1e}，误差 = {results['errors'][optimal_idx]:.6e}")
    print("="*80)
    
    return results


def evaluate_unbiased_energy(hydrogen, theta, n_samples=50000):
    """
    Feature 2: 在固定 θ 下评估无偏能量
    
    使用大量样本精确计算给定 θ 下的能量，提供统计分析
    
    Parameters:
    -----------
    hydrogen : HydrogenAtom
        氢原子实例
    theta : float
        要评估的变分参数
    n_samples : int
        采样数量（更多样本 → 更高精度）
        
    Returns:
    --------
    results : dict
        包含能量统计的字典
    """
    print("\n" + "="*80)
    print(f"在 θ = {theta:.6f} 处进行无偏能量评估")
    print("="*80)
    
    # 定义概率函数
    def prob_func(r):
        return hydrogen.probability_density(r, theta)
    
    # 进行采样
    print(f"\n正在采样 {n_samples} 个样本...")
    start_time = time.time()
    
    positions, distances, accept_rate = metropolis_sampler_3d(
        prob_func, n_samples=n_samples, n_burn=2000, step_size=1.0,
        x_init=np.array([1.0, 0.0, 0.0])
    )
    
    sampling_time = time.time() - start_time
    
    # 计算局域能量
    E_local = hydrogen.local_energy(distances, theta)
    
    # 统计分析
    E_mean = np.mean(E_local)
    E_std = np.std(E_local)
    E_sem = E_std / np.sqrt(n_samples)  # 标准误差
    E_min = np.min(E_local)
    E_max = np.max(E_local)
    
    # 95% 置信区间
    confidence_95 = 1.96 * E_sem
    
    print(f"\n采样完成:")
    print(f"  样本数: {n_samples}")
    print(f"  接受率: {accept_rate:.2%}")
    print(f"  用时: {sampling_time:.2f} 秒")
    
    print(f"\n能量统计:")
    print(f"  ⟨E⟩ = {E_mean:.8f} ± {E_sem:.8f}")
    print(f"  σ(E) = {E_std:.8f}")
    print(f"  95% 置信区间: [{E_mean - confidence_95:.8f}, {E_mean + confidence_95:.8f}]")
    print(f"  范围: [{E_min:.6f}, {E_max:.6f}]")
    
    print(f"\n与精确值比较:")
    print(f"  E_exact = {hydrogen.E_exact:.8f}")
    print(f"  误差 = {abs(E_mean - hydrogen.E_exact):.8f}")
    print(f"  相对误差 = {abs(E_mean - hydrogen.E_exact) / abs(hydrogen.E_exact) * 100:.4f}%")
    
    # 检查精确值是否在置信区间内
    in_ci = (hydrogen.E_exact >= E_mean - confidence_95 and 
             hydrogen.E_exact <= E_mean + confidence_95)
    print(f"  精确值在 95% 置信区间内: {'是 ✓' if in_ci else '否 ✗'}")
    
    print("="*80)
    
    return {
        'theta': theta,
        'E_mean': E_mean,
        'E_std': E_std,
        'E_sem': E_sem,
        'confidence_95': confidence_95,
        'E_min': E_min,
        'E_max': E_max,
        'n_samples': n_samples,
        'acceptance_rate': accept_rate,
        'sampling_time': sampling_time
    }


def gradient_descent_with_decay(hydrogen, theta_init=1.0, eta_0=0.002, 
                                n_iterations=100, n_samples=10000, 
                                decay_rate=0.995, patience=10,
                                verbose=True):
    """
    使用衰减学习率的梯度下降法优化变分参数
    
    梯度公式（来自文章 Eq. 16）:
    ∂⟨H⟩/∂θ ≈ (2/N) Σᵢ [(E_L(rᵢ) - ⟨H⟩) * ∂ln|ψ(rᵢ)|/∂θ]
    
    学习率衰减:
    η(t) = η₀ * decay_rate^t
    
    Parameters:
    -----------
    hydrogen : HydrogenAtom
        氢原子实例
    theta_init : float
        初始参数值
    eta_0 : float
        初始学习率
    n_iterations : int
        最大迭代次数
    n_samples : int
        每次迭代的 MC 样本数
    decay_rate : float
        学习率衰减率（每次迭代后 η *= decay_rate）
    patience : int
        早停耐心值（能量不再改善时停止）
    verbose : bool
        是否打印详细信息
        
    Returns:
    --------
    results : dict
        包含优化历史的字典
    """
    
    print("\n" + "="*80)
    print("梯度下降优化 - 氢原子基态")
    print("="*80)
    print(f"\n初始参数:")
    print(f"  θ₀ = {theta_init:.6f}")
    print(f"  η₀ = {eta_0:.6f}")
    print(f"  衰减率 = {decay_rate:.6f}")
    print(f"  每次迭代样本数 = {n_samples}")
    print(f"  最大迭代次数 = {n_iterations}")
    print(f"  早停耐心值 = {patience}")
    print(f"\n理论最优: θ* = 1.0, E* = {hydrogen.E_exact:.6f}")
    print("-"*80)
    
    # 初始化
    theta = theta_init
    eta = eta_0
    
    # 记录历史
    history = {
        'iteration': [],
        'theta': [],
        'energy': [],
        'energy_std': [],
        'gradient': [],
        'learning_rate': [],
        'acceptance_rate': [],
        'time': []
    }
    
    best_energy = float('inf')
    patience_counter = 0
    
    # 开始优化
    start_time = time.time()
    
    if verbose:
        print(f"{'Iter':<6} {'θ':<12} {'⟨H⟩':<12} {'σ(H)':<10} {'∇θ⟨H⟩':<12} {'η':<10} {'Accept':<8} {'Time(s)':<8}")
        print("-"*80)
    
    for iteration in range(n_iterations):
        iter_start = time.time()
        
        # 1. 从当前 θ 对应的分布中采样
        def prob_func(r):
            return hydrogen.probability_density(r, theta)
        
        positions, distances, accept_rate = metropolis_sampler_3d(
            prob_func,
            n_samples=n_samples,
            n_burn=1000,
            step_size=1.0,
            x_init=np.array([1.0, 0.0, 0.0])
        )
        
        # 2. 计算局部能量
        E_local = hydrogen.local_energy(distances, theta)
        E_mean = np.mean(E_local)
        E_std = np.std(E_local)
        
        # 3. 计算梯度（使用解析公式 Eq. 16）
        # ∂⟨H⟩/∂θ = (2/N) Σᵢ [(E_L(rᵢ) - ⟨H⟩) * ∂ln|ψ(rᵢ)|/∂θ]
        grad_log_psi = hydrogen.gradient_log_psi(distances, theta)
        gradient = (2.0 / n_samples) * np.sum((E_local - E_mean) * grad_log_psi)
        
        # 4. 更新参数
        theta_new = theta - eta * gradient
        
        # 5. 确保 θ > 0 (物理约束)
        theta_new = max(theta_new, 0.01)
        
        # 6. 更新学习率（指数衰减）
        eta_new = eta_0 * (decay_rate ** iteration)
        
        # 7. 记录历史
        iter_time = time.time() - iter_start
        history['iteration'].append(iteration)
        history['theta'].append(theta)
        history['energy'].append(E_mean)
        history['energy_std'].append(E_std)
        history['gradient'].append(gradient)
        history['learning_rate'].append(eta)
        history['acceptance_rate'].append(accept_rate)
        history['time'].append(iter_time)
        
        # 8. 打印信息
        if verbose:
            print(f"{iteration:<6} {theta:<12.6f} {E_mean:<12.6f} {E_std:<10.6f} "
                  f"{gradient:<12.6f} {eta:<10.6f} {accept_rate:<8.2%} {iter_time:<8.3f}")
        
        # 9. 早停检查
        if E_mean < best_energy:
            best_energy = E_mean
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"\n早停: 能量在 {patience} 次迭代内未改善")
            break
        
        # 10. 检查收敛
        if abs(gradient) < 1e-9:
            print(f"\n收敛: 梯度 < 1e-9")
            break
        
        # 更新参数
        theta = theta_new
        eta = eta_new
    
    total_time = time.time() - start_time
    
    # 最终评估
    print("\n" + "-"*80)
    print("优化完成!")
    print("-"*80)
    print(f"总时间: {total_time:.2f} s")
    print(f"总迭代次数: {len(history['iteration'])}")
    print(f"\n最终结果:")
    print(f"  θ_optimal = {theta:.6f}")
    print(f"  E_optimal = {E_mean:.6f}")
    print(f"  理论值: θ* = 1.0, E* = {hydrogen.E_exact:.6f}")
    print(f"  误差: ΔE = {abs(E_mean - hydrogen.E_exact):.6f}")
    print("="*80)
    
    return {
        'theta_optimal': theta,
        'energy_optimal': E_mean,
        'history': history,
        'total_time': total_time
    }


def plot_optimization_results(results, hydrogen):
    """
    绘制优化结果
    
    Parameters:
    -----------
    results : dict
        优化结果
    hydrogen : HydrogenAtom
        氢原子实例
    """
    history = results['history']
    iterations = history['iteration']
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # 图1: 能量收敛曲线
    ax1.plot(iterations, history['energy'], 'b-', linewidth=2, label='⟨H⟩')
    ax1.axhline(hydrogen.E_exact, color='r', linestyle='--', linewidth=2, 
               label=f'Exact: E = {hydrogen.E_exact}')
    ax1.fill_between(iterations, 
                     np.array(history['energy']) - np.array(history['energy_std']),
                     np.array(history['energy']) + np.array(history['energy_std']),
                     alpha=0.3, color='blue', label='±σ')
    ax1.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Energy ⟨H⟩', fontsize=12, fontweight='bold')
    ax1.set_title('Energy Convergence', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 图2: θ 收敛曲线
    ax2.plot(iterations, history['theta'], 'g-', linewidth=2, label='θ(t)')
    ax2.axhline(1.0, color='r', linestyle='--', linewidth=2, label='Optimal: θ* = 1.0')
    ax2.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Parameter θ', fontsize=12, fontweight='bold')
    ax2.set_title('Parameter Convergence', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # 图3: 梯度和学习率
    ax3_twin = ax3.twinx()
    line1 = ax3.plot(iterations, np.abs(history['gradient']), 'purple', 
                    linewidth=2, label='|∇θ⟨H⟩|')
    line2 = ax3_twin.plot(iterations, history['learning_rate'], 'orange', 
                         linewidth=2, label='η(t)', linestyle='--')
    
    ax3.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax3.set_ylabel('|Gradient|', fontsize=12, fontweight='bold', color='purple')
    ax3_twin.set_ylabel('Learning Rate η', fontsize=12, fontweight='bold', color='orange')
    ax3.set_title('Gradient & Learning Rate Decay', fontsize=14, fontweight='bold')
    ax3.set_yscale('log')
    ax3_twin.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, fontsize=11, loc='upper right')
    
    # 图4: 误差收敛（对数刻度）
    errors = np.abs(np.array(history['energy']) - hydrogen.E_exact)
    ax4.semilogy(iterations, errors, 'r-', linewidth=2, marker='o', 
                markersize=4, label='|E - E_exact|')
    ax4.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Absolute Error', fontsize=12, fontweight='bold')
    ax4.set_title('Energy Error (Log Scale)', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3, which='both')
    
    plt.suptitle('Hydrogen Atom Ground State Optimization\n' + 
                f'Final: θ = {results["theta_optimal"]:.6f}, E = {results["energy_optimal"]:.6f}',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_electron_density_2d(hydrogen, theta_optimal, n_samples=50000):
    """
    绘制电子密度投影到 x-y 平面的 2D 直方图
    
    Parameters:
    -----------
    hydrogen : HydrogenAtom
        氢原子实例
    theta_optimal : float
        优化后的参数
    n_samples : int
        采样数量
    """
    print("\n" + "="*80)
    print("生成电子密度图...")
    print("="*80)
    
    # 从优化的波函数采样
    def prob_func(r):
        return hydrogen.probability_density(r, theta_optimal)
    
    positions, distances, accept_rate = metropolis_sampler_3d(
        prob_func,
        n_samples=n_samples,
        n_burn=2000,
        step_size=1.0
    )
    
    print(f"采样完成: {n_samples} 个样本, 接受率 = {accept_rate:.2%}")
    
    # 提取 x, y 坐标
    x = positions[:, 0]
    y = positions[:, 1]
    
    # 绘制 2D 直方图
    fig, ax = plt.subplots(figsize=(10, 9))
    
    # 2D histogram
    h = ax.hist2d(x, y, bins=80, cmap='hot', density=True)
    plt.colorbar(h[3], ax=ax, label='Probability Density')
    
    ax.set_xlabel('x (Bohr radii)', fontsize=14, fontweight='bold')
    ax.set_ylabel('y (Bohr radii)', fontsize=14, fontweight='bold')
    ax.set_title(f'Hydrogen Atom Ground State Electron Density (x-y plane)\n' + 
                f'θ = {theta_optimal:.6f}, {n_samples} samples',
                fontsize=16, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# Main execution
# ============================================================================

if __name__ == "__main__":
    # 设置随机种子
    np.random.seed(42)
    
    print("\n" + "="*80)
    print("Task 3: Hydrogen Atom Ground State Optimization")
    print("Variational Monte Carlo with Gradient Descent")
    print("="*80)
    
    # 创建氢原子实例
    hydrogen = HydrogenAtom()
    
    # ========== Feature 1: 验证 3D Laplacian ==========
    print("\n[Feature 1] 验证数值 Laplacian 的准确性")
    laplacian_results = verify_laplacian_3d(hydrogen, theta=1.0, n_test_points=100)
    
    # ========== 运行梯度下降优化 ==========
    print("\n[Optimization] 开始梯度下降优化")
    results = gradient_descent_with_decay(
        hydrogen,
        theta_init=0.3,      # 初始参数（远离最优值以测试收敛）
        eta_0=0.07,         # 初始学习率
        n_iterations=200,    # 最大迭代次数
        n_samples=14000,     # 每次迭代的样本数
        decay_rate=0.999,     # 学习率衰减率
        patience=70,         # 早停耐心值
        verbose=True         # 打印详细信息
    )
    
    # ========== Feature 2: 无偏能量评估 ==========
    print("\n[Feature 2] 精确评估能量")
    
    # 在优化得到的 θ 处评估
    print(f"\n>>> 评估优化后的 θ_opt = {results['theta_optimal']:.6f}")
    energy_results_opt = evaluate_unbiased_energy(
        hydrogen, 
        theta=results['theta_optimal'], 
        n_samples=50000
    )
    
    # 在理论最优值 θ=1.0 处评估
    print(f"\n>>> 评估理论最优值 θ = 1.0")
    energy_results_exact = evaluate_unbiased_energy(
        hydrogen, 
        theta=1.0, 
        n_samples=50000
    )
    
    # ========== 绘制结果 ==========
    # 绘制优化结果
    plot_optimization_results(results, hydrogen)
    
    # 绘制电子密度
    plot_electron_density_2d(hydrogen, results['theta_optimal'], n_samples=50000)
    
    print("\n" + "="*80)
    print("Task 3 完成!")
    print("="*80)

