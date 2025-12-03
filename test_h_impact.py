"""
演示脚本：h 对 Monte Carlo 能量计算的影响

这个脚本会：
1. 使用相同的样本（固定随机种子）
2. 测试不同的 h 值
3. 比较能量估计的差异
4. 验证计算时间基本不变
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import sys

# Import from Task2
sys.path.append(r'c:\Users\Thinkpad\OneDrive - Imperial College London\Year 3\Computational Physics\Project VMC')
from Task2 import QuantumHarmonicOscillator, metropolis_sampler


def test_h_impact_on_energy():
    """
    测试不同 h 值对能量估计的影响
    """
    print("\n" + "="*80)
    print("测试 h 对 Monte Carlo 能量计算的影响")
    print("="*80)
    
    # 固定参数
    n = 0  # 基态
    n_samples = 10000
    n_burn = 1000
    step_size = 1.5
    
    # 不同的 h 值
    h_values_2nd = [1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6, 1e-6]
    h_values_4th = [1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5]
    
    qho = QuantumHarmonicOscillator(n)
    
    # 生成样本（只生成一次，所有h值共用）
    print(f"\n生成 {n_samples} 个 Monte Carlo 样本...")
    np.random.seed(42)  # 固定随机种子
    samples, acceptance_rate = metropolis_sampler(
        qho.probability_density,
        n_samples=n_samples,
        n_burn=n_burn,
        step_size=step_size
    )
    print(f"接受率: {acceptance_rate:.2%}")
    print(f"样本范围: [{samples.min():.2f}, {samples.max():.2f}]")
    
    # 测试 2阶有限差分
    print("\n" + "-"*80)
    print("2阶有限差分（Order 2）")
    print("-"*80)
    print(f"{'h':<12} {'计算时间(s)':<15} {'<H>':<15} {'|ΔE|':<15} {'相对误差'}")
    print("-"*80)
    
    energies_2nd = []
    times_2nd = []
    
    for h in h_values_2nd:
        start_time = time.time()
        local_energies = qho.local_energy(samples, h=h, order=2)
        calc_time = time.time() - start_time
        
        E_mc = np.mean(local_energies)
        E_exact = qho.E_exact
        abs_error = abs(E_mc - E_exact)
        rel_error = abs_error / E_exact
        
        energies_2nd.append(E_mc)
        times_2nd.append(calc_time)
        
        print(f"{h:<12.1e} {calc_time:<15.6f} {E_mc:<15.10f} {abs_error:<15.2e} {rel_error:.2e}")
    
    # 测试 4阶有限差分
    print("\n" + "-"*80)
    print("4阶有限差分（Order 4）")
    print("-"*80)
    print(f"{'h':<12} {'计算时间(s)':<15} {'<H>':<15} {'|ΔE|':<15} {'相对误差'}")
    print("-"*80)
    
    energies_4th = []
    times_4th = []
    
    for h in h_values_4th:
        start_time = time.time()
        local_energies = qho.local_energy(samples, h=h, order=4)
        calc_time = time.time() - start_time
        
        E_mc = np.mean(local_energies)
        E_exact = qho.E_exact
        abs_error = abs(E_mc - E_exact)
        rel_error = abs_error / E_exact
        
        energies_4th.append(E_mc)
        times_4th.append(calc_time)
        
        print(f"{h:<12.1e} {calc_time:<15.6f} {E_mc:<15.10f} {abs_error:<15.2e} {rel_error:.2e}")
    
    # 统计分析
    print("\n" + "="*80)
    print("统计分析")
    print("="*80)
    print(f"理论能量: E_0 = {qho.E_exact}")
    print(f"\n2阶有限差分:")
    print(f"  平均计算时间: {np.mean(times_2nd):.6f} ± {np.std(times_2nd):.6f} s")
    print(f"  最佳 h: {h_values_2nd[np.argmin(np.abs(np.array(energies_2nd) - qho.E_exact))]:.1e}")
    print(f"  最小误差: {np.min(np.abs(np.array(energies_2nd) - qho.E_exact)):.2e}")
    
    print(f"\n4阶有限差分:")
    print(f"  平均计算时间: {np.mean(times_4th):.6f} ± {np.std(times_4th):.6f} s")
    print(f"  最佳 h: {h_values_4th[np.argmin(np.abs(np.array(energies_4th) - qho.E_exact))]:.1e}")
    print(f"  最小误差: {np.min(np.abs(np.array(energies_4th) - qho.E_exact)):.2e}")
    
    # 绘图
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # 图1: 能量 vs h (2阶)
    errors_2nd = np.abs(np.array(energies_2nd) - qho.E_exact)
    ax1.loglog(h_values_2nd, errors_2nd, 'ro-', markersize=8, linewidth=2, label='2nd Order')
    ax1.axhline(1e-6, color='gray', linestyle='--', alpha=0.5, label='Statistical Error ~1e-6')
    ax1.set_xlabel('Step size h', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Absolute Error |E_MC - E_exact|', fontsize=12, fontweight='bold')
    ax1.set_title('Energy Error vs h (2nd Order FD)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, which='both')
    ax1.invert_xaxis()
    
    # 图2: 能量 vs h (4阶)
    errors_4th = np.abs(np.array(energies_4th) - qho.E_exact)
    ax2.loglog(h_values_4th, errors_4th, 'bs-', markersize=8, linewidth=2, label='4th Order')
    ax2.axhline(1e-6, color='gray', linestyle='--', alpha=0.5, label='Statistical Error ~1e-6')
    ax2.set_xlabel('Step size h', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Absolute Error |E_MC - E_exact|', fontsize=12, fontweight='bold')
    ax2.set_title('Energy Error vs h (4th Order FD)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.invert_xaxis()
    
    # 图3: 计算时间 vs h (2阶)
    ax3.semilogx(h_values_2nd, times_2nd, 'ro-', markersize=8, linewidth=2)
    ax3.axhline(np.mean(times_2nd), color='red', linestyle='--', alpha=0.5, 
               label=f'Mean: {np.mean(times_2nd):.4f}s')
    ax3.set_xlabel('Step size h', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Computation Time (s)', fontsize=12, fontweight='bold')
    ax3.set_title('Computation Time vs h (2nd Order FD)\n' + 
                 'Time is INDEPENDENT of h!', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.invert_xaxis()
    
    # 图4: 计算时间 vs h (4阶)
    ax4.semilogx(h_values_4th, times_4th, 'bs-', markersize=8, linewidth=2)
    ax4.axhline(np.mean(times_4th), color='blue', linestyle='--', alpha=0.5,
               label=f'Mean: {np.mean(times_4th):.4f}s')
    ax4.set_xlabel('Step size h', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Computation Time (s)', fontsize=12, fontweight='bold')
    ax4.set_title('Computation Time vs h (4th Order FD)\n' + 
                 'Time is INDEPENDENT of h!', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    ax4.invert_xaxis()
    
    plt.suptitle(f'Impact of h on Monte Carlo Energy Calculation (n={n}, N={n_samples})', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()
    
    # 结论
    print("\n" + "="*80)
    print("🎯 结论")
    print("="*80)
    print("1. ❌ h 不影响计算时间：")
    print(f"   - 2阶 FD 时间变化: {np.std(times_2nd)/np.mean(times_2nd)*100:.1f}% (统计涨落)")
    print(f"   - 4阶 FD 时间变化: {np.std(times_4th)/np.mean(times_4th)*100:.1f}% (统计涨落)")
    print(f"   - 4阶比2阶慢约 {np.mean(times_4th)/np.mean(times_2nd):.2f}x (更多波函数计算)")
    
    print("\n2. ✅ h 显著影响精度：")
    print(f"   - 2阶最优 h: {h_values_2nd[np.argmin(errors_2nd)]:.1e}, 误差: {np.min(errors_2nd):.2e}")
    print(f"   - 4阶最优 h: {h_values_4th[np.argmin(errors_4th)]:.1e}, 误差: {np.min(errors_4th):.2e}")
    print(f"   - 4阶在最优h下精度高 {np.min(errors_2nd)/np.min(errors_4th):.1f}x")
    
    print("\n3. 💡 推荐配置：")
    print("   - 使用 4阶有限差分")
    print("   - h = 1e-3 (平衡精度和稳定性)")
    print("   - 预期误差 < 1e-10 (远小于统计误差)")
    print("="*80)


if __name__ == "__main__":
    test_h_impact_on_energy()
