import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy.special import eval_legendre
from scipy.integrate import quad
import os
from datetime import datetime

# ==========================
# 1. 物理参数设定（国际单位制）
# ==========================
sigma = 0.072        # 表面张力系数 (N/m) 水为例
rho = 1000.0         # 密度 (kg/m^3)
g = 9.8              # 重力加速度 (m/s^2)
theta_deg = 90.0     # 接触角 (度)  亲水/疏水可调
theta = np.deg2rad(theta_deg)


# 体积惩罚系数（适当降低，避免压制形变）
lambda_penalty = 1e12

# ==========================
# 多体积实验设置
# ==========================
volume_list = [1, 5, 10, 20, 40, 80, 160, 320, 640, 1000]  # 单位 µL
# 惩罚系数基准：100 µL 对应 1e12。体积每减小10倍，系数增大100倍。
def get_lambda_for_volume(V_uL):
    """根据目标体积返回合适的体积惩罚系数"""
    V_ref = 100.0          # 参考体积 (µL)
    lambda_ref = 1e12       # 参考惩罚系数
    # 体积缩小一个数量级，系数扩大两个数量级
    return lambda_ref * (V_ref / V_uL) ** 2

# 勒让德多项式阶数
N_legendre = 30

# 数值积分点数
n_theta = 300

# 输出目录
output_dir = r"C:\Users\\45556\Desktop\学习\毕设\代码\结果\我完蛋了\test1\几何趋势图"
os.makedirs(output_dir, exist_ok=True)

# ==========================
# 2. 勒让德多项式与轮廓计算
# ==========================
theta_vals = np.linspace(0, np.pi/2, n_theta)
x_cos = np.cos(theta_vals)
L = np.zeros((n_theta, N_legendre+1))
for n in range(N_legendre+1):
    L[:, n] = eval_legendre(n, x_cos)

def legendre_poly(n, x):
    return eval_legendre(n, x)

def contour_r(theta, coeffs):
    x = np.cos(theta)
    r = R0
    for n, an in enumerate(coeffs, start=1):
        r += R0 * an * legendre_poly(n, x)
    return r

def contour_xy(theta, coeffs):
    r = contour_r(theta, coeffs)
    x = r * np.sin(theta)
    z = r * np.cos(theta)
    return x, z

# ==========================
# 3. 几何量数值积分
# ==========================
def compute_geometry(coeffs):
    r_vals = R0 + R0 * L[:, 1:] @ coeffs
    if np.any(r_vals <= 0):
        return -1, -1, -1, -1
    x_vals = r_vals * np.sin(theta_vals)
    z_vals = r_vals * np.cos(theta_vals)

    dz = np.abs(np.diff(z_vals))
    x_left = x_vals[:-1]
    x_right = x_vals[1:]
    dV = np.pi / 3.0 * dz * (x_left**2 + x_left*x_right + x_right**2)
    V = np.sum(dV)
    z_mid = (z_vals[:-1] + z_vals[1:]) / 2
    h_c = np.sum(z_mid * dV) / V if V > 0 else 0

    dr = np.gradient(r_vals, theta_vals)
    integrand = r_vals * np.sin(theta_vals) * np.sqrt(dr**2 + r_vals**2)
    S_la = 2 * np.pi * np.trapezoid(integrand, theta_vals)

    R_b = r_vals[-1]
    return V, S_la, R_b, h_c

def free_energy(coeffs):
    V, S_la, R_b, h_c = compute_geometry(coeffs)
    if V <= 0:
        return 1e20
    S_sa = np.pi * R_b**2
    F_s = sigma * S_la - sigma * np.cos(theta) * S_sa
    F_g = rho * g * V * h_c
    penalty = lambda_penalty * (V - V0)**2

    return F_s + F_g + penalty

# ==========================
# 4. 梯度计算（中心差分）
# ==========================
def numerical_gradient(fun, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i]  += eps
        x_minus[i] -= eps
        grad[i] = (fun(x_plus) - fun(x_minus)) / (2*eps)
    return grad

# ==========================
# 5. Adam 优化器实现
# ==========================
def adam_optimize(fun, x0, bounds, max_iter=5000, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                  ftol=1e-12, gtol=1e-10, callback=None, verbose=False):
    """
    使用 Adam 算法最小化目标函数。
    bounds: 列表 [(low, high)]，长度与 x0 相同。
    """
    x = x0.copy()
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    t = 0
    f_prev = fun(x)

    for epoch in range(max_iter):
        t += 1
        # 计算梯度
        grad = numerical_gradient(fun, x, eps=1e-6)
        # Adam 更新
        m = betas[0] * m + (1 - betas[0]) * grad
        v = betas[1] * v + (1 - betas[1]) * (grad**2)
        m_hat = m / (1 - betas[0]**t)
        v_hat = v / (1 - betas[1]**t)
        x_new = x - lr * m_hat / (np.sqrt(v_hat) + eps)

        # 投影到边界内
        x_new = np.clip(x_new, low, high)

        # 计算新能量
        f_new = fun(x_new)
        # 检查是否发散（非有限值）
        if not np.isfinite(f_new):
            if verbose:
                print(f"警告: 迭代 {epoch} 能量非有限，回退并降低学习率")
            lr *= 0.5
            continue

        # 评价收敛
        grad_norm = np.max(np.abs(grad))
        f_diff = abs(f_new - f_prev)

        if callback is not None:
            callback(x_new)

        if verbose and (epoch % 100 == 0 or epoch == 0):
            print(f"  Adam iter {epoch:5d}: energy={f_new:.6e}, |grad|={grad_norm:.3e}, Δf={f_diff:.3e}")

        # 判断收敛
        if grad_norm < gtol or f_diff < ftol:
            if verbose:
                print(f"  收敛: |grad|={grad_norm:.3e}, Δf={f_diff:.3e}")
            break

        x = x_new
        f_prev = f_new

        # 动态调整学习率（可选）
        if epoch % 200 == 0 and epoch > 0:
            lr *= 0.9

    return x, f_prev

# ==========================
# 6. 初始化结果存储
# ==========================
results = []  # 每个元素为字典，保存体积、系数、几何参数等
bounds = [(-0.5, 0.5) for _ in range(N_legendre)]
# ==========================
# 7. 循环不同体积进行优化
# ==========================
for idx_V, V_uL in enumerate(volume_list):
    V0_local = V_uL * 1e-9  # 转换为 m³
    lambda_local = get_lambda_for_volume(V_uL)
    
    # 更新全局变量（free_energy 函数会用到它们）
    V0 = V0_local
    lambda_penalty = lambda_local
    R0 = (3*V0/(2*np.pi))**(1/3)
    
    print(f"\n{'='*50}")
    print(f"处理体积: {V_uL:.0f} µL, R0 = {R0*1000:.3f} mm, lambda = {lambda_local:.2e}")
    print(f"{'='*50}")
    
    # 同伦重力序列
    g_values = np.linspace(0.0, g, 10)   # 可根据需要调整步数
    coeffs_current = np.zeros(N_legendre)
    
    for step, g_step in enumerate(g_values, start=1):
        # 临时修改全局重力加速度 g
        g_original = g
        g = g_step
        Bo = rho * g * R0**2 / sigma
        
        # 优化当前重力值下的形状
        coeffs_opt, final_energy = adam_optimize(
            free_energy,
            coeffs_current,
            bounds,
            max_iter=2000,
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            ftol=1e-14,
            gtol=1e-12,
            verbose=False  # 可设为 True 观察优化过程
        )
        coeffs_current = coeffs_opt
        
        # 恢复全局重力加速度
        g = g_original
        # 注意这里 Bo 的计算已经更新，但下面打印会用到最后一个 Bo
        Bo = rho * g * R0**2 / sigma
    
    # 同伦循环结束，得到真实重力下的最终形状
    V_final, S_la, R_b, h_c = compute_geometry(coeffs_current)
    h_apex = contour_r(0.0, coeffs_current)  # 顶点高度（θ=0时的z值）
    
    results.append({
        'V_uL': V_uL,
        'R0': R0,
        'Bo': Bo,
        'coeffs': coeffs_current,
        'h_apex': h_apex,
        'R_b': R_b,
        'h_c': h_c,
        'V_final': V_final,
        'lambda': lambda_local
    })
    
    print(f"体积 {V_uL:.0f} µL 优化完成: Bo = {Bo:.4e}, hapex/R0 = {h_apex/R0:.3f}, Rb/R0 = {R_b/R0:.3f}, hc/R0 = {h_c/R0:.4f}")
    print(f"  最终体积误差: {(V_final-V0)/V0*100:.4f}%")

print("\n====== 所有体积优化完成 ======")
# ==========================
# 9. 绘图 —— 方案三：几何参数随邦德数变化（线性标尺）
# ==========================
Bo_vals = np.array([res['Bo'] for res in results])
h_ratio = np.array([res['h_apex']/res['R0'] for res in results])
Rb_ratio = np.array([res['R_b']/res['R0'] for res in results])
hc_ratio = np.array([res['h_c']/res['R0'] for res in results])

fig, ax1 = plt.subplots(figsize=(7, 5))

ax1.plot(Bo_vals, h_ratio, 'o-', color='blue', linewidth=2, markersize=6, 
         label='$h_{\\rm apex}/R_0$')
ax1.plot(Bo_vals, Rb_ratio, 's-', color='red', linewidth=2, markersize=6, 
         label='$R_b/R_0$')
ax1.set_xlabel('Bond number $Bo$')
ax1.set_ylabel('Normalized height / radius', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(Bo_vals, hc_ratio, '^--', color='green', linewidth=2, markersize=6, 
         label='$h_c/R_0$')
ax2.set_ylabel('Normalized centroid height $h_c/R_0$', color='green')
ax2.tick_params(axis='y', labelcolor='green')
ax2.legend(loc='upper right')

plt.title('Geometric Parameters vs Bond Number')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'geometry_vs_Bo.pdf'), dpi=300)
plt.savefig(os.path.join(output_dir, 'geometry_vs_Bo.png'), dpi=300)
print("几何参数趋势图已保存")

plt.show(block=False)
plt.pause(0.01)


print("\n所有操作完成，关闭图形窗口退出。")
plt.pause(86400)