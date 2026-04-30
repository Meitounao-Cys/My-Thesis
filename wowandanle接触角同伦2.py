import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from scipy.special import eval_legendre
import os
from datetime import datetime

# ==========================
# 1. 物理参数
# ==========================
sigma = 0.072        # N/m (水)
rho = 1000.0         # kg/m³
g_target = 9.8       # m/s²

V0 = 50e-9          # 100 µL
R0 = (3*V0/(2*np.pi))**(1/3)

lambda_penalty = 1e12
N_legendre = 30
n_theta = 300

# 输出目录
output_dir = r"C:\Users\45556\Desktop\学习\毕设\代码\结果\我完蛋了\test2\接触角同伦"
os.makedirs(output_dir, exist_ok=True)

# ==========================
# 2. 勒让德多项式与几何工具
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
# 3. 几何量积分与自由能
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
    dV = np.pi/3.0 * dz * (x_left**2 + x_left*x_right + x_right**2)
    V = np.sum(dV)
    z_mid = (z_vals[:-1] + z_vals[1:])/2
    h_c = np.sum(z_mid * dV) / V if V > 0 else 0

    dr = np.gradient(r_vals, theta_vals)
    integrand = r_vals * np.sin(theta_vals) * np.sqrt(dr**2 + r_vals**2)
    S_la = 2*np.pi * np.trapezoid(integrand, theta_vals)
    R_b = r_vals[-1]
    return V, S_la, R_b, h_c

# 注意：theta 和 g 是全局变量，在优化前会设定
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
# 4. 梯度与Adam优化器
# ==========================
def numerical_gradient(fun, x, eps=1e-6):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy(); x_minus = x.copy()
        x_plus[i] += eps; x_minus[i] -= eps
        grad[i] = (fun(x_plus) - fun(x_minus)) / (2*eps)
    return grad

def adam_optimize(fun, x0, bounds, max_iter=5000, lr=1e-3, betas=(0.9,0.999),
                  eps=1e-8, ftol=1e-12, gtol=1e-10, verbose=False):
    x = x0.copy()
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    m = np.zeros_like(x); v = np.zeros_like(x)
    t = 0
    f_prev = fun(x)
    for epoch in range(max_iter):
        t += 1
        grad = numerical_gradient(fun, x, eps=1e-6)
        m = betas[0]*m + (1-betas[0])*grad
        v = betas[1]*v + (1-betas[1])*(grad**2)
        m_hat = m / (1 - betas[0]**t)
        v_hat = v / (1 - betas[1]**t)
        x_new = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        x_new = np.clip(x_new, low, high)
        f_new = fun(x_new)
        if not np.isfinite(f_new):
            lr *= 0.5; continue
        grad_norm = np.max(np.abs(grad))
        f_diff = abs(f_new - f_prev)
        if verbose and (epoch%100==0 or epoch==0):
            print(f"  iter {epoch:4d}: E={f_new:.4e} |grad|={grad_norm:.2e} ΔE={f_diff:.2e}")
        if grad_norm < gtol or f_diff < ftol:
            break
        x = x_new
        f_prev = f_new
        if epoch%200 == 0 and epoch > 0:
            lr *= 0.9
    return x, f_prev

# ==========================
# 5. 实验模拟：遍历接触角 30°~150°
# ==========================
contact_angles = np.arange(30, 151, 15)   # 30,45,...,150
results_theta = []

for theta_target in contact_angles:
    print(f"\n========== 处理接触角 {theta_target}° ==========")
    # 第一阶段：重力同伦 (θ=90°)
    theta = np.deg2rad(90.0)
    g = 0.0
    coeffs_current = np.zeros(N_legendre)
    bounds = [(-0.5, 0.5) for _ in range(N_legendre)]
    
    # 快速重力同伦 (5步)
    for g_val in np.linspace(0.0, g_target, 5):
        g = g_val
        coeffs_current, _ = adam_optimize(free_energy, coeffs_current, bounds,
                                          max_iter=2000, verbose=False)
    
    # 第二阶段：接触角同伦 (90° -> theta_target)
    # 使用正弦映射加密亲水区 (小角度)
    t = np.linspace(0, 1, 15)   # 15步同伦
    if theta_target < 90:
        # 向小角度走：theta_start - (theta_start-theta_target)*sin(pi/2*t)
        theta_steps = 90 - (90 - theta_target) * np.sin(np.pi/2 * t)
    else:
        # 向大角度走：线性足够，也可用正弦映射（对称）
        theta_steps = 90 + (theta_target - 90) * np.sin(np.pi/2 * t)
    
    for theta_deg in theta_steps:
        theta = np.deg2rad(theta_deg)
        coeffs_current, _ = adam_optimize(free_energy, coeffs_current, bounds,
                                          max_iter=2000, verbose=False)
    
    # 最终形状几何量
    V_final, S_la, R_b, h_c = compute_geometry(coeffs_current)
    h_apex = contour_r(0.0, coeffs_current)   # 顶点高度 (θ=0)
    Bo_final = rho * g_target * R0**2 / sigma
    
    results_theta.append({
        'theta_deg': theta_target,
        'coeffs': coeffs_current.copy(),
        'R_b': R_b,
        'h_apex': h_apex,
        'h_c': h_c,
        'V_final': V_final,
        'Bo': Bo_final
    })
    print(f"θ={theta_target}° 完成: V_err={abs(V_final-V0)/V0*100:.4f}%  R_b={R_b*1000:.3f}mm  h_apex={h_apex*1000:.3f}mm")

# ==========================
# 6. 绘制绝对尺寸叠加轮廓图 (红色系)
# ==========================
theta_plot = np.linspace(0, np.pi/2, 500)
plt.figure(figsize=(10, 7))   # 绝对尺寸图需要稍大的画布

# 按接触角从大到小排序（疏水在上）
sorted_idx = np.argsort([res['theta_deg'] for res in results_theta])[::-1]
colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(results_theta)))

for idx, i in enumerate(sorted_idx):
    res = results_theta[i]
    coeffs = res['coeffs']
    theta_deg = res['theta_deg']
    
    # 计算绝对坐标（米），转换为毫米
    x_abs, z_abs = contour_xy(theta_plot, coeffs)
    x_mm = x_abs * 1000
    z_mm = z_abs * 1000
    
    # 对称拼接
    x_full = np.concatenate([-x_mm[::-1], x_mm])
    z_full = np.concatenate([z_mm[::-1], z_mm])
    
    plt.plot(x_full, z_full, color=colors[idx], linewidth=2,
             label=f'θ = {theta_deg}°')

plt.xlabel('x (mm)')
plt.ylabel('z (mm)')
plt.title('Equilibrium droplet profiles for different contact angles (absolute scale)')
plt.axis('equal')
plt.grid(True, alpha=0.3)
# 图例放在右上角，不加边框
plt.legend(loc='upper right', fontsize=9, ncol=2, frameon=False)
plt.tight_layout()

# 保存图片
output_path = os.path.join(output_dir, 'contact_angle_absolute_red.pdf')
plt.savefig(output_path, dpi=300)
plt.savefig(output_path.replace('.pdf', '.png'), dpi=300)
plt.show()

print("绝对尺寸叠加图已保存至:", output_path)