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

V0 = 100e-9   # 1 µL = 1e-9 m^-3
R0 = (3*V0/(2*np.pi))**(1/3)  # 等体积球半径 (m)

Bo = rho * g * R0**2 / sigma
print(f"Bond number Bo = {Bo:.4f}")

# 体积惩罚系数（适当降低，避免压制形变）
lambda_penalty = 1e12

# 勒让德多项式阶数
N_legendre = 30

# 数值积分点数
n_theta = 300

# 输出目录
output_dir = r"C:\Users\\45556\Desktop\学习\毕设\代码\结果\我完蛋了\test1\V0=100 叠加"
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
# 6. 初始化系数
# ==========================
coeffs0 = np.random.randn(N_legendre) * 0.001   # 微小扰动

# 验证半球质心
V_check, S_la_check, R_b_check, h_c_check = compute_geometry(coeffs0)
h_c_theory = 3 * R0 / 8
print(f"半球质心理论: {h_c_theory:.6e} m, 计算: {h_c_check:.6e} m, 误差: {abs(h_c_check-h_c_theory)/h_c_theory*100:.4f}%")
coeffs_history = []  # 保存每一步的最优系数

# ==========================
# 7. 同伦路径优化（使用 Adam）
# ==========================
bounds = [(-0.5, 0.5) for _ in range(N_legendre)]

g_values = np.linspace(0.0, g, 8)   # 分25步，更平滑
coeffs_current = np.zeros(N_legendre)

print("\n====== 开始同伦优化 (Adam) ======")
for step, g_step in enumerate(g_values, start=1):
    g = g_step
    Bo = rho * g * R0**2 / sigma
    print(f"\n--- 同伦阶段 {step}/{len(g_values)}  重力 g = {g:.3f}  邦德数 Bo = {Bo:.4f} ---")

    # 使用 Adam 优化当前重力下的形状
    coeffs_opt, final_energy = adam_optimize(
        free_energy,
        coeffs_current,
        bounds,
        max_iter=2000,          # 足够迭代
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        ftol=1e-14,
        gtol=1e-12,
        verbose=True
    )
    coeffs_current = coeffs_opt
    coeffs_history.append(coeffs_current.copy())

print(f"\n====== 同伦优化完成 ======")
print("最优系数（前10个）:", coeffs_current[:10])

# ==========================
# 8. 叠加轮廓绘图
# ==========================
theta_plot = np.linspace(0, np.pi/2, 500)
plt.figure(figsize=(8, 6))

# 为每条轮廓线设置颜色映射（从浅到深）
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(coeffs_history)))

for idx, coeffs in enumerate(coeffs_history):
    x_plot, z_plot = contour_xy(theta_plot, coeffs)
    # 将坐标单位转换为 mm
    x_mm = x_plot * 1000
    z_mm = z_plot * 1000
    # 绘制完整剖面（对称）
    x_full = np.concatenate([-x_mm[::-1], x_mm])
    z_full = np.concatenate([z_mm[::-1], z_mm])
    # 每条线标注对应的邦德数（取两位有效数字）
    g_this = g_values[idx]
    Bo_this = rho * g_this * R0**2 / sigma
    label_str = f"Bo={Bo_this:.2e}"
    plt.plot(x_full, z_full, color=colors[idx], linewidth=2, label=label_str)

plt.xlabel('x (mm)')
plt.ylabel('z (mm)')
plt.title(f'Droplet shape evolution (θ={theta_deg:.0f}°, V₀={V0*1e9:.0f} uL)')
plt.axis('equal')
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right', fontsize=8, ncol=2)
plt.tight_layout()

# 保存为论文用图（推荐PDF矢量格式）
save_path = os.path.join(output_dir, "droplet_overlay.pdf")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
print(f"叠加轮廓图已保存至: {save_path}")

plt.show(block=False)
plt.pause(0.01)

# 后续的体积和参数保存部分可以保留，但需注意 V_final 要使用最后一步的系数
V_final, _, _, _ = compute_geometry(coeffs_current)
print(f"\n最终体积: {V_final*1e9:.3f} nL, 相对误差: {(V_final-V0)/V0*100:.3f}%")
# 计算最后一步形状的最小径向距离
r_vals = R0 + R0 * L[:, 1:] @ coeffs_current
r_min = np.min(r_vals)
# 保存参数
params = {
    "模拟时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "表面张力系数 (N/m)": sigma,
    "密度 (kg/m^3)": rho,
    "重力加速度 (m/s^2)": g,
    "接触角 (度)": theta_deg,
    "液滴目标体积 (µL)": V0*1e9,
    "邦德数 Bo": Bo,
    "勒让德阶数": N_legendre,
    "体积惩罚系数": lambda_penalty,
    "优化算法": "Adam",
    "最小径向距离 (mm)": r_min*1000,
    "最终体积 (µL)": V_final*1e9,
    "体积相对误差 (%)": (V_final-V0)/V0*100,
    "最优系数 (前10)": coeffs_current[:10]
}
txt_path = os.path.join(output_dir, "parameters.txt")
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("===== 液滴形状优化参数 =====\n\n")
    for key, value in params.items():
        if isinstance(value, (int, float, np.floating)):
            f.write(f"{key}: {value:.6e}\n")
        else:
            f.write(f"{key}: {value}\n")
print(f"参数已保存至: {txt_path}")

print("\n所有操作完成，关闭图形窗口退出。")
plt.pause(86400)