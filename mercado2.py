import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
from mpl_toolkits.mplot3d import Axes3D

# Configuración de estética visual para publicación/póster
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2

# =============================================================================
# 1. GENERACIÓN DE DATOS FINANCIEROS (Modelo Estocástico tipo Heston)
# =============================================================================
print("[1/4] Simulando dinámica de mercado (Retornos vs Volatilidad)...")
np.random.seed(42)
n_steps = 8000
dt = 0.01

# Parámetros del mercado
kappa = 2.0      # Velocidad de reversión a la media de la volatilidad
theta = 0.05     # Volatilidad a largo plazo
sigma_v = 0.3    # Volatilidad de la volatilidad (ruido)
rho = -0.7       # Efecto apalancamiento (correlación negativa retornos-volatilidad)

# Vectores
returns = np.zeros(n_steps)
volatility = np.zeros(n_steps)
volatility[0] = theta

# Simulación de Euler-Maruyama con ruido correlacionado
for t in range(1, n_steps):
    dW1 = np.random.normal(0, np.sqrt(dt))
    dW2 = rho * dW1 + np.sqrt(1 - rho**2) * np.random.normal(0, np.sqrt(dt))
    
    # Proceso de volatilidad (raíz cuadrada)
    vol_t = max(volatility[t-1], 0.001) # Evitar volatilidades negativas
    dVol = kappa * (theta - vol_t) * dt + sigma_v * np.sqrt(vol_t) * dW1
    volatility[t] = vol_t + dVol
    
    # Proceso de retornos (con salto estocástico)
    returns[t] = np.sqrt(volatility[t]) * dW2

# Espacio de Fase: Retorno (x) vs Volatilidad Realizada (y)
# Suavizamos la volatilidad para emular ventanas empíricas de mercado
x_data = returns
y_data = np.convolve(volatility, np.ones(10)/10, mode='same') 

# Limpiar valores extremos para el KDE
mask = (x_data > -0.4) & (x_data < 0.4) & (y_data < 0.2)
x_data = x_data[mask]
y_data = y_data[mask]

# =============================================================================
# 2. CONSTRUCCIÓN DE LA DENSIDAD DE PROBABILIDAD P(x, y)
# =============================================================================
print("[2/4] Calculando superficie de probabilidad P(x,y)...")
grid_size = 100
x_grid = np.linspace(x_data.min(), x_data.max(), grid_size)
y_grid = np.linspace(y_data.min(), y_data.max(), grid_size)
X, Y = np.meshgrid(x_grid, y_grid)

positions = np.vstack([X.ravel(), Y.ravel()])
values = np.vstack([x_data, y_data])
kernel = gaussian_kde(values, bw_method='silverman')
P = kernel(positions).reshape(X.shape)

P = P / np.sum(P)
epsilon = 1e-12
P_safe = P + epsilon

# =============================================================================
# 3. OPERADOR INVERSO (Filtro Topológico Financiero)
# =============================================================================
print("[3/4] Aplicando filtro topológico (Madelung-Bohm con Campo Gauge)...")
dx = x_grid[1] - x_grid[0]
dy = y_grid[1] - y_grid[0]

grad_P_y, grad_P_x = np.gradient(P_safe, dy, dx)
laplacian_P = np.gradient(grad_P_x, dx, axis=1) + np.gradient(grad_P_y, dy, axis=0)
grad_P_squared = grad_P_x**2 + grad_P_y**2

# Potencial Cuántico de Bohm (Volatilidad estocástica base)
V_bohm = 0.25 * ((laplacian_P / P_safe) - 0.5 * (grad_P_squared / (P_safe**2)))

# Descuento del Campo Gauge (Ciclo Económico: Pánico -> Recuperación -> Auge)
# Modelamos un vórtice asimétrico centrado en la media del mercado
vortex = (X - 0)**2 + (Y - theta)**2
zeeman_discount = 2.0 * vortex

V_structural = V_bohm - zeeman_discount

threshold = 0.005 * P.max()
V_masked = np.ma.masked_where(P < threshold, V_structural)
V_masked = V_masked - np.ma.min(V_masked)

# =============================================================================
# 4. COMPOSICIÓN DE LA FIGURA (PÓSTER)
# =============================================================================
print("[4/4] Renderizando figura financiera...")
fig = plt.figure(figsize=(12, 12), dpi=300)
gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1.3], wspace=0.3, hspace=0.3)

# --- PANEL A: Trayectoria en el Espacio de Fase ---
ax1 = fig.add_subplot(gs[0, 0])
# Graficamos la trayectoria conectada por líneas finas para mostrar la dinámica
ax1.plot(x_data[:2000], y_data[:2000], color='gray', alpha=0.3, linewidth=0.5)
sc = ax1.scatter(x_data[:2000], y_data[:2000], c=np.arange(2000), cmap='viridis', s=10, alpha=0.8)
ax1.set_title("A. Dinámica del Mercado\n(Trayectoria Retorno-Volatilidad)", fontsize=14, fontweight='bold', pad=10)
ax1.set_xlabel("Retorno Logarítmico $r$", fontsize=12)
ax1.set_ylabel("Volatilidad $\sigma$", fontsize=12)
cbar1 = fig.colorbar(sc, ax=ax1, orientation='vertical', fraction=0.046, pad=0.04)
cbar1.set_label('Tiempo $t$ (Ciclo Económico)', fontsize=10)

# --- PANEL B: Probabilidad Empírica P(x, y) ---
ax2 = fig.add_subplot(gs[0, 1])
contour = ax2.contourf(X, Y, P, levels=20, cmap='magma')
ax2.set_title("B. Probabilidad $P(x,y)$\n(Distribución de Cola Pesada)", fontsize=14, fontweight='bold', pad=10)
ax2.set_xlabel("Retorno Logarítmico $r$", fontsize=12)
ax2.set_ylabel("Volatilidad $\sigma$", fontsize=12)
cbar2 = fig.colorbar(contour, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
cbar2.set_label('Densidad $P$', fontsize=10)

# --- PANEL C: Paisaje Topológico 3D V(r) ---
ax3 = fig.add_subplot(gs[1, :], projection='3d')
surf = ax3.plot_surface(X, Y, V_masked, cmap='inferno_r', linewidth=0, 
                        antialiased=True, alpha=0.9, rstride=1, cstride=1)
ax3.set_title("C. Paisaje Topológico Estructural $V_{conf}(\mathbf{r})$\n(Descontando Energía Cinética Especulativa)", fontsize=16, fontweight='bold', pad=15)
ax3.set_xlabel("Retorno $r$", fontsize=11, labelpad=10)
ax3.set_ylabel("Volatilidad $\sigma$", fontsize=11, labelpad=10)
ax3.set_zlabel("Potencial $V(\mathbf{r})$", fontsize=11, labelpad=10)
ax3.view_init(elev=35, azim=230)
ax3.dist = 11

plt.savefig("resultado_poster_financiero.png", dpi=300, bbox_inches='tight')
plt.show()

print("¡Listo! Gráfico guardado como 'resultado_poster_financiero.png'.")
