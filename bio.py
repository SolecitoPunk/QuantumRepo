import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import gaussian_kde
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec

# Configuración de estética visual para publicación/póster
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.2

# =============================================================================
# 1. GENERACIÓN DE LA RED BIOLÓGICA (Modelo Clustered Scale-Free)
# =============================================================================
print("[1/4] Generando red biológica compleja con alta modularidad...")
num_nodes = 1500
m = 4  # Número de aristas por nuevo nodo
p = 0.6 # Alta probabilidad de formar triángulos (clustering)

# Generamos un grafo con propiedades de red metabólica/proteica real
G = nx.powerlaw_cluster_graph(n=num_nodes, m=m, p=p, seed=42)

# Extraemos métricas del espacio de estados 2D
degrees = np.array([d for n, d in G.degree()])
clustering = np.array([c for n, c in nx.clustering(G).items()])

# Log-transform en el grado para manejar la cola pesada
x_data = np.log1p(degrees)
y_data = clustering

# =============================================================================
# 2. CONSTRUCCIÓN DE LA DENSIDAD DE PROBABILIDAD P(x, y)
# =============================================================================
print("[2/4] Calculando superficie de probabilidad P(x,y) en el espacio de fase...")
grid_size = 100
x_grid = np.linspace(x_data.min(), x_data.max(), grid_size)
y_grid = np.linspace(y_data.min(), y_data.max(), grid_size)
X, Y = np.meshgrid(x_grid, y_grid)

# Kernel Density Estimation (KDE) suave en 2D
positions = np.vstack([X.ravel(), Y.ravel()])
values = np.vstack([x_data, y_data])
kernel = gaussian_kde(values, bw_method='silverman')
P = kernel(positions).reshape(X.shape)

# Normalización
P = P / np.sum(P)
epsilon = 1e-12
P_safe = P + epsilon

# =============================================================================
# 3. OPERADOR INVERSO (Madelung-Bohm con Campo Gauge Explícito)
# =============================================================================
print("[3/4] Aplicando operador inverso hidrodinámico V(r)...")
dx = x_grid[1] - x_grid[0]
dy = y_grid[1] - y_grid[0]

# 1. Componente Estructural (Potencial Cuántico de Bohm)
grad_P_y, grad_P_x = np.gradient(P_safe, dy, dx)
laplacian_P = np.gradient(grad_P_x, dx, axis=1) + np.gradient(grad_P_y, dy, axis=0)
grad_P_squared = grad_P_x**2 + grad_P_y**2
V_bohm = 0.25 * ((laplacian_P / P_safe) - 0.5 * (grad_P_squared / (P_safe**2)))

# 2. Componente de Flujo/Ciclo (Campo Gauge A)
B_field = 85.0  # ¡Aumentado masivamente para balancear la escala de V_bohm!
X_centered = X - X.mean()
Y_centered = Y - Y.mean()

Ax = -0.5 * B_field * Y_centered
Ay =  0.5 * B_field * X_centered

# Cálculo del rotacional para el Panel D
dAy_dx = np.gradient(Ay, dx, axis=1)
dAx_dy = np.gradient(Ax, dy, axis=0)
B_curl = dAy_dx - dAx_dy

# 3. Sustracción de la Energía Cinética del Campo
flujo_cinetico = 0.5 * (Ax**2 + Ay**2)

# --- VERIFICACIÓN DE ESCALAS EN CONSOLA ---
print(f"--> Rango V_bohm: min={np.nanmin(V_bohm):.4f}, max={np.nanmax(V_bohm):.4f}")
print(f"--> Rango flujo_cinetico: min={np.min(flujo_cinetico):.4f}, max={np.max(flujo_cinetico):.4f}")
print(f"--> B_curl promedio: {B_curl.mean():.4f} (std: {B_curl.std():.4e})")

# Potencial Estructural Final
V_structural = V_bohm - flujo_cinetico

# Mascarado con umbral más estricto (0.05) para limpiar el ruido de las colas
threshold = 0.05 * P.max()
V_masked = np.ma.masked_where(P < threshold, V_structural)
V_masked = V_masked - np.ma.min(V_masked)

# =============================================================================
# 4. COMPOSICIÓN DE LA FIGURA (4 PANELES PARA PÓSTER BIOLÓGICO)
# =============================================================================
import matplotlib.gridspec as gridspec

print("[4/4] Renderizando figura de 4 paneles...")
fig = plt.figure(figsize=(16, 12), dpi=300)

gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.3], wspace=0.4, hspace=0.3)

# --- PANEL A: Red Biológica (Arriba Izquierda) ---
ax1 = fig.add_subplot(gs[0, 0])
pos = nx.spring_layout(G, k=0.15, seed=42)
node_color = [G.degree(n) for n in G.nodes()]
nodes = nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=15, 
                               node_color=node_color, cmap='plasma', alpha=0.85)
nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.08, edge_color='gray', width=0.5)
ax1.set_title("A. Topología de la Red Biológica", fontsize=14, fontweight='bold', pad=10)
ax1.axis('off')

# --- PANEL B: Probabilidad P(x, y) (Arriba Centro) ---
ax2 = fig.add_subplot(gs[0, 1])
contour = ax2.contourf(X, Y, P, levels=20, cmap='magma')
ax2.set_title("B. Densidad Empírica $P(x,y)$", fontsize=14, fontweight='bold', pad=10)
ax2.set_xlabel("$\log(1+k)$", fontsize=12)
ax2.set_ylabel("Clustering $C$", fontsize=12)

# --- PANEL D: Invarianza del Rotacional (Arriba Derecha) ---
ax4 = fig.add_subplot(gs[0, 2])
curl_map = ax4.imshow(B_curl, cmap='plasma', origin='lower', extent=[x_grid.min(), x_grid.max(), y_grid.min(), y_grid.max()])
ax4.set_title("D. Verificación Gauge $\\nabla \\times \\mathbf{A}$", fontsize=14, fontweight='bold', pad=10)
ax4.set_xlabel("$\log(1+k)$", fontsize=12)
cbar4 = fig.colorbar(curl_map, ax=ax4, orientation='vertical', fraction=0.046, pad=0.04)
cbar4.set_label('Magnitud $\\mathbf{B}$', fontsize=10)

# --- PANEL C: Paisaje Topológico 3D V(r) (Fila de Abajo, Ocupa todo el ancho) ---
ax3 = fig.add_subplot(gs[1, :], projection='3d')
surf = ax3.plot_surface(X, Y, V_masked, cmap='viridis_r', linewidth=0, 
                        antialiased=True, alpha=0.9, rstride=1, cstride=1)
ax3.set_title("C. Paisaje Topológico Estructural $V_{conf}(\\mathbf{r})$\n(Con campo gauge descontado)", fontsize=16, fontweight='bold', pad=15)
ax3.set_xlabel("$\log(1+k)$", fontsize=11, labelpad=10)
ax3.set_ylabel("Clustering $C$", fontsize=11, labelpad=10)
ax3.set_zlabel("Potencial $V(\\mathbf{r})$", fontsize=11, labelpad=10)
ax3.view_init(elev=35, azim=230)
ax3.dist = 11

plt.savefig("resultado_poster_bio_final.png", dpi=300, bbox_inches='tight')
plt.show()
