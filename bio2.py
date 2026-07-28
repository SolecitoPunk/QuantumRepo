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
# 1. GENERACIÓN DE LA RED BIOLÓGICA (Modelo Clustered Scale-Free, SINTÉTICA)
# =============================================================================
print("[1/5] Generando red sintética con propiedades estadísticas análogas a redes biológicas reales...")
num_nodes = 1500
m = 4   # Número de aristas por nuevo nodo
p = 0.6 # Alta probabilidad de formar triángulos (clustering)

# Red sintética: NO son datos biológicos reales, es una prueba de concepto
G = nx.powerlaw_cluster_graph(n=num_nodes, m=m, p=p, seed=42)

degrees = np.array([d for n, d in G.degree()])
clustering = np.array([c for n, c in nx.clustering(G).items()])

# Log-transform en el grado para manejar la cola pesada
x_data = np.log1p(degrees)
y_data = clustering

# =============================================================================
# 2. CONSTRUCCIÓN DE LA DENSIDAD DE PROBABILIDAD P(x, y)
# =============================================================================
print("[2/5] Calculando superficie de probabilidad P(x,y) en el espacio de fase...")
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
# 3. OPERADOR INVERSO (Madelung-Bohm con Campo Gauge Explícito)
# =============================================================================
print("[3/5] Aplicando operador inverso hidrodinámico V(r)...")
dx = x_grid[1] - x_grid[0]
dy = y_grid[1] - y_grid[0]

# --- Componente Estructural (Potencial Cuántico de Bohm) ---
grad_P_y, grad_P_x = np.gradient(P_safe, dy, dx)
laplacian_P = np.gradient(grad_P_x, dx, axis=1) + np.gradient(grad_P_y, dy, axis=0)
grad_P_squared = grad_P_x**2 + grad_P_y**2
V_bohm = 0.25 * ((laplacian_P / P_safe) - 0.5 * (grad_P_squared / (P_safe**2)))

# --- Componente de Flujo/Ciclo (Campo Gauge A, gauge simétrico A = 1/2 B x r) ---
# NOTA: B_field se escala para que flujo_cinetico sea comparable en magnitud a V_bohm;
# con B_field=0.632 el término de flujo era ~20000x más pequeño que V_bohm (efecto nulo).
B_field = 45.0  # Magnitud del campo (vorticidad / momentum cíclico) -- reescalado
X_centered = X - X.mean()
Y_centered = Y - Y.mean()

Ax = -0.5 * B_field * Y_centered
Ay =  0.5 * B_field * X_centered

# Verificación del rotacional: B_curl debe recuperar B_field en toda la malla
dAy_dx = np.gradient(Ay, dx, axis=1)
dAx_dy = np.gradient(Ax, dy, axis=0)
B_curl = dAy_dx - dAx_dy

print(f"      Verificación del rotacional -> media: {B_curl.mean():.4f}, "
      f"std: {B_curl.std():.6f} (objetivo: {B_field})")

# --- Chequeo de balance de escala entre V_bohm y el término de flujo ---
flujo_cinetico = 0.5 * (Ax**2 + Ay**2)
print(f"      Rango V_bohm:        [{np.nanmin(V_bohm):.3f}, {np.nanmax(V_bohm):.3f}]")
print(f"      Rango flujo_cinetico: [{flujo_cinetico.min():.3f}, {flujo_cinetico.max():.3f}]")

# --- Potencial Estructural Final ---
V_structural = V_bohm - flujo_cinetico

# Enmascarado por umbral (prueba de concepto sintética: sin ajuste DGBD previo)
threshold = 0.05 * P.max()
V_masked = np.ma.masked_where(P < threshold, V_structural)
V_masked = V_masked - np.ma.min(V_masked)

# =============================================================================
# 4. COMPOSICIÓN DE LA FIGURA (A, B, D arriba — C abajo ocupando todo el ancho)
# =============================================================================
print("[4/5] Renderizando figura con panel D (verificación del rotacional)...")
fig = plt.figure(figsize=(16, 12), dpi=300)

gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.3], wspace=0.35, hspace=0.3)

# --- PANEL A: Red Biológica Sintética ---
ax1 = fig.add_subplot(gs[0, 0])
pos = nx.spring_layout(G, k=0.15, seed=42)
node_color = [G.degree(n) for n in G.nodes()]
nodes = nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=15,
                                node_color=node_color, cmap='plasma', alpha=0.85)
nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.08, edge_color='gray', width=0.5)
ax1.set_title("A. Red Sintética (prueba de concepto)", fontsize=13, fontweight='bold', pad=10)
ax1.axis('off')
cbar1 = fig.colorbar(nodes, ax=ax1, orientation='vertical', fraction=0.046, pad=0.04)
cbar1.set_label('Grado $k$', fontsize=9)

# --- PANEL B: Espacio de Fase P(x, y) ---
ax2 = fig.add_subplot(gs[0, 1])
contour = ax2.contourf(X, Y, P, levels=20, cmap='magma')
ax2.scatter(x_data, y_data, c='cyan', s=3, alpha=0.3, label='Nodos')
ax2.set_title("B. Probabilidad $P(x,y)$", fontsize=13, fontweight='bold', pad=10)
ax2.set_xlabel("$\\log(1+k)$", fontsize=11)
ax2.set_ylabel("Clustering $C$", fontsize=11)
ax2.legend(loc='upper right', fontsize=8, facecolor='black', labelcolor='white')
cbar2 = fig.colorbar(contour, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
cbar2.set_label('Densidad $P$', fontsize=9)

# --- PANEL D: Verificación del Rotacional B = curl(A) ---
ax4 = fig.add_subplot(gs[0, 2])
curl_plot = ax4.contourf(X, Y, B_curl, levels=20, cmap='coolwarm',
                          vmin=B_field - 3*B_curl.std() - 1e-6,
                          vmax=B_field + 3*B_curl.std() + 1e-6)
ax4.set_title(r"D. Verificación: $\mathbf{B}=\nabla\times\mathbf{A}$", fontsize=13, fontweight='bold', pad=10)
ax4.set_xlabel("$\\log(1+k)$", fontsize=11)
ax4.set_ylabel("Clustering $C$", fontsize=11)
cbar4 = fig.colorbar(curl_plot, ax=ax4, orientation='vertical', fraction=0.046, pad=0.04)
cbar4.set_label('$B_{curl}$', fontsize=9)
ax4.text(0.03, 0.03, f"media={B_curl.mean():.3f}\nstd={B_curl.std():.1e}",
          transform=ax4.transAxes, fontsize=8, color='white',
          bbox=dict(facecolor='black', alpha=0.6, pad=3), verticalalignment='bottom')

# --- PANEL C: Paisaje Topológico 3D V(r) (fila de abajo, ancho completo) ---
ax3 = fig.add_subplot(gs[1, :], projection='3d')
surf = ax3.plot_surface(X, Y, V_masked, cmap='viridis_r', linewidth=0,
                         antialiased=True, alpha=0.9, rstride=1, cstride=1)
ax3.set_title("C. Paisaje Topológico Estructural $V_{conf}(\\mathbf{r})$", fontsize=15, fontweight='bold', pad=15)
ax3.set_xlabel("$\\log(1+k)$", fontsize=11, labelpad=10)
ax3.set_ylabel("Clustering $C$", fontsize=11, labelpad=10)
ax3.set_zlabel("Potencial $V(\\mathbf{r})$", fontsize=11, labelpad=10)
ax3.view_init(elev=30, azim=230)
ax3.dist = 11

# Nota de pie de figura (prueba de concepto, no datos reales)
fig.text(0.5, 0.005,
          "Nota: red generada sintéticamente (powerlaw_cluster_graph) con propiedades estadísticas "
          "análogas a redes biológicas reales — prueba de concepto, no datos experimentales.",
          ha='center', fontsize=8, style='italic', color='#555555')

print("[5/5] Guardando figura...")
plt.savefig("resultado_poster_biologico_panelD.png", dpi=300, bbox_inches='tight')
plt.show()

print("¡Listo! Imagen guardada con el panel D de verificación del rotacional.")
