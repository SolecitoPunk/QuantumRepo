import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

# 1. GENERACIÓN DE LA RED
print("Generando la red biológica compleja...")
num_nodes = 1500
m = 4 
p = 0.6 
G = nx.powerlaw_cluster_graph(n=num_nodes, m=m, p=p, seed=42)

# 2. OPTIMIZACIÓN DEL DISEÑO (LAYOUT)
# Aumentamos las iteraciones para que los nodos se distribuyan con mayor equilibrio térmico
print("Calculando el layout óptimo (esto puede tomar unos segundos)...")
pos = nx.spring_layout(G, k=0.18, iterations=150, seed=42)

# Extraemos el grado para el mapa de color
degrees = np.array([d for n, d in G.degree()])

# 3. CONFIGURACIÓN DE ALTA CALIDAD PARA IMPRENTA
print("Renderizando en alta resolución...")
fig = plt.figure(figsize=(12, 12), dpi=600)  # 600 DPI garantiza nitidez extrema
ax = fig.add_subplot(111)
ax.set_facecolor('white') # Fondo blanco puro para contraste

# Dibujamos las aristas primero (al fondo)
# Hacemos las líneas muy finas y transparentes para no saturar visualmente
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.08, edge_color='#777777', width=0.3)

# Dibujamos los nodos (al frente)
# Eliminamos el borde de los nodos (linewidths=0) para evitar manchas oscuras
nodes = nx.draw_networkx_nodes(G, pos, ax=ax, node_size=25, 
                               node_color=degrees, cmap='plasma', 
                               alpha=0.9, linewidths=0)

# 4. BARRA DE COLOR (Opcional pero recomendada para el contexto físico)
cbar = fig.colorbar(nodes, ax=ax, orientation='horizontal', fraction=0.03, pad=0.02, shrink=0.5)
cbar.set_label('Conectividad del Nodo (Grado $k$)', fontsize=14, fontname='serif')
cbar.ax.tick_params(labelsize=12)

# Limpiar ejes
ax.axis('off')
plt.tight_layout()

# 5. EXPORTACIÓN DUAL
# Guardado vectorial (INFINTA RESOLUCIÓN - Ideal para el póster físico)
plt.savefig("red_topologica_vectorial.pdf", format='pdf', bbox_inches='tight')

# Guardado rasterizado de respaldo (600 DPI)
plt.savefig("red_topologica_600dpi.png", format='png', dpi=600, bbox_inches='tight')

print("¡Listo! Archivos 'red_topologica_vectorial.pdf' y 'red_topologica_600dpi.png' guardados con éxito.")
