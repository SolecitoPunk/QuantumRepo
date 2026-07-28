import numpy as np
import matplotlib.pyplot as plt

# --- 1. SIMULACIÓN DEL SISTEMA FINANCIERO (Nasdaq 100) ---
def generate_market_wavefunction(limit=5.0, points=150, l_cycle=1):
    """
    Genera una 'función de onda' financiera.
    Usamos una distribución de cola pesada (tipo Cauchy/Student) para reflejar
    los eventos extremos del mercado, y una fase e^{i l theta} para los ciclos.
    """
    x = np.linspace(-limit, limit, points)
    y = np.linspace(-limit, limit, points)
    X, Y = np.meshgrid(x, y)
    
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    
    # Amplitud con cola pesada (pseudo-DGBD/Cauchy en 2D)
    # R**abs(l_cycle) es necesario para que la función sea suave en el origen al rotar
    gamma = 1.5 # Controla qué tan pesada es la cola
    Amplitude = (R**abs(l_cycle)) * (1.0 + R**2)**(-gamma)
    
    # Fase rotacional (El ciclo económico)
    Phase = np.exp(1j * l_cycle * Theta)
    
    Psi = Amplitude * Phase
    return X, Y, R, Psi

# --- 2. LOS DOS MÉTODOS INVERSOS ---
def naive_inverse_solver(Psi, dx, dy):
    grad_x = np.gradient(Psi, dx, axis=1)
    grad_y = np.gradient(Psi, dy, axis=0)
    laplacian = np.gradient(grad_x, dx, axis=1) + np.gradient(grad_y, dy, axis=0)
    
    epsilon = 1e-15
    V_naive = 0.5 * np.real(laplacian / (Psi + epsilon))
    
    # ¡AQUÍ ESTÁ EL CAMBIO! 
    # Retornamos V_naive directamente, sin el signo menos, para obtener el tazón.
    return V_naive

def extended_inverse_solver(Psi, R, dx, dy, l_cycle, omega_c):
    """ TU ECUACIÓN MAESTRA: Descuenta el ciclo del mercado (el campo magnético efectivo). """
    # 1. Obtenemos el potencial crudo (ingenuo)
    V_naive = naive_inverse_solver(Psi, dx, dy)
    
    # 2. Calculamos los términos del "Campo Gauge" (Ciclos del mercado)
    zeeman_term = 0.5 * omega_c * l_cycle
    diamagnetic_term = 0.125 * (omega_c**2) * (R**2)
    
    # 3. Aplicamos tu corrección para encontrar el potencial estructural
    V_structural = V_naive - zeeman_term - diamagnetic_term
    return V_structural

# --- 3. EJECUCIÓN DEL EXPERIMENTO ---
limit = 5.0
X, Y, R, Psi_market = generate_market_wavefunction(limit=limit, l_cycle=1)
Density = np.abs(Psi_market)**2

dx = X[0, 1] - X[0, 0]
dy = Y[1, 0] - Y[0, 0]

# Supongamos que medimos una frecuencia de ciclo en el mercado (omega_c)
omega_cycle = 2.0 

# Aplicar ambos métodos
V_naive = naive_inverse_solver(Psi_market, dx, dy)
V_extended = extended_inverse_solver(Psi_market, R, dx, dy, l_cycle=1, omega_c=omega_cycle)

# --- 4. LIMPIEZA Y VISUALIZACIÓN ---
# Enmascaramos las zonas de muy baja probabilidad para evitar ruido numérico
mask = Density > (0.005 * np.max(Density))

V_naive_vis = np.ma.masked_where(~mask, V_naive)
V_extended_vis = np.ma.masked_where(~mask, V_extended)

# Ajuste de nivel cero para comparación visual justa
V_naive_vis -= np.min(V_naive_vis)
V_extended_vis -= np.min(V_extended_vis)

fig = plt.figure(figsize=(18, 6))

# Panel 1: La Densidad (Los Datos del Nasdaq)
ax1 = fig.add_subplot(1, 3, 1, projection='3d')
surf1 = ax1.plot_surface(X, Y, Density, cmap='magma', linewidth=0, antialiased=True)
ax1.set_title("1. Distribución de Rendimientos\n(Con Cola Pesada y Ciclo)", fontsize=12)
ax1.set_zlabel('Probabilidad $P(r, \\theta)$')

# Panel 2: Método Clásico (Incorrecto para sistemas fuera de equilibrio)
ax2 = fig.add_subplot(1, 3, 2, projection='3d')
surf2 = ax2.plot_surface(X, Y, V_naive_vis, cmap='Reds', linewidth=0, antialiased=True)
ax2.set_title("2. Método Clásico (Sin tu extensión)\nPotencial Distorsionado", fontsize=12)
ax2.set_zlabel('Potencial Aparente')
ax2.set_zlim(0, np.max(V_naive_vis))

# Panel 3: Tu Método Extendido (La verdadera estructura)
ax3 = fig.add_subplot(1, 3, 3, projection='3d')
surf3 = ax3.plot_surface(X, Y, V_extended_vis, cmap='Greens', linewidth=0, antialiased=True)
ax3.set_title("3. Tu Método Extendido\n(Potencial Estructural Real)", fontsize=12)
ax3.set_zlabel('Potencial $V_{conf}$')
ax3.set_zlim(0, np.max(V_naive_vis)) # Usamos la misma escala para comparar

plt.tight_layout()
plt.show()
