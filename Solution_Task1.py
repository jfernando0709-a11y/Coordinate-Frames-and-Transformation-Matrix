import numpy as np   #  biblioteca NumPy para operacion de matrices 
import matplotlib.pyplot as plt
import matplotlib
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# #para las transformaciones necesitamos crear vectores para la formula: Vv=(Rbv)t * Vb,, en la que (Rbv)t es la traspuesta de Rbv= Rz*Ry*Rx*, definimos estas DCM (matrices de rotacion):
def get_dcm(phi, theta, psi):   # Matrices de rotación individuales
    rx = np.array([[1, 0, 0],
                [0, np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))],
                [0, -np.sin(np.deg2rad((phi))), np.cos(np.deg2rad(phi))]])

    ry = np.array([[np.cos(np.deg2rad(theta)), 0, -np.sin(np.deg2rad(theta))],
                    [0, 1, 0],
                    [np.sin(np.deg2rad(theta)), 0, np.cos(np.deg2rad(theta))]])

    rz = np.array([[np.cos(np.deg2rad(psi)), np.sin(np.deg2rad(psi)), 0],
                    [-np.sin(np.deg2rad(psi)), np.cos(np.deg2rad(psi)), 0],
                    [0, 0, 1]]) 
    Rz=rz.T
    Ry=ry.T
    Rx=rx.T
    DCM=Rz @ Ry @ Rx
    return DCM


#tranformacion de body a NED

def tranformation(u, v, w, phi, theta, psi):
    
    
    # 1. Transformación a NED 
    dcm = get_dcm(phi, theta, psi)
    v_body = np.array([u, v, w])
    v_neds = dcm @ v_body 
    v_ned =np.round(v_neds, decimals=1)
    return v_ned

# Cálculo de ángulos aerodinámicos
def aero_angles(u, v, w,theta):

     
    vt = np.sqrt(u**2 + v**2 + w**2)
    alpha = np.arctan2(w, u)
    beta = np.arcsin(v / vt) if vt != 0 else 0
    
    
    alpha= np.round(np.degrees(alpha),1)
    beta=np.round(np.degrees(beta),1) 
    
    return alpha,beta

   



def aircraft_state(u, v, w,  phi,theta, psi):
 alpha,beta= aero_angles(u, v, w,theta)
 climb = theta - alpha 
 
 state_values = {
 "angles": {
    "alpha": alpha, 
    "beta": beta, 
    "gamma": climb 
 },
 "velocities_body": np.array([u, v, w]), #[u, v, w] in body frame [m/s]
 "velocities_ned": tranformation(u, v, w, phi, theta, psi), # [u,v, w] in NED frame [m/s]
 #"angular_rates": np.array([p, q, r]),# [p, q, r] roll, pitch, yaw rates [rad/s]
 "attitude": np.array([phi, theta, psi]) #[φ, θ, ψ] Euler angles [rad]
 }

 return state_values





# --- SIMULACIÓN DE CASOS DE VUELO  ---

# Caso A: Straight-and-level flight (Vuelo recto y nivelado) (Sin rotaciones, velocidad solo en el eje X del avión.)
case_a = aircraft_state(u=100, v=0, w=0, phi=0, theta=0, psi=0)

# Caso B: Climb (Ascenso)  El avión apunta hacia arriba (theta > 0) y tiene velocidad vertical negativa en Body (hacia arriba).
case_b = aircraft_state(u=90, v=0, w=-10, phi=0, theta=15, psi=0)

# Caso C: Aircraft Turn (Giro coordinado) [cite: 21]
# El avión está inclinado (phi), girando (psi) y tiene deslizamiento lateral (beta/v).
case_c = aircraft_state(u=85, v=15, w=8, phi=45, theta=0, psi=45)

# --- SALIDA A TERMINAL [cite: 24, 25] ---
cases = [("A: Recto y Nivelado", case_a), ("B: Ascenso", case_b), ("C: Giro", case_c)]

for name, data in cases:
    print(f"\n--- Resultados Caso {name} ---")
    print(f"Velocidad NED [m/s]: {data['velocities_ned']}")
    print(f"Alpha [deg]: {data['angles']['alpha']:.2f}")
    print(f"Beta [deg]: {data['angles']['beta']:.2f}")
    print(f"Gamma [deg]: {data['angles']['gamma']:.2f}")



#graficas 










# --- 1. CÁLCULOS TÉCNICOS ---



try:
    matplotlib.use('TkAgg') 
except:
    pass



# --- 1. CÁLCULOS TÉCNICOS ---
def get_dcm(phi, theta, psi):
    Rx = np.array([[1, 0, 0], [0, np.cos(np.deg2rad(phi)), -np.sin(np.deg2rad(phi))], [0, np.sin(np.deg2rad(phi)), np.cos(np.deg2rad(phi))]])
    Ry = np.array([[np.cos(np.deg2rad(theta)), 0, np.sin(np.deg2rad(theta))], [0, 1, 0], [-np.sin(np.deg2rad(theta)), 0, np.cos(np.deg2rad(theta))]])
    Rz = np.array([[np.cos(np.deg2rad(psi)), -np.sin(np.deg2rad(psi)), 0], [np.sin(np.deg2rad(psi)), np.cos(np.deg2rad(psi)), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def aircraft_state(u, v, w, phi, theta, psi):
    v_b = np.array([u, v, w])
    dcm = get_dcm(phi, theta, psi)
    v_n = dcm @ v_b
    vt = np.sqrt(u**2 + v**2 + w**2)
    alpha = np.degrees(np.arctan2(w, u))
    beta = np.degrees(np.arcsin(v/vt)) if vt != 0 else 0
    gamma = theta - alpha
    return {"angles": [alpha, beta, gamma], "v_b": v_b, "v_n": v_n, "att": [phi, theta, psi]}

# --- 2. INTERFAZ Y MODELADO ---
def plot_case(state, title):
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    dcm = get_dcm(*state['att'])

    # Fuselaje cilíndrico
    res = 12
    x_c, t_c = np.linspace(-1.4, 1.4, res), np.linspace(0, 2*np.pi, res)
    X, T = np.meshgrid(x_c, t_c)
    Y, Z = 0.18 * np.cos(T), 0.18 * np.sin(T)
    pts = dcm @ np.vstack([X.flatten(), Y.flatten(), Z.flatten()])
    ax.plot_surface(pts[0].reshape(X.shape), pts[1].reshape(X.shape), pts[2].reshape(X.shape), color='silver', alpha=0.6)

    # Ala Delta y Estabilizador Horizontal
    wing = (dcm @ np.array([[0.8, 0, 0], [-1.0, 2.2, 0], [-1.0, -2.2, 0]]).T).T
    ax.add_collection3d(Poly3DCollection([wing], facecolors='royalblue', edgecolors='k', alpha=0.8))
    h_stab = (dcm @ np.array([[-1.0, 0, 0], [-1.4, 0.8, 0], [-1.4, -0.8, 0]]).T).T
    ax.add_collection3d(Poly3DCollection([h_stab], facecolors='royalblue', alpha=0.8))
    
    # ESTABILIZADOR VERTICAL (Gira con el avión)
    v_stab = (dcm @ np.array([[-0.8, 0, 0], [-1.4, 0, -0.9], [-1.4, 0, 0]]).T).T
    ax.add_collection3d(Poly3DCollection([v_stab], facecolors='red', edgecolors='k', lw=2, alpha=0.9))

    # EJES NED (Tierra)
    ax.quiver(0,0,0, 2.5,0,0, color='r', lw=1, linestyle='--', label='NED North')
    ax.quiver(0,0,0, 0,2.5,0, color='g', lw=1, linestyle='--', label='NED East')
    ax.quiver(0,0,0, 0,0,2.5, color='b', lw=1, linestyle='--', label='NED Down')

    # 2. DIBUJAR BODY FRAME (Ejes que rotan con el avión)
    # X_b = adelante, Y_b = ala derecha, Z_b = hacia abajo del avión
    b_x = dcm @ np.array([1.5, 0, 0])
    b_y = dcm @ np.array([0, 1.5, 0])
    b_z = dcm @ np.array([0, 0, 1.5])
    ax.quiver(0,0,0, *b_x, color='darkred', lw=2, label='Body: X (Roll axis)')
    ax.quiver(0,0,0, *b_y, color='darkgreen', lw=2, label='Body: Y (Pitch axis)')
    ax.quiver(0,0,0, *b_z, color='darkblue', lw=2, label='Body: Z (Yaw axis)')

    # VECTOR VELOCIDAD (Magenta)
    v_viz = dcm @ (state['v_b'] / np.linalg.norm(state['v_b']) * 3.5)
    ax.quiver(0,0,0, *v_viz, color='magenta', lw=4, label='Vector Velocidad')

    # --- PANEL DE DATOS (Incluye u, v, w) ---
    u, v, w = state['v_b']
    info = (f"V_BODY [u, v, w]:\n [{u:.1f}, {v:.1f}, {w:.1f}] m/s\n\n"
            f"Alpha: {state['angles'][0]:.1f}°\n"
            f"Beta:  {state['angles'][1]:.1f}°\n"
            f"Gamma: {state['angles'][2]:.1f}°\n\n"
            f"V_NED [N, E, D]:\n {np.round(state['v_n'], 1)} m/s")
    
    ax.text2D(0.02, 0.75, info, transform=ax.transAxes, 
              bbox=dict(facecolor='white', alpha=0.9, edgecolor='grey'), 
              fontsize=10, family='monospace')

    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.set_xlim([-3, 3]); ax.set_ylim([-3, 3]); ax.set_zlim([-3, 3])
    ax.view_init(elev=20, azim=135) 
    ax.legend(loc='lower left', fontsize=8)
    plt.show()

if __name__ == "__main__":
    # Caso 1: Nivelado
    plot_case(aircraft_state(100, 0, 0, 0, 0, 0), "Caso A: Straight-and-level")
    # Caso 2: Ascenso
    plot_case(aircraft_state(90, 0, -10, 0, 15, 0), "Caso B: Aircraft Climb")
    # Caso 3: Giro Inclinado (45° Roll)
    plot_case(aircraft_state(85, 15, 8, 45, 0,45), "Caso C: Aircraft Turn & Bank")