# VCMC v.1
# INITIAL CONDITION GENERATION
# Published on 14/05/2026
# 

# %%
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import mendeleev  
import scipy.special as sp
import random
import math

from math import sqrt, exp, pi, factorial
from tqdm import tqdm  
from multiprocessing import Pool, cpu_count  
from mendeleev import element

# %%
# Conversion factors and constants

T = 0            # Temperature in atomic units (a.u.)
num_samples = 500  # Number of initial geometries to generate

# %%
# DEBUG FILE

title = "Debug log file"
debug_file = os.path.join("DEBUG.txt")
with open(debug_file, "w") as file:
    file.write(f"{title}\n")

# %% [markdown]
# # READING FILES

# %%
def load_poscar():
    """
    Reads the POSCAR file to extract equilibrium geometry, number of atoms, element types,
    quantities of each element, title, cell scale, cell matrix, and coordinate type.
    """

    with open("POSCAR", 'r') as f:
        lines = f.readlines()

    title = lines[0].strip()  # Title of the POSCAR file
    cell_scale = float(lines[1].strip())  # Scaling factor for the cell
    cell_matrix = np.array([list(map(float, line.split())) for line in lines[2:5]])  # 3x3 cell matrix
    elements = lines[5].split()  # List of elements
    quantities = list(map(int, lines[6].split()))  # Number of atoms per element
    coordinates = lines[7].strip()  # Coordinate type (Direct or Cartesian)
    eq_geom = np.array([list(map(float, line.split())) for line in lines[8:8 + sum(quantities)]])  # Equilibrium geometry
    num_atoms = sum(quantities)  # Total number of atoms

    return title, cell_scale, cell_matrix, elements, quantities, coordinates, eq_geom, num_atoms

# %%
def load_outcar(num_atoms):
    """
    Reads the OUTCAR file to extract the normal mode vectors and their corresponding frequencies. Reports in radians per second.
    """
        
    with open("OUTCAR", 'r') as f:
        lines = f.readlines()

    normal_freq = []
    vectors = []
    processing_modes = False

    for i, line in enumerate(lines):
        if "Eigenvectors and eigenvalues of the dynamical matrix" in line:
            processing_modes = True
            continue

        if processing_modes and "cm-1" in line:
            freq_cm = float(line.split()[-4])  # cm^-1
            omega_rad = 2 * np.pi * 2.99792458e10 * freq_cm
            normal_freq.append(omega_rad)
            mode_displacement = []
            for j in range(num_atoms):
                i_line = i + 2 + j
                displacement = list(map(float, lines[i_line].split()[3:6]))
                mode_displacement.append(displacement)
            vectors.append(mode_displacement)

    vectors = np.array(vectors, dtype=np.float64).reshape(len(normal_freq), num_atoms, 3)
    return vectors, normal_freq

# %% [markdown]
# # VIBRATIONAL STATES SAMPLING

# %%
def sample_ivib(T, freq, max_ivib=100, threshold=0.05):
    """
    Samples initial vibrational states based on Boltzmann distribution.
    Returns only the states with probability above threshold.
    """

    if T == 0:  # At zero temperature, only the ground state is allowed
        probabilities = np.zeros(max_ivib + 1)
        probabilities[0] = 1.0
    else:
        probabilities = np.exp(-np.arange(max_ivib + 1) * freq / (kB * T))
        probabilities /= np.sum(probabilities)  # Normalize probabilities

    excited_states = [ivib for ivib, prob in enumerate(probabilities) if prob >= threshold]
    return excited_states

# %%
# HARMONIC OSCILLATOR FUNCTIONS

def harm_oscil(Q_i, ivib, omega):
    """
    Calculates the harmonic oscillator wavefunction psi(Q_i) for a given normal
    coordinate Q_i, vibrational quantum number ivib, and frequency freq.
    """
    hbar = 1.054571817e-34 
    alfa = (omega/hbar) * 1.66054e-47  #Units: Aˆ2.u.
    norm = (alfa / pi)**0.25 / np.sqrt(2**ivib * factorial(ivib))
    chi_i = np.sqrt(alfa) * Q_i

    H_poly = sp.hermite(ivib)      # gera o polinômio H_v(x)
    H_i = H_poly(chi_i)
    
    psi = norm * H_i * np.exp(-chi_i**2 / 2)  

    return psi

# %%
# GENERATE GEOMETRIES

def generate_geometries(ivib, omega):
    """
    Generates a normal coordinate value Q_f for a given vibrational state ivib
    using the acceptance-rejection method with harmonic oscillator probability density.
    """

    #Classical returning point calculations
    hbar = 1.054571817e-34 
    alfa = (omega/hbar) * 1.66054e-47  #Units: Aˆ2.u.
    sigma = np.sqrt((ivib + 0.5) / alfa)
    Q_max = 3*sigma
    #print("Q_max:", Q_max)

    # Random number generator
    rng = np.random.default_rng()
    r1 = rng.uniform(0.0, 1.0)  # Random number for sampling

    # Sample uniform coordinate in [-Q_L, Q_L]
    Q_f = -Q_max + 2 * r1 * Q_max

    # Acceptance-rejection probability
    psi_at_Qf = harm_oscil(Q_f, ivib, omega)
    p_Q = np.linalg.norm(psi_at_Qf)**2
    psi_at_0 = harm_oscil(0.0, ivib, omega)
    p_max = np.linalg.norm(psi_at_0)**2
    r2 = rng.uniform(0.0, p_max)

    debug = "Frequency (rad/s): " + str(omega) + "\n" + "P_max: " + str(p_max) + " P_Q: " + str(p_Q) + " r2: " + str(r2) + "\n" + "Q_max: " + str(Q_max) + " Q_f: " + str(Q_f)
    with open(debug_file, "a") as file:
        file.write(f"{debug}\n")

    if p_Q >= r2 and abs(Q_f) <= 0.15:
        # Accepted
        with open(debug_file, "a") as file:
            file.write(f"ACCEPTED\n")
        return Q_f
    else:
        # Rejected
        with open(debug_file, "a") as file:
            file.write(f"REJECTED\n")
        return None
        

# %%
# MASSES FROM SYMBOLS

def masses_from_symbols(elements, quantities):
    """
    Retorna as massas atômicas (em u) na mesma ordem da lista 'symbols'.
    Ignora espaços, converte para string padrão e usa a média isotópica do mendeleev.
    """
    masses = []
    mass_atom = []
    mass_counter = 0
    while mass_counter < len(elements):
        eleme = elements[mass_counter]
        quantity = quantities[mass_counter]
        masses.extend([eleme] * quantity * 3)
        mass_counter += 1
    for m in masses:
        el = element(m)
        mass_value = el.atomic_weight
        mass_atom.append(mass_value)
    return mass_atom

# %%
# COORDINATE CONVERSION

def cartesian_coordinates(eq_geom, Q_j, displacement_vector, elements, quantities):
    """
    Converts normal coordinate Q_j along a given displacement vector
    to Cartesian coordinates.
    """

    mass_atom = masses_from_symbols(elements, quantities)            # (N,)

    for m in mass_atom:
        deltaR = ((Q_j * displacement_vector) / sqrt(m))  # (N,3)


    r_j = eq_geom + deltaR
    return r_j

# %%
# SAVE GEOMETRIES TO POSCAR

def save_file(r_j, title, cell_scale, cell_matrix, elements, quantities, coordinates, counter):
    """
    Saves the Cartesian geometry r_j to a POSCAR file.
    """

    os.makedirs("GeomInit", exist_ok=True)
    output_dir = f"GeomInit/Geom{counter}"
    os.makedirs(output_dir, exist_ok=True)

    file_nome = os.path.join(output_dir, "POSCAR.vasp")
    with open(file_nome, "a") as file:
        file.write(f"{title}\n")
        file.write(f"{cell_scale}\n")

        for row in cell_matrix:
            file.write(f"{row[0]}   {row[1]}   {row[2]}\n")

        for element in elements:
            file.write(f"{element}   ")
        file.write("\n")

        for quantity in quantities:
            file.write(f"{quantity}   ")
        file.write("\n")

        file.write(coordinates + "\n")

        for num in range(len(r_j)):
            file.write("  {:.10f}  {:.10f}  {:.10f}\n".format(r_j[num][0], r_j[num][1], r_j[num][2]))


# %%
# MAIN SCRIPT

# ----- Carregar POSCAR e OUTCAR -----
# Lê as informações estruturais e vibracionais do sistema:
# POSCAR → geometria de equilíbrio, elementos, célula e quantidades.
# OUTCAR → autovetores (modos normais) e frequências normais (em Hz).
title, cell_scale, cell_matrix, elements, quantities, coordinates, eq_geom, num_atoms = load_poscar()
if coordinates=='Direct':
    raise RuntimeError("Convert Direct coordinates to Cartesian first. Aborting...")
vectors, normal_freq = load_outcar(int(num_atoms))
mass_atom = masses_from_symbols(elements, quantities)

# %%
# ----- Configurações gerais -----
# Cria uma lista de índices de modos (de 0 até 3N-3)
num_modos = list(range(3 * num_atoms-3))
# Define o número total de amostras desejadas (definido em num_samples)
total_iterations = num_samples

# ----- Barras de progresso -----
# Uma barra para amostras aceitas e outra para rejeitadas (visualização via tqdm)
progress_bar = tqdm(total=total_iterations, desc="Accepted samples", position=0, leave=True)
progress_rejected = tqdm(desc="Rejected samples", position=0, leave=True)

# ----- Inicialização de contadores -----
sample = 1        # número da amostra atual
rejected = 0      # número de geometrias rejeitadas
counter = 0       # contador usado para nomear diretórios (Geom1, Geom2, ...)

# Armazena histórico de modos e estados vibracionais (para análise posterior)
used_modes = []
used_ivibs = []

# =====================================================
# LOOP DE AMOSTRAGEM
# =====================================================
while sample <= num_samples:

    with open(debug_file, "a") as file:
        file.write(f"\nSAMPLE {sample}\n")

    # -------- Escolher 1 ou 2 modos para deslocamento cruzado --------
    # Decide aleatoriamente se a amostragem envolverá 1 ou 2 modos normais
    # (isso permite incluir acoplamentos vibracionais simples).
    n_modes = random.choice([1, 2])

    # Seleciona aleatoriamente quais modos serão usados
    modes = random.sample(range(len(normal_freq)-3), n_modes)
    debug = "Selected modes: " + str(modes)
    with open(debug_file, "a") as file:
        file.write(f"{debug}\n")

    # Extrai as frequências e vetores de deslocamento correspondentes
    freqs = [normal_freq[m] for m in modes]
    disps = [vectors[m] for m in modes]

    # Armazena para o scatter plot final
    used_modes.append(modes)

    # -------- Escolher níveis vibracionais individuais --------
    # Para cada modo selecionado, escolhe aleatoriamente um número quântico vibracional (ivib)
    # baseado na distribuição de Boltzmann (via sample_ivib).
    ivibs = []
    for f in freqs:
        ivib_set = sample_ivib(T, f, max_ivib=100, threshold=0.05)
        ivibs.append(random.choice(ivib_set) if ivib_set else 0)
    used_ivibs.append(ivibs)
    
    #ivib = 0

    # -------- Gerar amplitudes Q_f --------
    # Para cada modo, gera uma amplitude vibracional Q_f (em Å√u)
    # via Monte Carlo na função harmônica (método de aceitação-rejeição).
    Q_fs = [generate_geometries(ivib, freq) for ivib, freq in zip(ivibs, freqs)]

    # -------- Verifica se todas as amostras foram válidas -------
    if all(Q is not None for Q in Q_fs):
        if any(abs(Q_f) > 0.15 for Q_f in Q_fs):
            print(f"Warning: Check structure {sample}. It might have large displacements.")

    
        # -------- Combinar deslocamentos cruzados --------
        # Cria um vetor ΔR total com todos os deslocamentos acumulados
        deltaR_total = np.zeros_like(eq_geom)

        # Para cada modo amostrado, aplica o deslocamento cartesiano:
        # ΔR_i = (Q_f / √m_i) * l_i
        # onde l_i é o autovetor (deslocamento normal) daquele modo.
        for Q_f, disp in zip(Q_fs, disps):
            deltaR_total += (Q_f * disp) 

        # -------- Nova geometria deslocada --------
        # Soma os deslocamentos ΔR à geometria de equilíbrio.
        # Isso gera a nova geometria (em Å).
        r_j = eq_geom + deltaR_total
        with open(debug_file, "a") as file:
            file.write(f"{r_j}\n")

        # -------- Salvar --------
        # Cria diretório “GeomInit/GeomX” e salva a nova geometria no formato POSCAR.
        counter += 1
        save_file(r_j, title, cell_scale, cell_matrix, elements, quantities, coordinates, counter)

        # Atualiza barra de progresso e contadores
        progress_bar.update(1)
        sample += 1

    else:
        # Se alguma tentativa foi rejeitada, atualiza a barra e o contador
        progress_rejected.update(1)
        rejected += 1

# -------- Encerrar barras de progresso --------
progress_bar.close()
progress_rejected.close()

# -------- Mensagem final --------
print("\nInitial conditions generated successfully\n")
print(f"Rejected geometries: {rejected}")
print("All done")

# =====================================================
# SCATTER PLOT: Vibrational Mode vs Excited State
# =====================================================

m1, m2, ivib_flat = [], [], []

for modes, ivibs in zip(used_modes, used_ivibs):
    if len(modes) == 1:
        # modo simples → diagonal
        m1.append(modes[0])
        m2.append(modes[0])
        ivib_flat.append(ivibs[0])
    else:
        # modo cruzado → fora da diagonal
        m1.append(modes[0])
        m2.append(modes[1])
        ivib_flat.append(np.mean(ivibs))

m1 = np.array(m1)
m2 = np.array(m2)
ivib_flat = np.array(ivib_flat)

plt.figure(figsize=(6,5))
sc = plt.scatter(
    m1, m2, c=ivib_flat,
    cmap='coolwarm', s=90,
    edgecolor='black', alpha=0.8,
    vmin=1, vmax=10  
)

# Diagonal = modos simples
lim_min = min(m1.min(), m2.min()) - 1
lim_max = max(m1.max(), m2.max()) + 1
plt.plot([lim_min, lim_max], [lim_min, lim_max],
         'k--', alpha=0.3)

plt.xlabel('Vibrational mode 1')
plt.ylabel('Vibrational mode 2')
plt.colorbar(sc, label='Vibrational state', ticks=range(1,11))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'sampling.pdf', dpi=1000)
plt.show()


# %%
import numpy as np
import matplotlib.pyplot as plt
from math import pi, factorial
from scipy.special import eval_hermite  # Hermite dos físicos: H_n(x)

# --------------------------------------------
# Função do oscilador harmônico
# --------------------------------------------
def harm_oscil(Q_i, ivib, omega):
    """
    Retorna psi(Q) e alfa. Q_i pode ser escalar ou array.
    Unidades: Q em Å*sqrt(u); omega em s^-1.
    """
    hbar = 1.054571817e-34
    alfa = (omega/hbar) * 1.66054e-47  # (1 u)*Å^2 em unidades SI
    norm = (alfa / pi)**0.25 / np.sqrt(2**ivib * factorial(ivib))
    chi_i = np.sqrt(alfa) * Q_i

    H_i = eval_hermite(ivib, chi_i)     # H_n(chi)
    psi = norm * H_i * np.exp(-0.5 * chi_i**2)
    return psi, alfa

# --------------------------------------------
# Parâmetros de exemplo
# --------------------------------------------
omega = 594781668766413.6    # s^-1 (exemplo)
ivib  = 0        # nível vibracional



hbar = 1.054571817e-34 
alfa = (omega/hbar) * 1.66054e-47  #Units: Aˆ2.u.
sigma = np.sqrt((ivib + 0.5) / alfa)
print(sigma)

norm = (alfa / pi)**0.25 / np.sqrt(2**ivib * factorial(ivib))
chi_i = np.sqrt(alfa) * 0

H_poly = sp.hermite(ivib)      # gera o polinômio H_v(x)
H_i = H_poly(chi_i)
    
psiT = norm * H_i * np.exp(-chi_i**2 / 2)
print(psiT, psiT**2)

# Desvio-padrão em Q (Å*sqrt(u))
# sigma_Q = sqrt((v + 1/2)/alfa)
_, alfa_dummy = harm_oscil(0.0, ivib, omega)
sigma = np.sqrt((ivib + 0.5) / alfa_dummy)
print(sigma)
psi, alfa = harm_oscil(0, ivib, omega) 
print(psi, psi**2)

# Grade de Q cobrindo bem a função: ±4σ
Q = np.linspace(-4*sigma, 4*sigma, 1200)
psi, alfa = harm_oscil(Q, ivib, omega)

# --------------------------------------------
# Plot |psi|^2 com linhas em ±3σ
# --------------------------------------------
plt.figure(figsize=(7.2, 4.2))
plt.plot(Q, psi**2, lw=2, label=r'$|\psi(Q)|^2$')

# Linhas verticais clarinhas em ±2σ
for s in (-2, 2):
    plt.axvline(s*sigma, color='gray', ls='--', lw=1.2, alpha=0.4)
plt.text(2*sigma, max(psi**2)*0.85, r'$+2\sigma$', ha='left', va='center', alpha=0.7)
plt.text(-2*sigma, max(psi**2)*0.85, r'$-2\sigma$', ha='right', va='center', alpha=0.7)

plt.title(f'Osci. Harmônico: v={ivib}  (σ = {sigma:.2e} Å√u)')
plt.xlabel(r'Coordenada normal $Q$ (Å$\sqrt{u}$)')
plt.ylabel(r'$|\psi(Q)|^2$')
plt.grid(True, alpha=0.25)
plt.legend()
plt.tight_layout()
plt.show()



