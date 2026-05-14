# %%
# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import ase as ase
import random
import shutil
import sys
from dscribe import descriptors
from tqdm import tqdm
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from numpy import where, unique
from collections import Counter
from scipy.spatial.distance import cdist


#Necessaru information for the code
epsilon = 0.5  #Maximum distance betwen two points
cluster_limit = 100  #Limit to the cluster size
input_directory = "GeomInit"  #Main inputs directory
output_directory = "AcopVib"  #Main output directory
np.random.seed(1)

plt.rcParams.update({
    "text.usetex": True,            # Ativa o renderizador LaTeX
    "font.family": "serif",         # Define a família como serifada
    "font.serif": ["Computer Modern Roman"], # Usa a fonte padrão do TeX
    "font.size": 12                 # Geralmente 10pt ou 11pt para bater com o texto do artigo
})

# %% [markdown]
# # User definitions

# %%
job_name = "Si"

# %% [markdown]
# # READING FILES

# %%
if not os.path.exists(input_directory):
    raise FileNotFoundError(f"This directory '{input_directory}' does not exist. Check the path.")
subdiretories = [os.path.join(input_directory, d) for d in os.listdir(input_directory) if os.path.isdir(os.path.join(input_directory, d))]


#Reading POSCAR files iteratively
geometry_files= [] 
dirs = []
for subdiretory in subdiretories:
    dirs.append(subdiretory)
    poscar_path = os.path.join(subdiretory, "POSCAR")  #Complete path for POSCAR file
    if os.path.exists(poscar_path):  #Checks if POSCAR exists
        geometry_files.append(poscar_path)
    else:
        print(f"POSCAR was not found")  #Error message
geometry_files.sort()
print("All files were read.")

num_folders = len(geometry_files)

#Open each file for reading
geometry = []
cell_matrix_list = []
for file in geometry_files:
    with open(file, "r") as f:  #Opens the files for reading
        lines = f.readlines()  #Read the lines from the POSCAR
        print(file)
        
        #Basic information obtained from the POSCAR files
        title = lines[0]   #Title for the job       
        cell_scale = float(lines[1].strip())  #Lattice vectors scale
        cell_matrix = np.array([list(map(float, line.split())) for line in lines[2:5]])  #Lattice vectors  
        cell_matrix_list.append(cell_matrix)
        elements = lines[5].split()  #Elements used on the job       
        quantities = list(map(int, lines[6].split()))  #Quantity of each element 
        coordinates = lines[7]  #Coordinates type
        eq_geom = np.array( [list(map(float, line.split())) for line in lines[8:]] )  #Atom positions
        num_atoms = sum(quantities)  #Total number os atoms on the lattice
        geometry.append(eq_geom)  #Saves all geometries together
                                                                                                                                                           
geometry = np.array(geometry)   

# %%
print(elements)
print(quantities)

#CREATING ATOMS LIST
counter_atoms = 0  #Counter to iterate on the atoms list
atoms = []  #Empty list to save the atoms
while counter_atoms < len(elements):  #While counter is smaller than the number of atom types on the system
    repeat_atom = [elements[counter_atoms]] * quantities[counter_atoms]  #Multiplies the atoms types per quantities read from the POSCAR
    atoms.extend(repeat_atom)  #Add them to the list
    counter_atoms+=1 #increases the counter to keep the iteration

print(atoms)

# %% [markdown]
# # SOAP   
# 
# Creates a mathematical description of the local environment around the atoms whithin a certain readius. It projects the local atomic density into basis functions, providing invariance to rotations and translations.  

# %%
#PARAMETERS FOR SOAP DESCRIPTORS
mol = ase.Atoms(
    symbols=atoms,  #List of atoms created earlier
    positions=geometry[0],  #Atoms positions
    cell=cell_matrix_list[0],  #Unit cell
    pbc=True  #Turns on periodic boundary conditions
    )

#CREATES DESCRIPTORS
soap = descriptors.SOAP(
        species=elements,  #The elements present on the molecule
        periodic=True,  #Turns on periodicity
        r_cut=2,  #Defines the radius to consider atomic neighbors
        n_max=8,  #Number of radial basis functions
        l_max=6,  #Highest angular quantum number
        average='outer',  #Captures interactions between descriptors
        compression={'mode': 'off'},  #Doesn't compress the descriptors
        rbf='gto'  #Radial functions type
        )

size_soap = len(soap.create(mol, n_jobs = 1))

features_soap = np.zeros([geometry.shape[0], size_soap])

#LOOP OVER COORDINATES AND CREATE FEATURE VECTOR FOR EACH
for i in tqdm(range(geometry.shape[0])):
    mol = ase.Atoms(
    symbols=atoms, 
    positions=geometry[i],
    cell=cell_matrix_list[i], 
    pbc=True 
    )
    
    features_soap[i, :] = soap.create(mol, n_jobs = 1)

print('Length of the feature vector: ', features_soap.shape[1])

# %% [markdown]
# # SCALING
# 
# Transforms data by scaling each feature to a given range, typically [0, 1] or [-1, 1]. It is useful when you want to normalize data while preserving the relationships between values.

# %%
soap_feats_scaling = MinMaxScaler().fit(features_soap)
soap_feats_scaled = soap_feats_scaling.transform(features_soap)

# %% [markdown]
# # SILHOUETTE  
# 
# Metric used to evaluate the quality of clusters in clustering algorithms, like unsupervised learning. It measures how similar an object is to its own cluster compared to other clusters. The silhouette score ranges from -1 to 1.   

# %%
def calculate_silhouette_score(model, X):
    yhat = model.fit_predict(X)
    return silhouette_score(X, yhat)

# %% [markdown]
# # PCA
# 
# Statistical technique used for dimensionality reduction while retaining as much variability (information) as possible. It transforms data into a new coordinate system, where the axes (called "principal components") represent the directions of maximum variance in the data. The first principal component captures the largest amount of variance, the second captures the next largest, and so on.   

# %%
#PARAMETERS FOR PCA
kernel_pca_3 = KernelPCA(
    n_components=3, kernel="rbf", gamma=0.009, alpha=0.01
    )

#FIT DESCRIPTORS INTO PCA
soap_feats_3kpca = kernel_pca_3.fit_transform(soap_feats_scaled)

#FINDS BEST CLUSTER NUMBERS BASED ON SILHOUETTE SCORE
cluster = []
sil_score = []
for i in range(5, 30):
    model = KMeans(n_clusters=i)
    yhat = model.fit_predict(soap_feats_3kpca)
    clusters = unique(yhat)

    silhouette_score_agg = calculate_silhouette_score(model, soap_feats_3kpca)
    cluster.append(i)
    sil_score.append(silhouette_score_agg)

#PRINTS BEST SCORE 
index_max = max(enumerate(sil_score), key=lambda x: x[1])
index_sil, silscore = index_max
best_n_clusters = cluster[index_sil]
print(f"Biggest Silhouette Score: {silscore}, Number of clusters: {best_n_clusters}")


# %%
#PLOT SCORES X NUMBER OF CLUSTERS
plt.figure(figsize=(16, 6))
plt.plot(cluster, sil_score, 's-')
plt.grid()
plt.xlabel('Number of clusters', fontsize = 48)
plt.ylabel('Silhouette score', fontsize = 48)
plt.tick_params(axis='both', labelsize=32)
#plt.title('KPCA with 3 components', fontsize = 18)
plt.tight_layout(rect=[0, 0.01, 1, 1])
plt.savefig(f'SilhouetteScore_{job_name}.pdf', dpi=1000)
plt.show()

# %%
# %% [markdown]
# # CLUSTERING    
# 
# KMeans randomly select k data points as initial centroids (the center of each cluster). For each data point, calculate its distance to all centroids and assign it to the nearest centroid. This step creates k clusters. Then, the centroids are recalculates by computing the mean of all the points assigned to each cluster and the assignment are repeated and update steps until convergence, i.e., when the centroids no longer change significantly between iterations, or a maximum number of iterations is reached.

# %%
plt.figure(figsize=(12, 3))

#ORIGINAL DATA PLOT
plt.subplot(1, 2, 1)
plt.scatter(soap_feats_3kpca[:, 0], soap_feats_3kpca[:, 1])
plt.ylabel('Principal Component 2', fontsize = 24)
plt.xlabel('Principal Component 1', fontsize = 24)
plt.title('Original data \n(Kernel-PCA on SOAP desc.)', fontsize = 24)

#SEPARATES CLUSTERS
model = KMeans(n_clusters=best_n_clusters, random_state=1, n_init=10)
yhat = model.fit_predict(soap_feats_3kpca)

#COUNTS POINTS ON EACH CLUSTER
cluster_counts = Counter(yhat)

#SORT CLUSTERS BY SIZE (LARGESTS FIRST) AND ASSIGN NEW LABELS
sorted_clusters = [cluster for cluster, _ in sorted(cluster_counts.items(), key=lambda item: item[1], reverse=True)]
new_labels = {old_label: new_label + 1 for new_label, old_label in enumerate(sorted_clusters)}  #Defines new labels
new_yhat = np.array([new_labels[old_label] for old_label in yhat])  #Re-label the clusters in yhat

silhouette_score_agg = calculate_silhouette_score(model, soap_feats_3kpca)
print(f'Silhouette score for {best_n_clusters} clusters: ', silhouette_score_agg)

#PLOT THE RE-LABELED CLUSTERS
plt.subplot(1, 2, 2)
colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
markers = ['o', 's', 'D', '^', 'v', '>', '<', 'p', 'H', 'X', '*', '+', 'x']
cluster_colors = {cluster: colors[(cluster-1) % len(colors)] for cluster in unique(new_yhat)}

for new_label in unique(new_yhat):
    row_ix = where(new_yhat == new_label)
    plt.scatter(soap_feats_3kpca[row_ix, 0], soap_feats_3kpca[row_ix, 1],
                c=colors[(new_label-1) % len(colors)], marker=markers[(new_label-1) % len(markers)],
                label=f'Cluster {new_label}')

plt.ylabel('Principal Component 2', fontsize = 24)
plt.xlabel('Principal Component 1', fontsize = 24)
plt.title('K-Means clustering\nSilhouette score: {:.2f}'.format(silhouette_score_agg), fontsize = 24)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.savefig(f'Clustering_{job_name}.pdf', dpi=1000)
plt.show()


# %%
os.makedirs(output_directory, exist_ok=True)
centroids = model.cluster_centers_
closest_indices = {cluster: [] for cluster in np.unique(new_yhat)}

for cluster in np.unique(new_yhat):
    cluster_points = soap_feats_3kpca[new_yhat == cluster]
    distances = cdist(cluster_points, [centroids[cluster-1]])  # Distance to centroid
    closest_10 = np.argsort(distances[:, 0])[:20]  # Get 10 closest points
    closest_indices[cluster] = np.where(new_yhat == cluster)[0][closest_10]  # Original indices

counter = 0
for i in range(num_folders): 
    if i in [idx for indices in closest_indices.values() for idx in indices]:  # If part of closest 80
        counter+=1
        first = os.path.join(input_directory, f"Geom{i}")
        second = os.path.join(output_directory, f"Geom{i}")
        shutil.copytree(first, second, dirs_exist_ok=True)

print(counter)

# %%
x_min = 0
x_max = 3
y_min = 0
y_max = 1


# %%
# %% [markdown]
# # SPECTRA PLOTTING

# %%
base_folder = f"{input_directory}/Geom"

#PLOT EVERY SPECTRA COLORED BY CLUSTER COLORS
plt.figure(figsize=(12, 6))
x_values = None

file = 0
for i in dirs:
    file_path = os.path.join(i, "imag.dat")
    print(file_path)
    
    if not os.path.exists(file_path):
        print(f"Spectra not found")
        sys.exit() 
    
    data = np.loadtxt(file_path)

    if x_values is None:
        x_values = data[:, 0]  # Armazena os valores de x apenas uma vez
        
    y_values = data[:, 1]
    cluster_label = new_yhat[file] 
    file+=1
    
    if i == "Geom0":
        color = "black"
        linewidth = 2
        alpha = 1
    else:
        color = cluster_colors[cluster_label]
        linewidth = 1
        alpha = 0.3
    
    if len(x_values) != len(y_values):
        raise ValueError(f"len(x_values)={len(x_values)} != len(y_values)={len(y_values)}")

    plt.plot(x_values, y_values, color=color, linewidth=linewidth, alpha=alpha)

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xlabel("Energy (eV)", fontsize = 18)
plt.ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize = 18)
#plt.title("Data Colored by Clusters", fontsize = 18)

for cluster, color in cluster_colors.items():
    plt.plot([], [], color=color, label=f'Cluster {cluster}')

plt.legend(bbox_to_anchor=(0.5, -0.13), loc='upper center', ncol=4, fontsize = 18)
plt.show()
plt.savefig(f'SeparateSpectra_{job_name}.pdf', dpi=1000)


# %%
# %%
# Assume soap_feats_3kpca is already defined and contains PC1, PC2
base_folder = f"{input_directory}/Geom"

# Save cluster assignments
output_file = os.path.join(input_directory, f"ClusterMapping_{job_name}.txt")
with open(output_file, "w") as f:
    for i in range(num_folders):
        f.write(f"Geom{i+1} -> Cluster {new_yhat[i]}\n")

# -----------------------------
# Identify 10 Closest Points to Each Centroid
# -----------------------------
centroids = model.cluster_centers_
closest_indices = {cluster: [] for cluster in np.unique(new_yhat)}

for cluster in np.unique(new_yhat):
    cluster_points = soap_feats_3kpca[new_yhat == cluster]
    distances = cdist(cluster_points, [centroids[cluster-1]])  # Distance to centroid
    closest_10 = np.argsort(distances[:, 0])[:10]  # Get 10 closest points
    closest_indices[cluster] = np.where(new_yhat == cluster)[0][closest_10]  # Original indices

# -----------------------------
# Equilibrium Geometry
# -----------------------------

folder_name = f"{input_directory}/Geom0"
file_path = os.path.join(folder_name, "imag.dat")
    
if os.path.exists(file_path):
    data = np.loadtxt(file_path)
        
y_values_equil = data[:, 1]

# -----------------------------
# Create subplots
# -----------------------------
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# -----------------------------
# Subplot 1: Clusters in PC1 vs PC2
# -----------------------------
for cluster in np.unique(new_yhat):
    row_ix = np.where(new_yhat == cluster)
    axs[0].scatter(soap_feats_3kpca[row_ix, 0], soap_feats_3kpca[row_ix, 1],
                   color=cluster_colors[cluster], label=f'Cluster {cluster}', alpha=0.6)

handles_0, labels_0 = axs[0].get_legend_handles_labels()
axs[0].set_xlabel("Principal Component 1", fontsize = 18)
axs[0].set_ylabel("Principal Component 2", fontsize = 18)

# -----------------------------
# Subplot 2: Imag.dat curves colored by clusters
# -----------------------------
x_values = None
all_spectra = []
selected_80_spectra = []
random_80_spectra = []

choice = best_n_clusters * 10  # Number of spectra to select based on clusters (20 per cluster)

for i in random.sample(range(0, num_folders-1), choice):
    folder_name = f"{base_folder}{i}"
    file_path = os.path.join(folder_name, "imag.dat")
    data = np.loadtxt(file_path)
    y_values = data[:, 1]
    random_80_spectra.append(y_values)

for i in range(num_folders):
    folder_name = f"{base_folder}{i+1}"
    file_path = os.path.join(folder_name, "imag.dat")
    
    if os.path.exists(file_path):
        data = np.loadtxt(file_path)
        
        if x_values is None:
            x_values = data[:, 0]  # Store x values only once
        
        y_values = data[:, 1]
        cluster_label = new_yhat[i]

        # Store all spectra for later averaging
        all_spectra.append(y_values)

        # Store spectra for 80-point average
        if i in [idx for indices in closest_indices.values() for idx in indices]:  # If part of closest 80
            selected_80_spectra.append(y_values)

        # Plot individual spectra
        line2 = axs[1].plot(x_values, y_values, 
                    color=cluster_colors[cluster_label],  
                    alpha=0.3)

axs[1].plot(x_values, y_values_equil, 'black', linewidth=2, label="Equilíbrio")
handles_1, labels_1 = axs[1].get_legend_handles_labels()
axs[1].set_xlim(x_min, x_max)
axs[1].set_ylim(y_min, y_max)
axs[1].set_xlabel("Energia (eV)", fontsize = 18)
axs[1].set_ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize = 18)

# -----------------------------
# Subplot 3: Average Spectra (80-point vs 4998-point)
# -----------------------------
# Compute averages
avg_spectra_80 = np.mean(selected_80_spectra, axis=0)
avg_spectra_80_rand = np.mean(random_80_spectra, axis=0)
avg_spectra_4998 = np.mean(all_spectra, axis=0)

axs[2].plot(x_values, avg_spectra_80, 'r-', linewidth=2, label="Média de 80 Pontos Selecionados por Cluster")
axs[2].plot(x_values, avg_spectra_80_rand, 'g-', linewidth=2, label="Média de 80 Pontos Aleatórios")
axs[2].plot(x_values, avg_spectra_4998, 'b-', linewidth=2, label="Média de 1000 Pontos")
axs[2].plot(x_values, y_values_equil, 'black', linewidth=2, label="Equilibrio")

#for x in experimental_energy:
#    axs[2].axvline(x, color='black', linestyle='--', alpha=0.2)

#for x in experimental_intensity:
#    axs[2].axhline(x, color='black', linestyle='--', alpha=0.2)

axs[2].set_xlim(x_min, x_max)
axs[2].set_ylim(y_min, y_max)
axs[2].set_xlabel("Energy (eV)", fontsize = 18)
axs[2].set_ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize = 18)
axs[2].legend()

# Adjust layout and show plot
plt.tight_layout()
plt.savefig(f"AverageSpectra_{job_name}.pdf", dpi=1000)
fig.legend(handles_0 + handles_1, labels_0 + labels_1, 
           bbox_to_anchor=(0.5, -0.01), loc='upper center', ncol=7, fontsize = 18)
plt.show()

# %%
# %%
base_folder = f"{input_directory}/Geom"

output_file = os.path.join(input_directory, f"ClusterMapping_{job_name}.txt")
with open(output_file, "w") as f:
    for i in range(num_folders):
        f.write(f"Geom{i+1} -> Cluster {new_yhat[i]}\n")

fig, axs = plt.subplots(1, 2, figsize=(16, 10))

# -----------------------------
# Subplot 1: Clusters in PC1 vs PC2
# -----------------------------
for cluster in np.unique(new_yhat):
    row_ix = np.where(new_yhat == cluster)
    axs[0].scatter(
        soap_feats_3kpca[row_ix, 0],
        soap_feats_3kpca[row_ix, 1],
        color=cluster_colors[cluster],
        label=f'Cluster {cluster}',
        alpha=0.6
    )

axs[0].set_xlabel("Principal Component 1", fontsize=48)
axs[0].set_ylabel("Principal Component 2", fontsize=48)
axs[0].tick_params(axis='both', labelsize=32)

# -----------------------------
# Subplot 2: Imag.dat curves colored by clusters
# -----------------------------
x_values = None
for i in range(num_folders):
    folder_name = f"{base_folder}{i+1}"
    file_path = os.path.join(folder_name, "imag.dat")

    if os.path.exists(file_path):
        data = np.loadtxt(file_path)

        if x_values is None:
            x_values = data[:, 0]

        y_values = data[:, 1]
        cluster_label = new_yhat[i]

        axs[1].plot(
            x_values, y_values,
            color=cluster_colors[cluster_label],
            alpha=0.3
        )

# -----------------------------
# Equilibrium Geometry
# -----------------------------

folder_name = f"{input_directory}/Geom0"
file_path = os.path.join(folder_name, "imag.dat")
    
if os.path.exists(file_path):
    data = np.loadtxt(file_path)
        
y_values_equil = data[:, 1]

axs[1].plot(x_values, y_values_equil, color='black', linewidth=2, label="Equilibrium Geometry")
axs[1].set_xlim(x_min, x_max)
axs[1].set_ylim(0.01, y_max)
axs[1].set_xlabel("Energy (eV)", fontsize=48)
axs[1].set_ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize=48)
axs[1].tick_params(axis='both', labelsize=32)

handles0, labels0 = axs[0].get_legend_handles_labels()

cluster_handles = []
cluster_labels = []
for h, l in zip(handles0, labels0):
    if l.startswith("Cluster"):
        cluster_handles.append(h)
        cluster_labels.append(l)

# get equilibrium line legend item from right panel
handles1, labels1 = axs[1].get_legend_handles_labels()

eq_handles = []
eq_labels = []
for h, l in zip(handles1, labels1):
    if l == "Equilibrium Geometry":
        eq_handles.append(h)
        eq_labels.append(l)

# one single global legend with clusters + equilibrium
fig.legend(
    cluster_handles + eq_handles,
    cluster_labels + eq_labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.3),
    ncol=2,
    fontsize=48,
    frameon=False,
    handletextpad=0.8,
    columnspacing=2.8
)

plt.tight_layout(rect=[0, 0.16, 1, 1])
plt.savefig(f"SpectraClustering_{job_name}.pdf", bbox_inches="tight")
plt.show()

# %%
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import os
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# TWO SUBPLOTS: Equilibrium + Average spectra
# -----------------------------
fig, axs = plt.subplots(1, 2, figsize=(16, 10))

# -----------------------------
# Subplot 1: Equilibrium spectrum alone (LEFT)
# -----------------------------
folder_name = f"{input_directory}/Geom0"
file_path = os.path.join(folder_name, "imag.dat")

if os.path.exists(file_path):
    print(file_path)
    data = np.loadtxt(file_path)

    x_values_eq = data[:, 0]
    y_values_eq = data[:, 1]

    axs[0].plot(
        x_values_eq, y_values_eq,
        color='black', linewidth=2
    )

axs[0].set_xlim(x_min, 10)
axs[0].set_ylim(0.01, 60)
axs[0].set_xlabel("Energy (eV)", fontsize=48)
axs[0].set_ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize=48)
axs[0].tick_params(axis='both', labelsize=36)

# padronizar números
axs[0].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
axs[0].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

# -----------------------------
# Subplot 2: Average spectra (RIGHT)
# -----------------------------
avg_spectra_80 = np.mean(selected_80_spectra, axis=0)
avg_spectra_80_rand = np.mean(random_80_spectra, axis=0)
avg_spectra_4998 = np.mean(all_spectra, axis=0)

axs[1].plot(
    x_values, avg_spectra_80,
    color='red', linewidth=2
)

axs[1].plot(
    x_values, avg_spectra_80_rand,
    color='green', linewidth=2, ls=':'
)

axs[1].plot(
    x_values, avg_spectra_4998,
    color='blue', linewidth=2, ls='--'
)

axs[1].plot(
    x_values, y_values_equil,
    color='black', linewidth=2
)

axs[1].set_xlim(x_min, x_max)
axs[1].set_ylim(0.01, y_max)
axs[1].set_xlabel("Energy (eV)", fontsize=48)
axs[1].set_ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize=48)
axs[1].tick_params(axis='both', labelsize=36)

# padronizar números
axs[1].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
axs[1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

# -----------------------------
# Global legend below
# -----------------------------
legend_handles = [
    Line2D([0], [0], color='red', lw=2, label='Average of Points Selected per Cluster'),
    Line2D([0], [0], color='green', ls=':', lw=2, label='Average of Random Points'),
    Line2D([0], [0], color='blue', ls='--', lw=2, label='Average of all Points'),
    Line2D([0], [0], color='black', lw=2, label='Equilibrium')
]

legend_labels = [h.get_label() for h in legend_handles]

fig.legend(
    legend_handles,
    legend_labels,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.4),
    ncol=1,
    fontsize=48,
    frameon=False,
    handletextpad=0.8,
    columnspacing=2.8
)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig(f"AverageAndEqSpectra_{job_name}.pdf", dpi=1000, bbox_inches="tight")
plt.show()

# %%
# -----------------------------
# SEPARATE PLOT
# -----------------------------
# Compute averages

plt.figure(figsize=(8,8))

avg_spectra_80 = np.mean(selected_80_spectra, axis=0)
avg_spectra_80_rand = np.mean(random_80_spectra, axis=0)
avg_spectra_4998 = np.mean(all_spectra, axis=0)

plt.plot(x_values, avg_spectra_80, 'r-', linewidth=2, label="Average of Points Selected per Cluster")
plt.plot(x_values, avg_spectra_80_rand, 'g-', linewidth=2, label="Average of Random Points")
plt.plot(x_values, avg_spectra_4998, 'b-', linewidth=2, label="Average of all Points")
plt.plot(x_values, y_values_equil, 'black', linewidth=2, label="Equilibrium")

#for x in experimental_energy:
#    axs[2].axvline(x, color='black', linestyle='--', alpha=0.2)

#for x in experimental_intensity:
#    axs[2].axhline(x, color='black', linestyle='--', alpha=0.2)

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xlabel("Energy (eV)", fontsize = 32)
plt.ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize = 32)
plt.tick_params(axis='both', labelsize=24)
plt.legend()

# Adjust layout and show plot
plt.tight_layout()
plt.savefig(f"AverageSpectraAlone_{job_name}.pdf", dpi=1000)
fig.legend(handles_0 + handles_1, labels_0 + labels_1, 
           bbox_to_anchor=(0.5, -0.01), loc='upper center', ncol=7, fontsize = 24)
plt.show()

# %%
# %%
# -----------------------------
# Subplot : Equilibrium Spectra
# -----------------------------

plt.figure(figsize=(8, 8))

folder_name = f"{input_directory}/Geom0"
file_path = os.path.join(folder_name, "imag.dat")
    
if os.path.exists(file_path):
    print(file_path)
    data = np.loadtxt(file_path)
        
x_values = data[:, 0]  # Store x values only once
        
y_values = data[:, 1]

# Plot individual spectra
plt.plot(x_values, y_values, 
    color='black', 
    alpha=1)

plt.xlim(x_min, 10)
plt.ylim(y_min, 60)
plt.xlabel("Energy (eV)", fontsize = 32)
plt.ylabel(r'$\mathrm{Im}\,\epsilon$', fontsize = 32)
plt.tick_params(axis='both', labelsize=24)

# Adjust layout and show plot
plt.tight_layout()
plt.savefig(f"EqSpectra_{job_name}.pdf", dpi=1000)
plt.show()


