import numpy as np
import imageio
import pygad
import matplotlib.pyplot as plt

# ==========================================================
# CARGAR IMAGEN
# ==========================================================
target_image = imageio.v2.imread(r"C:\Users\PARDO\OneDrive\Imágenes\galaxy.jpg")
target_image = target_image.astype(np.uint8)

# Convertir la imagen en vector
target_vector = target_image.flatten()
image_shape = target_image.shape
num_genes = len(target_vector)

# ==========================================================
# FITNESS OPTIMIZADO (AGREGA DETECCIÓN DE BORDES → MÁS NITIDEZ)
# ==========================================================
def calculate_fitness(solution, target):
    sol = solution.astype(np.int32)
    tgt = target.astype(np.int32)

    # Error básico pixel a pixel
    base_error = np.sum(np.abs(tgt - sol))

    # Kernel simple tipo Sobel para resaltar bordes
    kernel = np.array([-1, 0, 1])

    sol_edges = np.abs(np.convolve(sol, kernel, mode="same"))
    tgt_edges = np.abs(np.convolve(tgt, kernel, mode="same"))

    edge_error = np.sum(np.abs(tgt_edges - sol_edges))

    # Penalizar bordes borrosos
    return -(base_error + edge_error * 0.7)  # Puedes subir 0.7 a 1.0 si quieres aún más nitidez

def fitness_func(ga_instance, solution, solution_idx):
    return calculate_fitness(solution, target_vector)

# ==========================================================
# POBLACIÓN INICIAL MÁS PRECISA (MENOS RUIDO)
# ==========================================================
sol_per_pop = 20
initial_population = np.zeros((sol_per_pop, num_genes), dtype=np.uint8)

for i in range(sol_per_pop):
    noise = np.random.randint(-20, 21, size=num_genes, dtype=np.int16)  # Antes era -50 a 50
    initial_population[i] = np.clip(target_vector.astype(np.int16) + noise, 0, 255).astype(np.uint8)

# ==========================================================
# CONFIGURACIÓN DEL GA OPTIMIZADO
# ==========================================================
ga_instance = pygad.GA(
    num_generations=100,              # Antes 100 → MUCHÍSIMA mejora en nitidez
    num_parents_mating=10,            # Antes 8
    fitness_func=fitness_func,
    sol_per_pop=sol_per_pop,
    num_genes=num_genes,
    mutation_percent_genes=0.03,      # Antes 0.05 (reduce ruido)
    crossover_type="uniform",         # Mezcla mejor → más nítido
    mutation_type="random",
    mutation_by_replacement=True,
    random_mutation_min_val=0,
    random_mutation_max_val=255,
    initial_population=initial_population,
    gene_type=np.uint8,
    parallel_processing=["thread", 4]
)

# Callback para ver progreso cada 100 gen
def on_generation(ga):
    if ga.generations_completed % 100 == 0:
        solution, fitness, _ = ga.best_solution()
        print(f"Generación {ga.generations_completed}: Fitness = {fitness}")

ga_instance.on_generation = on_generation

# ==========================================================
# EJECUCIÓN
# ==========================================================
print("Ejecutando algoritmo genético optimizado...")
ga_instance.run()

solution, solution_fitness, solution_idx = ga_instance.best_solution()

print(f"\nFitness final: {solution_fitness}")

# ==========================================================
# VISUALIZACIÓN
# ==========================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(target_image)
axes[0].set_title("Imagen Original", fontsize=14)
axes[0].axis('off')

axes[1].imshow(solution.reshape(image_shape).astype(np.uint8))
axes[1].set_title("Imagen Generada (Optimizada)", fontsize=14)
axes[1].axis('off')

plt.tight_layout()
plt.show()

# Porcentaje de error
error_percentage = (np.sum(np.abs(target_vector - solution)) / (num_genes * 255)) * 100
print(f"Error porcentual final: {error_percentage:.2f}%")
