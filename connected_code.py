# Librerías
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# =============== CARGA Y PREPROCESAMIENTO ===============
# Cargar el conjunto de datos Iris
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target  # etiquetas reales (0, 1, 2)

# Estandarizar las características (importante para K-Means y PCA)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=iris.feature_names)

# Reducción de dimensionalidad con PCA a 3 componentes (para visualización 3D)
pca = PCA(n_components=3)
X_pca = pd.DataFrame(pca.fit_transform(X_scaled), columns=['PC1', 'PC2', 'PC3'])

# Mostrar varianza explicada por cada componente principal
print("Varianza explicada por cada componente PCA:")
print(pca.explained_variance_ratio_)
print(f"Varianza total explicada: {sum(pca.explained_variance_ratio_):.3f}\n")

# =============== EXPERIMENTACIÓN CON K = 2, 4, 5 ===============
valores_k = [2, 4, 5]

sil_scores_original = {}  # para datos estandarizados
sil_scores_pca = {}       # para datos con PCA

print("Evaluación de Silhouette Score para diferentes valores de K:\n")
print("K | Silhouette (datos originales) | Silhouette (PCA)")
print("-" * 70)

for k in valores_k:
    # Modelo KMeans con datos originales escalados
    kmeans_orig = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters_orig = kmeans_orig.fit_predict(X_scaled)
    score_orig = silhouette_score(X_scaled, clusters_orig)
    sil_scores_original[k] = score_orig

    # Modelo KMeans con datos PCA
    kmeans_pca = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters_pca = kmeans_pca.fit_predict(X_pca)
    score_pca = silhouette_score(X_pca, clusters_pca)
    sil_scores_pca[k] = score_pca

    print(f"{k} | {score_orig:28.3f} | {score_pca:22.3f}")

# =============== CONCLUSIONES ===============
print("\n" + "="*60)
print("CONCLUSIONES")
print("="*60)

mejor_k_orig = max(sil_scores_original, key=sil_scores_original.get)
mejor_k_pca = max(sil_scores_pca, key=sil_scores_pca.get)

print(f"\n• Mejor K usando datos originales: K = {mejor_k_orig}  Score = {sil_scores_original[mejor_k_orig]:.3f}")
print(f"• Mejor K usando datos con PCA:     K = {mejor_k_pca}  Score = {sil_scores_pca[mejor_k_pca]:.3f}")

print("\n• Interpretación:")
print("  - Un Silhouette Score más alto indica mejores clusters.")
print("  - El dataset Iris tiene 3 clases reales, pero estamos probando K = 2, 4 y 5.")
print("  - Usualmente K = 2 da el mejor score porque dos especies están muy separadas.")
print("  - K = 4 y K = 5 crean clusters artificiales, por lo que el score baja.")

# =============== GRÁFICOS EXPLICATIVOS ===============
# 1) Gráfico de barras: comparación de Silhouette Scores
scores_df = pd.DataFrame({
    'K': valores_k,
    'Silhouette_Original': [sil_scores_original[k] for k in valores_k],
    'Silhouette_PCA': [sil_scores_pca[k] for k in valores_k]
})

plt.figure(figsize=(8,5))
x = range(len(valores_k))
width = 0.35
plt.bar([xi - width/2 for xi in x], scores_df['Silhouette_Original'], width=width, label='Original (escalado)')
plt.bar([xi + width/2 for xi in x], scores_df['Silhouette_PCA'], width=width, label='PCA (3 comp.)')
plt.xticks(x, [str(k) for k in valores_k])
plt.xlabel('K (número de clusters)')
plt.ylabel('Silhouette Score')
plt.title('Comparación de Silhouette Score: Datos originales vs PCA')
plt.ylim(0, 1)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 2) Scatter PC1 vs PC2 mostrando clusters para el mejor K (original) y mejor K (PCA)
# Reajustar KMeans para obtener etiquetas consistentes y poder graficar
k_best_orig = KMeans(n_clusters=mejor_k_orig, random_state=42, n_init=10).fit(X_scaled)
labels_best_orig = k_best_orig.labels_

k_best_pca = KMeans(n_clusters=mejor_k_pca, random_state=42, n_init=10).fit(X_pca)
labels_best_pca = k_best_pca.labels_

# Usamos las dos primeras componentes para graficar (PC1 vs PC2)
plt.figure(figsize=(14,6))

# Izquierda: clusters según KMeans ajustado sobre X_scaled (pero proyectado en PC1-PC2)
plt.subplot(1, 2, 1)
sns.scatterplot(x=X_pca['PC1'], y=X_pca['PC2'], hue=labels_best_orig, palette='deep', s=60, legend='full')
plt.title(f'Clusters (K={mejor_k_orig}) -> KMeans ajustado en datos originales (proyección PC1-PC2)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Cluster', loc='best')
plt.grid(alpha=0.3)

# Derecha: clusters según KMeans ajustado sobre X_pca
plt.subplot(1, 2, 2)
sns.scatterplot(x=X_pca['PC1'], y=X_pca['PC2'], hue=labels_best_pca, palette='deep', s=60, legend='full', marker='o')
plt.title(f'Clusters (K={mejor_k_pca}) -> KMeans ajustado en espacio PCA (PC1-PC2)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Cluster', loc='best')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# 3) (Opcional informativo) Imprimir los scores en una forma tabular más clara
print("\nResumen de Silhouette Scores por K:")
print(scores_df.to_string(index=False))
