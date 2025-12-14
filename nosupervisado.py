"""
MODELOS DE APRENDIZAJE NO SUPERVISADO PARA TRANSMILENIO
Análisis de patrones, clustering y segmentación de usuarios y estaciones

Técnicas implementadas:
1. K-Means Clustering (usuarios y estaciones)
2. DBSCAN (detección de patrones espaciales)
3. Hierarchical Clustering (segmentación jerárquica)
4. PCA (reducción de dimensionalidad)
5. Isolation Forest (detección de anomalías)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

print("="*80)
print("APRENDIZAJE NO SUPERVISADO - TRANSMILENIO")
print("Segmentación de Usuarios, Estaciones y Detección de Patrones")
print("="*80)

# ============================================================================
# 1. GENERACIÓN DE DATASETS PARA APRENDIZAJE NO SUPERVISADO
# ============================================================================

def generar_dataset_usuarios(n_usuarios=2000):
    """
    Genera dataset de perfiles de usuarios de TransMilenio
    basado en patrones de uso real
    """
    np.random.seed(42)
    
    # Definir tipos de usuarios con características distintas
    tipos_usuarios = {
        'Trabajador Regular': {
            'proporcion': 0.40,
            'viajes_semana': (8, 12),
            'hora_pico_uso': (7, 9, 17, 19),
            'distancia_promedio': (8, 15),
            'gasto_mensual': (80000, 120000)
        },
        'Estudiante': {
            'proporcion': 0.25,
            'viajes_semana': (6, 10),
            'hora_pico_uso': (6, 8, 14, 16),
            'distancia_promedio': (5, 12),
            'gasto_mensual': (40000, 70000)
        },
        'Usuario Ocasional': {
            'proporcion': 0.20,
            'viajes_semana': (2, 5),
            'hora_pico_uso': (10, 14, 15, 18),
            'distancia_promedio': (3, 8),
            'gasto_mensual': (20000, 50000)
        },
        'Trabajador Flexible': {
            'proporcion': 0.10,
            'viajes_semana': (5, 8),
            'hora_pico_uso': (9, 12, 15, 17),
            'distancia_promedio': (6, 13),
            'gasto_mensual': (60000, 100000)
        },
        'Usuario Nocturno': {
            'proporcion': 0.05,
            'viajes_semana': (4, 7),
            'hora_pico_uso': (20, 23, 5, 7),
            'distancia_promedio': (7, 14),
            'gasto_mensual': (50000, 90000)
        }
    }
    
    usuarios = []
    user_id = 1
    
    for tipo, config in tipos_usuarios.items():
        n_tipo = int(n_usuarios * config['proporcion'])
        
        for _ in range(n_tipo):
            # Generar características del usuario
            viajes_semana = np.random.randint(*config['viajes_semana'])
            viajes_mes = viajes_semana * 4 + np.random.randint(-3, 4)
            
            # Hora de uso promedio (combinación de horas pico)
            horas_uso = config['hora_pico_uso']
            hora_promedio = np.random.choice([horas_uso[0], horas_uso[1], 
                                             horas_uso[2], horas_uso[3]])
            hora_promedio += np.random.normal(0, 0.5)
            
            # Distancia y tiempo
            distancia_promedio = np.random.uniform(*config['distancia_promedio'])
            tiempo_promedio = distancia_promedio * np.random.uniform(3, 5)  # min/km
            
            # Gasto mensual
            gasto_mensual = np.random.uniform(*config['gasto_mensual'])
            
            # Días de uso preferidos (1=Lunes, 7=Domingo)
            if tipo == 'Trabajador Regular':
                dias_uso = np.random.choice([1, 2, 3, 4, 5], size=5, replace=False)
            elif tipo == 'Estudiante':
                dias_uso = np.random.choice([1, 2, 3, 4, 5], size=np.random.randint(4, 6))
            else:
                dias_uso = np.random.choice(range(1, 8), size=np.random.randint(3, 7))
            
            frecuencia_dias_uso = len(dias_uso) / 7
            
            # Variabilidad en horarios (menor = más consistente)
            variabilidad_horario = np.random.uniform(0.5, 3.0)
            if tipo == 'Trabajador Regular':
                variabilidad_horario *= 0.5  # Más consistente
            
            # Uso de transbordos
            usa_transbordos = np.random.choice([0, 1], p=[0.4, 0.6])
            numero_transbordos = np.random.poisson(0.8) if usa_transbordos else 0
            
            # Tipo de tarifa
            if tipo == 'Estudiante':
                tipo_tarifa = 'Estudiante'
            elif np.random.random() < 0.15:
                tipo_tarifa = 'Adulto Mayor'
            else:
                tipo_tarifa = 'General'
            
            # Antigüedad como usuario (meses)
            antiguedad_meses = np.random.randint(1, 60)
            
            # Satisfacción (1-5)
            satisfaccion = np.random.normal(3.5, 0.8)
            satisfaccion = max(1, min(5, satisfaccion))
            
            usuarios.append({
                'user_id': user_id,
                'tipo_usuario_real': tipo,  # Para validación, no se usaría en clustering
                'viajes_por_semana': viajes_semana,
                'viajes_por_mes': viajes_mes,
                'hora_promedio_uso': round(hora_promedio, 2),
                'distancia_promedio_km': round(distancia_promedio, 2),
                'tiempo_promedio_min': round(tiempo_promedio, 2),
                'gasto_mensual_cop': round(gasto_mensual, 0),
                'frecuencia_dias_uso': round(frecuencia_dias_uso, 2),
                'variabilidad_horario': round(variabilidad_horario, 2),
                'numero_transbordos': numero_transbordos,
                'tipo_tarifa': tipo_tarifa,
                'antiguedad_meses': antiguedad_meses,
                'satisfaccion': round(satisfaccion, 1)
            })
            user_id += 1
    
    df_usuarios = pd.DataFrame(usuarios)
    return df_usuarios

def generar_dataset_estaciones(n_estaciones=50):
    """
    Genera dataset de características de estaciones de TransMilenio
    """
    np.random.seed(42)
    
    # Estaciones reales de TransMilenio
    nombres_estaciones = [
        'Portal Norte', 'Calle 100', 'Alcalá', 'Av. Chile', 'Museo Nacional',
        'Av. Jiménez', 'Tercer Milenio', 'NQS Calle 75', 'Suba Calle 95',
        'Portal Sur', 'Américas Calle 6', 'Portal Tunal', 'Av. 68',
        'Portal 20 de Julio', 'Calle 26', 'Banderas', 'Heroes', 'CAD',
        'Suba Av. Boyacá', 'Granja Carrefour', 'Calle 76', 'Calle 85',
        'Prado', 'Flores', 'Quirigua', 'Marly', 'Profamilia', 'Calle 19',
        'Policarpa', 'Bicentenario', 'Ricaurte', 'Universidades', 'Calle 6',
        'NQS Calle 38 Sur', 'Portal Usme', 'Molinos', 'Biblioteca Tintal',
        'Zona Franca', 'Boyacá', 'Mandalay', 'Pradera', 'Av. Rojas',
        'Normandía', 'Ferias', 'Carrera 77', 'Minuto de Dios', 'Gratamira',
        'Las Aguas', 'San Victorino', 'Calle 45'
    ]
    
    # Añadir más estaciones ficticias si es necesario
    if n_estaciones > len(nombres_estaciones):
        for i in range(n_estaciones - len(nombres_estaciones)):
            nombres_estaciones.append(f'Estación {i+1}')
    
    nombres_estaciones = nombres_estaciones[:n_estaciones]
    
    # Tipos de zona
    zonas = ['Residencial', 'Comercial', 'Mixta', 'Industrial', 'Universitaria']
    
    estaciones = []
    
    for i, nombre in enumerate(nombres_estaciones):
        # Ubicación (coordenadas ficticias normalizadas)
        latitud = np.random.uniform(4.5, 4.8)  # Rango aproximado Bogotá
        longitud = np.random.uniform(-74.2, -74.0)
        
        # Tipo de zona
        zona = np.random.choice(zonas, p=[0.3, 0.25, 0.25, 0.1, 0.1])
        
        # Afluencia diaria (personas)
        if 'Portal' in nombre or 'Calle 26' in nombre:
            afluencia_base = np.random.randint(15000, 30000)
        elif 'Av.' in nombre or zona == 'Comercial':
            afluencia_base = np.random.randint(8000, 15000)
        else:
            afluencia_base = np.random.randint(3000, 10000)
        
        afluencia_diaria = afluencia_base + np.random.randint(-1000, 1000)
        
        # Número de rutas que pasan
        numero_rutas = np.random.randint(2, 8)
        
        # Conectividad (estaciones accesibles directamente)
        conectividad = np.random.randint(1, 5)
        
        # Infraestructura (puntuación 1-10)
        infraestructura = np.random.uniform(4, 9)
        
        # Tiempo promedio de espera (minutos)
        tiempo_espera = np.random.uniform(2, 10)
        
        # Nivel de congestión (1-10)
        congestion = afluencia_diaria / 2000 + np.random.uniform(-1, 1)
        congestion = max(1, min(10, congestion))
        
        # Accesibilidad (distancia a transporte complementario)
        accesibilidad = np.random.uniform(5, 10)
        
        # POIs cercanos (Puntos de Interés)
        pois_cercanos = np.random.poisson(5)
        
        # Índice socioeconómico de la zona (1-6, estratos)
        if zona == 'Residencial':
            estrato = np.random.choice([2, 3, 4, 5], p=[0.3, 0.4, 0.2, 0.1])
        elif zona == 'Comercial':
            estrato = np.random.choice([3, 4, 5, 6], p=[0.3, 0.3, 0.3, 0.1])
        else:
            estrato = np.random.choice([2, 3, 4], p=[0.4, 0.4, 0.2])
        
        # Incidentes de seguridad al mes
        incidentes_seguridad = np.random.poisson(2)
        
        # Satisfacción de usuarios (1-5)
        satisfaccion = np.random.normal(3.5, 0.7)
        satisfaccion = max(1, min(5, satisfaccion))
        
        estaciones.append({
            'estacion_id': i + 1,
            'nombre_estacion': nombre,
            'latitud': round(latitud, 6),
            'longitud': round(longitud, 6),
            'tipo_zona': zona,
            'afluencia_diaria': afluencia_diaria,
            'numero_rutas': numero_rutas,
            'conectividad': conectividad,
            'infraestructura_score': round(infraestructura, 2),
            'tiempo_espera_promedio': round(tiempo_espera, 2),
            'nivel_congestion': round(congestion, 2),
            'accesibilidad_score': round(accesibilidad, 2),
            'pois_cercanos': pois_cercanos,
            'estrato_zona': estrato,
            'incidentes_seguridad_mes': incidentes_seguridad,
            'satisfaccion_usuarios': round(satisfaccion, 2)
        })
    
    df_estaciones = pd.DataFrame(estaciones)
    return df_estaciones

def generar_dataset_viajes(n_viajes=5000):
    """
    Genera dataset de viajes individuales para análisis de patrones
    """
    np.random.seed(42)
    
    viajes = []
    
    for i in range(n_viajes):
        fecha = datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 180))
        hora = np.random.randint(5, 23)
        minuto = np.random.randint(0, 60)
        dia_semana = fecha.weekday()
        
        # Duración del viaje
        duracion = np.random.uniform(10, 90)
        
        # Distancia
        distancia = np.random.uniform(2, 25)
        
        # Número de transbordos
        transbordos = np.random.choice([0, 1, 2, 3], p=[0.4, 0.4, 0.15, 0.05])
        
        # Costo
        costo_base = 2950
        costo = costo_base * (1 + transbordos * 0.3) + np.random.randint(-200, 200)
        
        # Ocupación del bus (%)
        if (7 <= hora <= 9) or (17 <= hora <= 19):
            ocupacion = np.random.uniform(70, 100)
        else:
            ocupacion = np.random.uniform(30, 70)
        
        # Retraso respecto al horario programado (minutos)
        retraso = max(0, np.random.normal(3, 5))
        
        viajes.append({
            'viaje_id': i + 1,
            'fecha': fecha,
            'hora': hora,
            'minuto': minuto,
            'dia_semana': dia_semana,
            'duracion_min': round(duracion, 2),
            'distancia_km': round(distancia, 2),
            'numero_transbordos': transbordos,
            'costo_cop': round(costo, 0),
            'ocupacion_porcentaje': round(ocupacion, 2),
            'retraso_min': round(retraso, 2)
        })
    
    df_viajes = pd.DataFrame(viajes)
    return df_viajes

# Generar datasets
print("\n📊 Generando datasets para análisis no supervisado...")
df_usuarios = generar_dataset_usuarios(2000)
df_estaciones = generar_dataset_estaciones(50)
df_viajes = generar_dataset_viajes(5000)

print(f"✅ Dataset usuarios: {len(df_usuarios)} registros")
print(f"✅ Dataset estaciones: {len(df_estaciones)} registros")
print(f"✅ Dataset viajes: {len(df_viajes)} registros")

# Guardar datasets
df_usuarios.to_csv('usuarios_transmilenio.csv', index=False)
df_estaciones.to_csv('estaciones_transmilenio.csv', index=False)
df_viajes.to_csv('viajes_transmilenio.csv', index=False)
print("✅ Datasets guardados")

# ============================================================================
# 2. ANÁLISIS EXPLORATORIO PARA CLUSTERING
# ============================================================================

def analisis_exploratorio_clustering(df_usuarios, df_estaciones):
    """Análisis exploratorio previo al clustering"""
    print("\n" + "="*80)
    print("ANÁLISIS EXPLORATORIO PARA CLUSTERING")
    print("="*80)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Distribución de viajes por semana
    axes[0, 0].hist(df_usuarios['viajes_por_semana'], bins=20, 
                    color='steelblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Distribución de Viajes por Semana', 
                         fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Viajes por Semana')
    axes[0, 0].set_ylabel('Frecuencia')
    
    # 2. Gasto mensual vs Viajes
    axes[0, 1].scatter(df_usuarios['viajes_por_mes'], 
                       df_usuarios['gasto_mensual_cop'],
                       alpha=0.5, s=30)
    axes[0, 1].set_title('Gasto Mensual vs Número de Viajes', 
                         fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Viajes por Mes')
    axes[0, 1].set_ylabel('Gasto Mensual (COP)')
    
    # 3. Hora de uso promedio
    axes[0, 2].hist(df_usuarios['hora_promedio_uso'], bins=24, 
                    color='coral', edgecolor='black', alpha=0.7)
    axes[0, 2].set_title('Distribución de Hora Promedio de Uso', 
                         fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Hora del Día')
    axes[0, 2].set_ylabel('Frecuencia')
    
    # 4. Afluencia por estación
    top_10_estaciones = df_estaciones.nlargest(10, 'afluencia_diaria')
    axes[1, 0].barh(range(len(top_10_estaciones)), 
                    top_10_estaciones['afluencia_diaria'],
                    color='green', alpha=0.7)
    axes[1, 0].set_yticks(range(len(top_10_estaciones)))
    axes[1, 0].set_yticklabels(top_10_estaciones['nombre_estacion'], fontsize=8)
    axes[1, 0].set_title('Top 10 Estaciones por Afluencia', 
                         fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Afluencia Diaria')
    axes[1, 0].invert_yaxis()
    
    # 5. Relación infraestructura vs satisfacción
    axes[1, 1].scatter(df_estaciones['infraestructura_score'],
                       df_estaciones['satisfaccion_usuarios'],
                       s=df_estaciones['afluencia_diaria']/100,
                       alpha=0.6, c=df_estaciones['nivel_congestion'],
                       cmap='RdYlGn_r')
    axes[1, 1].set_title('Infraestructura vs Satisfacción (tamaño=afluencia)', 
                         fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Score de Infraestructura')
    axes[1, 1].set_ylabel('Satisfacción de Usuarios')
    
    # 6. Distribución de tipos de zona
    zona_counts = df_estaciones['tipo_zona'].value_counts()
    axes[1, 2].pie(zona_counts.values, labels=zona_counts.index, autopct='%1.1f%%',
                   colors=['#ff9999','#66b3ff','#99ff99','#ffcc99','#ff99cc'])
    axes[1, 2].set_title('Distribución de Tipos de Zona', 
                         fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('eda_clustering.png', dpi=300, bbox_inches='tight')
    print("✅ Gráficos guardados en 'eda_clustering.png'")
    plt.show()

analisis_exploratorio_clustering(df_usuarios, df_estaciones)

# ============================================================================
# 3. CLUSTERING DE USUARIOS (K-MEANS)
# ============================================================================

def clustering_usuarios_kmeans(df_usuarios, n_clusters_range=range(2, 8)):
    """
    Clustering de usuarios usando K-Means
    Encuentra el número óptimo de clusters
    """
    print("\n" + "="*80)
    print("CLUSTERING DE USUARIOS - K-MEANS")
    print("="*80)
    
    # Seleccionar features para clustering
    features_clustering = [
        'viajes_por_semana', 'viajes_por_mes', 'hora_promedio_uso',
        'distancia_promedio_km', 'tiempo_promedio_min', 'gasto_mensual_cop',
        'frecuencia_dias_uso', 'variabilidad_horario', 'numero_transbordos',
        'antiguedad_meses'
    ]
    
    X = df_usuarios[features_clustering].copy()
    
    # Normalizar datos
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Método del codo y Silhouette score
    inertias = []
    silhouette_scores = []
    
    print("\n📊 Evaluando número óptimo de clusters...")
    for n_clusters in n_clusters_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
        print(f"  k={n_clusters}: Silhouette={silhouette_scores[-1]:.3f}")
    
    # Visualizar método del codo
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(n_clusters_range, inertias, 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Número de Clusters', fontweight='bold')
    axes[0].set_ylabel('Inercia', fontweight='bold')
    axes[0].set_title('Método del Codo', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(n_clusters_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Número de Clusters', fontweight='bold')
    axes[1].set_ylabel('Silhouette Score', fontweight='bold')
    axes[1].set_title('Silhouette Score por Número de Clusters', 
                     fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('elbow_method_usuarios.png', dpi=300, bbox_inches='tight')
    print("✅ Gráfico del método del codo guardado")
    plt.show()
    
    # Seleccionar número óptimo (mayor silhouette)
    optimal_k = n_clusters_range[np.argmax(silhouette_scores)]
    print(f"\n✅ Número óptimo de clusters: {optimal_k}")
    print(f"✅ Silhouette Score: {max(silhouette_scores):.3f}")
    
    # Entrenar modelo final
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df_usuarios['cluster'] = kmeans_final.fit_predict(X_scaled)
    
    # Analizar clusters
    print("\n" + "="*60)
    print("PERFIL DE CLUSTERS DE USUARIOS")
    print("="*60)
    
    for cluster_id in range(optimal_k):
        cluster_data = df_usuarios[df_usuarios['cluster'] == cluster_id]
        print(f"\n🔹 CLUSTER {cluster_id} ({len(cluster_data)} usuarios - {len(cluster_data)/len(df_usuarios)*100:.1f}%)")
        print("-"*60)
        print(f"  Viajes/semana: {cluster_data['viajes_por_semana'].mean():.1f}")
        print(f"  Hora promedio uso: {cluster_data['hora_promedio_uso'].mean():.1f}h")
        print(f"  Distancia promedio: {cluster_data['distancia_promedio_km'].mean():.1f} km")
        print(f"  Gasto mensual: ${cluster_data['gasto_mensual_cop'].mean():,.0f} COP")
        print(f"  Transbordos: {cluster_data['numero_transbordos'].mean():.2f}")
        print(f"  Variabilidad horario: {cluster_data['variabilidad_horario'].mean():.2f}")
    
    return kmeans_final, scaler, df_usuarios

kmeans_model, scaler_usuarios, df_usuarios_clustered = clustering_usuarios_kmeans(df_usuarios)

# ============================================================================
# 4. VISUALIZACIÓN DE CLUSTERS CON PCA
# ============================================================================

def visualizar_clusters_pca(df_usuarios, features_clustering):
    """Visualiza clusters usando PCA para reducir a 2D"""
    print("\n" + "="*80)
    print("VISUALIZACIÓN DE CLUSTERS CON PCA")
    print("="*80)
    
    X = df_usuarios[features_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Aplicar PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"✅ Varianza explicada: {pca.explained_variance_ratio_.sum()*100:.2f}%")
    print(f"  - PC1: {pca.explained_variance_ratio_[0]*100:.2f}%")
    print(f"  - PC2: {pca.explained_variance_ratio_[1]*100:.2f}%")
    
    # Visualizar
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Gráfico 1: Clusters en espacio PCA
    scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], 
                             c=df_usuarios['cluster'], 
                             cmap='viridis', alpha=0.6, s=50)
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', 
                      fontweight='bold')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', 
                      fontweight='bold')
    axes