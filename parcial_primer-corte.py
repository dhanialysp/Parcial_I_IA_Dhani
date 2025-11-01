
# Importación de bibliotecas

import numpy as np                      # Para cálculos numéricos
import pandas as pd                     # Para manipulación de datos 
import matplotlib.pyplot as plt          # Para gráficos
import seaborn as sns                    # Para visualizaciones detalladas

# Paquetes de Aprendizaje Automático 
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import make_classification
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import RFECV

# Algoritmos de Boosting
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from skopt import BayesSearchCV

# Creación del conjunto de datos de muestra 

def generar_dataset_sintetico():
    """Crea un conjunto de datos artificiales con atributos numéricos y categóricos"""
    
    # Generar un conjunto sintético para clasificación
    X, y = make_classification(
        n_samples=1000,         # Número de observaciones
        n_features=20,          # Número de atributos
        n_informative=15,       # Atributos útiles
        n_redundant=5,          # Atributos repetitivos
        n_clusters_per_class=1,
        random_state=42
    )

    # Definir nombres para las columnas
    feature_names = [f'feature_{i}' for i in range(20)]
    df = pd.DataFrame(X, columns=feature_names)

    # Incorporar dos columnas categóricas ficticias
    df['categoria_1'] = np.random.choice(['A', 'B', 'C'], size=1000)
    df['categoria_2'] = np.random.choice(['X', 'Y'], size=1000)

    # Transformar variables categóricas usando LabelEncoder
    le1 = LabelEncoder()
    le2 = LabelEncoder()
    df['categoria_1'] = le1.fit_transform(df['categoria_1'])
    df['categoria_2'] = le2.fit_transform(df['categoria_2'])

    return df, y

# Generar el conjunto de datos
X, y = generar_dataset_sintetico()

# Separa los datos en conjuntos de entrenamiento (80%) y validación (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Dimensiones - Entrenamiento: {X_train.shape}, Validación: {X_test.shape}")

# Aplicación de  XGBOOST

def xgboost_estandar(X_train, X_test, y_train, y_test):
    """Entrena un clasificador simple de XGBoost"""
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"XGBoost - Exactitud estándar: {accuracy:.4f}")
    return model, y_pred


def xgboost_mejorado(X_train, X_test, y_train, y_test):
    """Ajusta XGBoost mediante GridSearchCV"""
    param_grid = {
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'n_estimators': [100, 200],
        'subsample': [0.8, 1.0]
    }

    xgb_model = xgb.XGBClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Parámetros óptimos: {grid_search.best_params_}")
    print(f"XGBoost - Exactitud mejorada: {accuracy:.4f}")

    return best_model, y_pred


print("\n=== XGBOOST ===")
model_xgb_basic, _ = xgboost_estandar(X_train, X_test, y_train, y_test)
model_xgb_opt, _ = xgboost_mejorado(X_train, X_test, y_train, y_test)

# Aplicación de LIGHTGBM

def lightgbm_estandar(X_train, X_test, y_train, y_test):
    """Entrena un clasificador simple de LightGBM"""
    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"LightGBM - Exactitud estándar: {accuracy:.4f}")
    return model, y_pred


def lightgbm_mejorado(X_train, X_test, y_train, y_test):
    """Ajusta LightGBM mediante RandomizedSearchCV"""
    param_dist = {
        'num_leaves': [31, 50, 100],
        'learning_rate': [0.01, 0.05, 0.1],
        'n_estimators': [100, 200, 300],
        'min_child_samples': [20, 50, 100],
        'subsample': [0.8, 0.9, 1.0]
    }

    lgb_model = lgb.LGBMClassifier(random_state=42)

    random_search = RandomizedSearchCV(
        estimator=lgb_model,
        param_distributions=param_dist,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Parámetros óptimos: {random_search.best_params_}")
    print(f"LightGBM - Exactitud mejorada: {accuracy:.4f}")

    return best_model, y_pred


print("\n=== LIGHTGBM ===")
model_lgb_basic, _ = lightgbm_estandar(X_train, X_test, y_train, y_test)
model_lgb_opt, _ = lightgbm_mejorado(X_train, X_test, y_train, y_test)


# 🔹 PARTE 5: Aplicación de CATBOOST


def catboost_estandar(X_train, X_test, y_train, y_test):
    """Entrena un clasificador simple de CatBoost"""
    categorical_features = ['categoria_1', 'categoria_2']
    model = CatBoostClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        cat_features=categorical_features,
        random_state=42,
        verbose=0
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"CatBoost - Exactitud estándar: {accuracy:.4f}")
    return model, y_pred


def catboost_mejorado(X_train, X_test, y_train, y_test):
    """Ajusta CatBoost mediante optimización bayesiana"""
    categorical_features = ['categoria_1', 'categoria_2']

    search_spaces = {
        'depth': [4, 5, 6, 7, 8],
        'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
        'l2_leaf_reg': [1, 3, 5, 7, 9],
        'iterations': [100, 200, 300]
    }

    cb_model = CatBoostClassifier(cat_features=categorical_features, random_state=42, verbose=0)

    bayes_search = BayesSearchCV(
        estimator=cb_model,
        search_spaces=search_spaces,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    bayes_search.fit(X_train, y_train)
    best_model = bayes_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Parámetros óptimos: {bayes_search.best_params_}")
    print(f"CatBoost - Exactitud mejorada: {accuracy:.4f}")

    return best_model, y_pred


print("\n=== CATBOOST ===")
model_cb_basic, _ = catboost_estandar(X_train, X_test, y_train, y_test)
model_cb_opt, _ = catboost_mejorado(X_train, X_test, y_train, y_test)

#  Análisis de algoritmos

def analisis_detallado(modelos, nombres, X_test, y_test):
    """Analiza los algoritmos comparando Exactitud y Validación Cruzada"""
    resultados = []
    for nombre, modelo in zip(nombres, modelos):
        y_pred = modelo.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring='accuracy')
        resultados.append({
            'Modelo': nombre,
            'Accuracy': accuracy,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std()
        })
        print(f"\n{nombre}:")
        print(f"  Exactitud: {accuracy:.4f}")
        print(f"  Puntaje CV: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    return pd.DataFrame(resultados)

modelos = [model_xgb_opt, model_lgb_opt, model_cb_opt]
nombres = ['XGBoost', 'LightGBM', 'CatBoost']

resultados_df = analisis_detallado(modelos, nombres, X_test, y_test)

print("\n" + "="*50)
print("CONTRASTE FINAL DE ALGORITMOS")
print("="*50)
print(resultados_df.to_string(index=False))

 # Representación gráfica de los datos 
 
def representar_resultados(resultados_df):
    """Produce diagramas comparativos de los algoritmos"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Diagrama 1: Exactitud
    axes[0, 0].bar(resultados_df['Modelo'], resultados_df['Accuracy'])
    axes[0, 0].set_title('Contraste de Exactitud')
    axes[0, 0].set_ylabel('Exactitud')

    # Diagrama 2: Validación cruzada
    axes[0, 1].bar(resultados_df['Modelo'], resultados_df['CV Mean'],
                   yerr=resultados_df['CV Std'], capsize=5)
    axes[0, 1].set_title('Validación Cruzada (5-pliegues)')
    axes[0, 1].set_ylabel('Puntaje CV')

    # Diagrama 3: Relevancia de atributos (XGBoost)
    importancias = model_xgb_opt.feature_importances_
    indices = np.argsort(importancias)[::-1][:10]
    features = X_train.columns
    axes[1, 0].bar(range(10), importancias[indices][:10])
    axes[1, 0].set_title('Top 10 Atributos (XGBoost)')
    axes[1, 0].set_xticks(range(10))
    axes[1, 0].set_xticklabels(features[indices][:10], rotation=45)

    # Diagrama 4: Matriz de confusión del algoritmo superior
    mejor_modelo_idx = resultados_df['Accuracy'].idxmax()
    mejor_modelo = modelos[mejor_modelo_idx]
    mejor_nombre = resultados_df.loc[mejor_modelo_idx, 'Modelo']
    y_pred_best = mejor_modelo.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[1, 1])
    axes[1, 1].set_title(f'Matriz de Confusión - {mejor_nombre}')
    axes[1, 1].set_xlabel('Predicción')
    axes[1, 1].set_ylabel('Valor Real')

    plt.tight_layout()
    plt.show()

# Ejecuta la representación gráfica
representar_resultados(resultados_df)