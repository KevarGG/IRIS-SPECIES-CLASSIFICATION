import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configuración de la página
st.set_page_config(
    page_title="Clasificación de Especies de Iris",
    page_icon="🌸",
    layout="wide"
)

# Título principal
st.title("🌸 Clasificación de Especies de Iris")
st.markdown("---")

# Cargar datos
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'Iris setosa', 1: 'Iris versicolor', 2: 'Iris virginica'})
    return df, iris

df, iris = load_data()

# Sidebar para navegación
st.sidebar.title("Navegación")
page = st.sidebar.radio("Selecciona una página:", 
                        ["📊 Análisis Exploratorio", 
                         "🤖 Entrenamiento del Modelo", 
                         "🔮 Realizar Predicciones"])

# Página 1: Análisis Exploratorio
if page == "📊 Análisis Exploratorio":
    st.header("📊 Análisis Exploratorio de Datos")
    
    # Mostrar datos
    st.subheader("Datos del Dataset Iris")
    st.write(f"**Total de muestras:** {len(df)}")
    st.write(f"**Características:** {list(df.columns[:4])}")
    st.write(f"**Especies:** {list(df['species_name'].unique())}")
    
    # Mostrar dataframe
    if st.checkbox("Mostrar datos completos"):
        st.dataframe(df)
    
    # Estadísticas descriptivas
    st.subheader("Estadísticas Descriptivas")
    st.dataframe(df.describe())
    
    # Distribución de especies
    st.subheader("Distribución de Especies")
    col1, col2 = st.columns(2)
    
    with col1:
        species_count = df['species_name'].value_counts()
        fig1 = px.pie(values=species_count.values, 
                     names=species_count.index,
                     title="Distribución de Especies")
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = px.histogram(df, x='species_name', 
                           title="Conteo por Especie",
                           color='species_name')
        st.plotly_chart(fig2, use_container_width=True)
    
    # Histogramas de características
    st.subheader("Distribución de Características por Especie")
    feature = st.selectbox("Selecciona una característica:", 
                          df.columns[:4])
    
    fig3 = px.histogram(df, x=feature, color='species_name',
                       marginal="box", 
                       title=f"Distribución de {feature} por Especie")
    st.plotly_chart(fig3, use_container_width=True)
    
    # Matriz de correlación
    st.subheader("Matriz de Correlación")
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    fig4 = px.imshow(corr_matrix,
                    text_auto=True,
                    aspect="auto",
                    title="Matriz de Correlación")
    st.plotly_chart(fig4, use_container_width=True)
    
    # Scatter plot matrix
    st.subheader("Matriz de Scatter Plots")
    fig5 = px.scatter_matrix(df,
                            dimensions=df.columns[:4],
                            color='species_name',
                            title="Matriz de Scatter Plots por Especie")
    st.plotly_chart(fig5, use_container_width=True)

# Página 2: Entrenamiento del Modelo
elif page == "🤖 Entrenamiento del Modelo":
    st.header("🤖 Entrenamiento del Modelo de Clasificación")
    
    # Configuración del modelo
    st.sidebar.subheader("Configuración del Modelo")
    test_size = st.sidebar.slider("Tamaño del conjunto de prueba:", 
                                 0.1, 0.5, 0.2, 0.05)
    n_estimators = st.sidebar.slider("Número de estimadores:", 
                                    10, 200, 100, 10)
    random_state = st.sidebar.number_input("Random state:", 
                                          value=42)
    
    # Preparar datos
    X = df[['sepal length (cm)', 'sepal width (cm)', 
            'petal length (cm)', 'petal width (cm)']]
    y = df['species']
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Escalar características
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar modelo
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train_scaled, y_train)
    
    # Predicciones
    y_pred = model.predict(X_test_scaled)
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Mostrar métricas
    st.subheader("Métricas del Modelo")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.4f}")
    with col2:
        st.metric("Precision", f"{precision:.4f}")
    with col3:
        st.metric("Recall", f"{recall:.4f}")
    with col4:
        st.metric("F1-Score", f"{f1:.4f}")
    
    # Matriz de confusión
    st.subheader("Matriz de Confusión")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm,
                      text_auto=True,
                      aspect="auto",
                      labels=dict(x="Predicción", y="Real", color="Cantidad"),
                      x=['Setosa', 'Versicolor', 'Virginica'],
                      y=['Setosa', 'Versicolor', 'Virginica'],
                      title="Matriz de Confusión")
    st.plotly_chart(fig_cm, use_container_width=True)
    
    # Reporte de clasificación
    st.subheader("Reporte de Clasificación")
    report = classification_report(y_test, y_pred, 
                                 target_names=['Setosa', 'Versicolor', 'Virginica'],
                                 output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)
    
    # Importancia de características
    st.subheader("Importancia de Características")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    fig_imp = px.bar(feature_importance, 
                     x='importance', 
                     y='feature',
                     orientation='h',
                     title="Importancia de Características")
    st.plotly_chart(fig_imp, use_container_width=True)

# Página 3: Realizar Predicciones
else:
    st.header("🔮 Realizar Predicciones")
    
    # Entrenar modelo final para predicciones
    X = df[['sepal length (cm)', 'sepal width (cm)', 
            'petal length (cm)', 'petal width (cm)']]
    y = df['species']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    # Panel de entrada de usuario
    st.subheader("Ingresa las Medidas de la Flor")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.number_input("Longitud del sépalo (cm):", 
                                     min_value=0.0, max_value=10.0, 
                                     value=5.0, step=0.1)
        sepal_width = st.number_input("Ancho del sépalo (cm):", 
                                    min_value=0.0, max_value=10.0, 
                                    value=3.0, step=0.1)
    
    with col2:
        petal_length = st.number_input("Longitud del pétalo (cm):", 
                                     min_value=0.0, max_value=10.0, 
                                     value=1.5, step=0.1)
        petal_width = st.number_input("Ancho del pétalo (cm):", 
                                    min_value=0.0, max_value=10.0, 
                                    value=0.2, step=0.1)
    
    # Realizar predicción
    if st.button("Predecir Especie"):
        # Preparar datos de entrada
        input_data = np.array([[sepal_length, sepal_width, 
                              petal_length, petal_width]])
        input_scaled = scaler.transform(input_data)
        
        # Predecir
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        
        # Mapear predicción a nombre de especie
        species_map = {0: 'Iris setosa', 1: 'Iris versicolor', 2: 'Iris virginica'}
        predicted_species = species_map[prediction]
        
        # Mostrar resultados
        st.success(f"**Especie predicha:** {predicted_species}")
        
        # Mostrar probabilidades
        st.subheader("Probabilidades por Especie")
        prob_df = pd.DataFrame({
            'Especie': ['Iris setosa', 'Iris versicolor', 'Iris virginica'],
            'Probabilidad': probabilities
        })
        
        fig_prob = px.bar(prob_df, x='Especie', y='Probabilidad',
                         color='Especie',
                         title="Probabilidades de Predicción")
        st.plotly_chart(fig_prob, use_container_width=True)
        
        # Visualización 3D
        st.subheader("Visualización 3D - Nueva Muestra en el Dataset")
        
        # Crear scatter plot 3D
        fig_3d = px.scatter_3d(df, 
                              x='sepal length (cm)', 
                              y='petal length (cm)', 
                              z='petal width (cm)',
                              color='species_name',
                              title="Distribución de Especies con Nueva Muestra")
        
        # Agregar nueva muestra
        fig_3d.add_trace(go.Scatter3d(
            x=[sepal_length],
            y=[petal_length],
            z=[petal_width],
            mode='markers',
            marker=dict(size=10, color='red', symbol='diamond'),
            name='Nueva Muestra'
        ))
        
        st.plotly_chart(fig_3d, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("**Proyecto de Clasificación de Especies de Iris** - Data Mining")