 **Explicación básica de las 4 Gráficas generadas por el código**



El código genera una figura con 4 subgráficos para comparar visualmente el rendimiento de los modelos optimizados de XGBoost, LightGBM y CatBoost en el conjunto de datos de prueba, los resultados son de un dataset sintético (clasificación binaria con clases 0 y 1), por lo que las métricas son altas (cercanas al 100% de exactitud),sin embargo si se usan datos reales podrían variar.



**Gráfico Superior Izquierdo: Contraste de Exactitud**

&nbsp;   Compara la exactitud de cada modelo en el conjunto de datos de prueba (20% de los datos). La exactitud es la proporción de predicciones correctas (verdaderos positivos + verdaderos negativos) sobre el total de muestras.

&nbsp;     **- Por qué es útil**: Muestra cuán bien generalizan los modelos a datos no vistos durante el entrenamiento.



**Gráfico Superior Derecho: Validación Cruzada** 

&nbsp;  Muestra el puntaje promedio de validación cruzada en el conjunto de entrenamiento (80% de los datos) 

&nbsp;  **- Por qué es útil:** La validación cruzada es más robusta que una sola división de datos, ya que evalúa el modelo en múltiples subconjuntos.



**Gráfico Inferior Izquierdo:Top 10 Atributos (XGBoost)** 

&nbsp;   Muestra la importancia relativa de las top 10 características según el modelo XGBoost optimizado. 

&nbsp;  **- Por qué es útil:** Ayuda a entender qué variables influyen más en las predicciones, útil para selección de features o interpretación del modelo.



**Gráfico Inferior Derecho: Matriz de Confusión - CatBoost**   

&nbsp;La matriz de confusión da el mejor modelo en este caso, CatBoost, seleccionado por tener la mayor exactitud   

&nbsp;  - **Por qué es útil:** Revela tipos de errores específicos, lo que es clave para problemas donde un error es peor que otro, ejemplo en medicina, falsos negativos podrían ser críticos. 





