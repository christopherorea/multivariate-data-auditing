# Metodología de Análisis Multivariante

Guía práctica y estándar de trabajo para pasar de datos crudos a conclusiones estadísticas defendibles, evitando los errores más comunes de limpieza, granularidad, confusores y selección de pruebas.

---

## Fase 0: Definición del Problema y Reglas de Limpieza

Antes de graficar o modelar:

1. **Definir la unidad de análisis:** identificar qué representa cada fila (ej. `agente × día`, `juego × plataforma`, `cliente × mes`) y qué columna actúa como identificador de entidad (`CCMS`, `game`, `user_id`).
2. **Entender escala y significado de cada variable:**
   - Verificar rangos reales (`.describe()`): ¿es `0–1`, `0–100` o `-100 a +100`?
   - Distinguir métricas continuas, conteos enteros y categorías.
3. **Reglas estrictas sobre datos faltantes (`NaN`):**
   - **Nunca imputar la variable objetivo ($Y$):** filtrar y trabajar únicamente con las filas donde $Y$ sí fue observada.
   - **Separar inactividad de error de captura:** si un registro está vacío porque no hubo actividad (ej. día sin llamadas), filtrarlo antes de calcular porcentajes de nulos o entrenar modelos.
   - Si se imputan predictores ($X$), evitar rellenar con la media cuando el porcentaje de nulos supera ~20–30% sin evaluar si la ausencia misma es informativa.

---

## Fase 1: Granularidad Dual (Detalle vs. Agregación)

1. **Explorar primero al nivel más granular disponible:** conserva toda la información y permite detectar anomalías, estacionalidad y casos extremos para formular hipótesis.
2. **Evaluar si el nivel granular sufre de ruido muestral:**
   - Si cada fila depende de pocas observaciones (ej. 1–3 encuestas diarias por agente), la varianza diaria puede ocultar relaciones reales.
   - **Acción:** agregar por entidad (`groupby(id).mean()`) imponiendo un mínimo de observaciones (ej. `>= 5` días) y comparar la señal antes y después de agregar.
3. **Separar variación *entre* entidades vs. *dentro* de la misma entidad:**
   - Calcular cuánto explica la identidad del individuo (`CCMS` / `game`) por sí sola vs. sus cambios día a día (efectos fijos / *within-entity*).

---

## Fase 2: Exploración Multivariante y Generación de Hipótesis

Para explorar variables con distintos rangos (segundos, porcentajes, conteos, puntajes):

1. **Correlaciones duales:** usar **Pearson** (relación lineal) junto con **Spearman** (relación monótona, robusta a *outliers* y no linealidades), siempre reportando su `p-value`.
2. **Estandarización de escalas:** antes de comparar pesos o reducir dimensionalidad, llevar los predictores a media `0` y desviación `1` (`StandardScaler` o coeficientes $\beta_{\text{std}}$).
3. **Análisis de Componentes Principales (PCA):** útil para descubrir ejes latentes cuando varias métricas operativas se mueven juntas (ej. *profundidad de atención vs. volumen*).
4. **Identificar confusores potenciales:** anotar variables de contexto que puedan sesgar comparaciones simples (ej. año de lanzamiento, antigüedad/`Tenure`, género, tamaño de catálogo).

---

## Fase 3: Modelado Multivariante y Control de Confusores

Cuando la pregunta es *"¿qué variables impactan realmente sobre $Y$?"*:

1. **Regresión Multivariante (OLS / Logística según $Y$):**
   - Incluir simultáneamente los predictores de interés y los confusores (año, categoría, antigüedad).
   - Revisar **multicolinealidad** con **VIF** (idealmente `< 5`).
   - **Si hay múltiples filas por entidad (`CCMS`, `game`):** usar **errores estándar agrupados (cluster)** o **efectos fijos**, nunca asumir independencia total entre filas del mismo individuo.
2. **Modelos no lineales con validación cruzada adecuada:**
   - Usar `RandomForest` / `GradientBoosting` para detectar relaciones no lineales o interacciones.
   - **Regla de CV:** si hay entidades repetidas, usar **`GroupKFold`** por entidad (no `KFold` aleatorio) para evitar fuga de datos (*data leakage*).
   - Medir importancia real con **Permutation Importance** fuera de muestra.
3. **No interpretar $R^2$ bajo como "cero relación":**
   - En datos humanos/comportamentales, un $R^2$ de `5%–25%` con `p < 0.001` puede representar palancas operativas reales, aunque falten variables externas por capturar.

---

## Fase 4: Selección de Pruebas de Hipótesis

Elegir la prueba según **qué se compara** y **el tipo de dato**:

| Qué quieres comparar | Tipo de dato / Diseño | Prueba paramétrica | Alternativa no paramétrica |
| :--- | :--- | :--- | :--- |
| **Frecuencias / proporciones** entre categorías | Conteos enteros (tabla de contingencia) | **Chi-cuadrado** (`chi2_contingency`) | Test exacto de Fisher (`2x2`) |
| **Medias de 2 grupos** independientes | Numérico continuo | **t-test de Welch** (`ttest_ind(..., equal_var=False)`) | **Mann-Whitney U** |
| **Medias de 3+ grupos** independientes | Numérico continuo | **ANOVA** (`f_oneway`) | **Kruskal-Wallis** |
| **Mismo sujeto/elemento** en 2 condiciones (datos pareados) | Numérico continuo | **t-pareado** (`ttest_rel`) | **Wilcoxon** |
| **Mismo sujeto/elemento** en 3+ condiciones (datos pareados) | Numérico continuo | ANOVA de medidas repetidas | **Friedman** |
| **Varianzas / dispersión** entre 2+ grupos | Numérico continuo | **Bartlett** (sensible a normalidad) | **Levene** (recomendada por robustez) |

> **Reglas críticas:**
> - Nunca aplicar `chi2_contingency` sobre promedios.
> - Nunca llamar "prueba de varianza" a `f_oneway` (compara medias).
> - Un `p-value` no es la probabilidad de que $H_0$ sea cierta; mide cuán compatibles son los datos asumiendo que $H_0$ es cierta.

---

## Fase 5: Control de Sesgos y Checklist Final

Antes de redactar conclusiones ejecutivas:

1. **Prueba de refutación (anti-sesgo de confirmación):** formular explícitamente qué resultado refutaría la hipótesis favorita y comprobar si los datos ya la contradicen.
2. **Asociación $\neq$ Causalidad:** si dos variables correlacionan fuertemente (ej. `metascore` y `user_score`), preguntarse si existe una variable oculta común (ej. calidad del juego) antes de afirmar causalidad.
3. **Checklist rápido de cierre:**
   - [ ] ¿Trabajé $Y$ sin imputarla?
   - [ ] ¿Revisé la escala real de $Y$ antes de fijar umbrales?
   - [ ] ¿Probé granularidad fina **y** agregada por entidad?
   - [ ] ¿Controlé confusores y agrupación (`cluster` / `GroupKFold`)?
   - [ ] ¿Cada prueba estadística corresponde al tipo de dato y diseño (pareado vs. independiente, medias vs. varianzas vs. conteos)?
