# Reporte de Análisis Multivariante — Caso de Estudio `Sentiment`

Contraste estadístico entre el análisis exploratorio original ([Presentacion de Datos.pdf](./Presentacion%20de%20Datos.pdf)) y un análisis multivariante actualizado sobre [Study Case Sentiment1.xlsx - Raw Data.csv](./Study%20Case%20Sentiment1.xlsx%20-%20Raw%20Data.csv) (`n = 10,466` registros, `555` agentes únicos, `25` días del `2021-03-01` al `2021-03-25`).

Script reproducible: [analisis_multivariante.py](./analisis_multivariante.py)

---

## 1. Diccionario de Variables (KPIs)

| Variable | Significado | Rol en el análisis |
| :--- | :--- | :--- |
| `Agent Name` | Nombre del agente | Identificador legible |
| `CCMS` | Número de empleado (Employee Number) | Agrupación por agente / efectos fijos |
| `Date` | Fecha del registro | Serie temporal (25 días) |
| `Tenure` | Antigüedad (`0-30`, `31-60`, `61-90`, `90+`) | Variable categórica ordinal |
| `ANC%` | Sales (porcentaje de ventas) | Predictor operativo |
| `WO` | Work Order (órdenes de trabajo) | Predictor operativo |
| `Sentiment` | **KPI principal** (escala `-100%` a `+100%`) | **Variable objetivo** |
| `SC% Trial` | Solution Center | Predictor operativo |
| `Hold` | Time in hold (segundos) | Predictor operativo |
| `Calls` | Número de llamadas (`# of Calls`) | Predictor operativo |
| `AHT` | Average Handle Time (segundos) | Predictor operativo |
| `Transf%` | Transfers (porcentaje de transferencias) | Predictor operativo |
| `EPL` / `SCORE` | English Proficiency Level / EPL Score | Presentes en la presentación original, **no incluidos** en `Raw Data.csv` |

---

## 2. Veredicto Ejecutivo: ¿Qué tan cerca o lejos quedó la conclusión original?

**En la conclusión macro estuviste cerca, pero la metodología original ocultó relaciones reales e importantes.**

- **Dónde acertaste:**
  1. A **nivel diario**, las métricas operativas disponibles explican muy poco del `Sentiment` ($R^2 = 4.83\%$).
  2. Tus **recomendaciones finales** dieron en el blanco: faltan variables clave de negocio (resolución en primer contacto y reincidencia de llamadas del cliente) y existe un problema severo de datos faltantes en `Sentiment` (**48.65%** en días trabajados) y `WO` (**22.51%**).
- **Dónde la metodología original ocultó la señal:**
  1. **Imputación del target (`Sentiment`) con la media:** al faltar en el `62.56%` del archivo total, rellenarlo con la media (`21.68%`) destruyó la varianza y sesgó correlaciones y modelos.
  2. **No filtrar días sin llamadas:** el `48.72%` de las filas (`Calls`, `Hold`, `AHT` vacíos) corresponden a días no trabajados; al incluirlos se infló artificialmente el porcentaje de nulos en variables que en días trabajados tienen `0%` de faltantes.
  3. **Corte binario en `> 0.5` sobre escala `-100..100`:** dejó el `69.86%` de los registros válidos en clase `1`, provocando que Regresión Logística, Random Forest y Decision Tree colapsaran prediciendo casi todo como `1`.
  4. **Analizar solo a nivel diario con umbral `> ±50%`:** el `Sentiment` diario tiene alto ruido muestral (valores extremos `100%`, `-100%`, `0%`, `33.3%` por pocas encuestas diarias). Al **agregar a nivel agente (`CCMS`)**, el poder explicativo sube de `4.83%` a **`23.65%`**.

---

## 3. Tabla Comparativa Directa

| Dimensión | Conclusión Original | Análisis Multivariante Actual |
| :--- | :--- | :--- |
| **Poder explicativo diario** | Muy bajo; modelos de clasificación fallan | **Confirmado** ($R^2 = 4.83\%$), aunque el colapso de clasificadores se debió al corte `> 0.5` y a imputar `Sentiment` |
| **Impacto de variables operativas** | "Ninguna afecta fuertemente (`< 50%`)" | **Matizado:** a nivel agente, **`SC% Trial` ($r = +0.4365$)** y **`AHT` ($\rho = +0.2602$)** explican **`23.65%`** del `Sentiment` |
| **Efecto de antigüedad (`Tenure`)** | No destacado como hallazgo | **Significativo** ($p = 1.49 \times 10^{-22}$): cae en `31-60` (`11.47`) y sube en `90+` (`29.23`); gran parte se explica por dominio de `SC% Trial` y `AHT` |
| **Factor dominante** | No evaluado por agente | **Identidad del agente (`CCMS`)**: explica **`31.15%`** de la varianza total |
| **Datos faltantes** | ~35%+ nulos en 6 de 7 variables | En días trabajados (`n = 5,367`), `Hold/Calls/AHT/Transf%` tienen **0%** nulos; `Sentiment` tiene **48.65%** y `WO` **22.51%** |
| **Nuevas variables recomendadas** | Resolución del problema y rellamadas | **Vigente:** entre `69%` y `76%` de la varianza sigue fuera de estas métricas operativas |

---

## 4. Resultados Estadísticos Detallados

### 4.1 Correlaciones Bivariadas con `Sentiment` (Nivel Diario, sin imputar target)

| Variable | `n` | Pearson `r` | Pearson `p` | Spearman `ρ` | Spearman `p` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SC% Trial` | 2,782 | **+0.1669** | `7.78e-19` | **+0.1833** | `1.86e-22` |
| `AHT` | 2,756 | **+0.0998** | `1.54e-07` | **+0.2010** | `1.61e-26` |
| `Transf%` | 3,918 | +0.0607 | `1.45e-04` | +0.0906 | `1.35e-08` |
| `Calls` | 2,756 | -0.0626 | `1.01e-03` | -0.0748 | `8.44e-05` |
| `Hold` | 2,756 | +0.0244 | `2.00e-01` | +0.0781 | `4.08e-05` |
| `ANC%` | 2,803 | +0.0212 | `2.61e-01` | +0.0327 | `8.34e-02` |
| `WO` | 2,370 | -0.0041 | `8.42e-01` | -0.0072 | `7.28e-01` |

### 4.2 Diferencias por `Tenure` (Kruskal-Wallis $H = 104.74, p = 1.49 \times 10^{-22}$)

| `Tenure` | `n` | Media `Sentiment` | Mediana | Desv. Est. |
| :--- | ---: | ---: | ---: | ---: |
| `0-30` | 741 | 16.21 | 24.1 | 55.76 |
| `31-60` | 767 | **11.47** | 16.7 | 47.73 |
| `61-90` | 774 | 21.08 | 23.8 | 42.18 |
| `90+` | 1,636 | **29.23** | 33.3 | 45.78 |

### 4.3 Regresión Lineal Múltiple Diaria (Casos completos, `n = 2,210`, SE agrupados por `CCMS`)

- **$R^2 = 0.0483$** | **$R^2_{\text{adj}} = 0.0440$** | **$F\text{-}p = 6.35 \times 10^{-12}$**
- **Multicolinealidad (VIF):** todas las variables numéricas entre `1.016` y `1.572` (sin colinealidad problemática).

| Variable | Coeficiente | $\beta_{\text{std}}$ | SE (cluster) | `t` | `p-value` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `const` | -10.3701 | — | 9.3578 | -1.108 | `2.678e-01` |
| `SC% Trial` | **+0.2745** | **+0.1156** | 0.0650 | 4.223 | **`2.413e-05`** |
| `AHT` | **+0.0228** | **+0.1304** | 0.0058 | 3.909 | **`9.255e-05`** |
| `Transf%` | **+0.2745** | **+0.0703** | 0.1064 | 2.580 | **`9.870e-03`** |
| `Tenure_31-60` | **-10.3771** | **-0.0915** | 4.8104 | -2.157 | **`3.099e-02`** |
| `Tenure_61-90` | -6.4945 | -0.0602 | 4.4441 | -1.461 | `1.439e-01` |
| `Tenure_90+` | +0.1462 | +0.0016 | 4.2929 | 0.034 | `9.728e-01` |
| `WO` | -0.0273 | -0.0188 | 0.0342 | -0.800 | `4.239e-01` |
| `ANC%` | -0.0604 | -0.0061 | 0.2010 | -0.301 | `7.636e-01` |
| `Hold` | +0.0072 | +0.0064 | 0.0282 | 0.255 | `7.984e-01` |
| `Calls` | +0.0160 | +0.0041 | 0.1190 | 0.135 | `8.928e-01` |

> **Lectura clave:** Al controlar por `SC% Trial` y `AHT`, `Tenure 90+` deja de ser significativa frente a `0-30` (`p = 0.973`), lo que indica que la ventaja de los agentes veteranos proviene en gran medida de su mayor uso del Solution Center (`SC% Trial`) y un manejo más pausado de las llamadas (`AHT`).

### 4.4 Modelos No Lineales y Componentes Principales (Nivel Diario)

- **Random Forest Regressor (`GroupKFold` 5-fold por `CCMS`):** $R^2 = 0.0333 \pm 0.0283$. Top importancia por permutación: `SC% Trial` (`0.1479`), `AHT` (`0.1360`), `Transf%` (`0.0712`).
- **PCA:** `PC1` (`25.77%` de varianza explicada) captura el eje *profundidad vs. volumen* (`AHT` $+0.631$, `Calls` $-0.599$, `SC% Trial` $+0.305$) y correlaciona positivamente con `Sentiment` ($r = +0.1344$).

### 4.5 Análisis Agregado a Nivel Agente (Promedio de 25 días, `n = 284` agentes con $\ge 5$ días)

Al eliminar el ruido diario de las encuestas, la relación estructural emerge con claridad:

- **OLS Nivel Agente:** **$R^2 = 0.2365$** | **$R^2_{\text{adj}} = 0.2171$** | **$F\text{-}p = 8.53 \times 10^{-11}$**
- **Random Forest CV (nivel agente):** $R^2 = 0.1761 \pm 0.1009$
- **Efecto fijo de identidad del agente (`CCMS`):** **$R^2 = 0.3115$** (mientras que la variación intra-agente día a día tiene $R^2_{\text{within}} = 0.0064$).

| Variable | Pearson `r` (agente) | `p` Pearson | Spearman `ρ` (agente) | Coef. OLS (agente) | `p` OLS (agente) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SC% Trial` | **+0.4365** | `1.21e-14` | **+0.3926** | **+0.6337** | **`6.112e-11`** |
| `AHT` | **+0.2403** | `4.29e-05` | **+0.2602** | **+0.0195** | **`1.182e-02`** |
| `Calls` | -0.1239 | `3.68e-02` | -0.0499 | +0.0113 | `9.579e-01` |
| `ANC%` | +0.1057 | `7.52e-02` | +0.1520 | +0.3914 | `4.135e-01` |
| `Transf%` | +0.0261 | `6.61e-01` | +0.0912 | +0.2944 | `1.663e-01` |
| `WO` | -0.0065 | `9.13e-01` | -0.0255 | -0.0492 | `5.501e-01` |
| `Hold` | +0.0014 | `9.81e-01` | +0.1190 | +0.0008 | `9.863e-01` |

---

## 5. Conclusiones y Recomendaciones Accionables

1. **Impulsar la adopción del Solution Center (`SC% Trial`):** es la palanca operativa con mayor retorno comprobado sobre el `Sentiment` ($r = +0.44$ a nivel agente).
2. **No presionar el `AHT` a la baja de forma ciega:** las llamadas más largas correlacionan con *mejor* `Sentiment`; recortar `AHT` sin cuidar la resolución puede empeorar la percepción del cliente.
3. **Intervenir el segmento `31-60` días de `Tenure`:** presenta el valle más bajo de `Sentiment` (`11.47` vs. `29.23` en `90+`), probablemente por pérdida de acompañamiento tras el onboarding inicial.
4. **Completar el dataset con variables de resultado y perfil:** incorporar resolución en primer contacto (FCR), rellamadas del mismo cliente y cruzar `EPL` / `SCORE` para explicar el ~69–76% de varianza restante.

---

## 6. Reproducibilidad

Para volver a ejecutar todo el análisis desde la raíz del proyecto:

```bash
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/sentiment_callcenter/analisis_multivariante.py
```
