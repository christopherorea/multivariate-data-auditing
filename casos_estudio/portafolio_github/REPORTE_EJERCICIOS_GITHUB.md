# Reporte de Ejercicios Multivariantes — Portafolio GitHub (Versión Pública Anonimizada)

Aplicación práctica de [METODOLOGIA_ANALISIS_MULTIVARIANTE.md](../../METODOLOGIA_ANALISIS_MULTIVARIANTE.md) sobre **`86` repositorios de GitHub** (`37` públicos y `49` privados anonimizados) y auditoría técnica de 4 proyectos de ciencia de datos.

Script reproducible de los Ejercicios 1–3: [ejercicios_github_multivariante.py](./ejercicios_github_multivariante.py)

---

## Ejercicio 1: Arquetipos de Proyectos, Chi-Cuadrado y Predicción de `has_pages`

### 1A. Chi-cuadrado sobre conteos reales
- **Grupo de lenguaje vs `has_pages`:** $\chi^2 = 21.056, \text{dof} = 2, p = 2.68 \times 10^{-5}$.
  - `Web/Frontend`: `17` con Pages / `23` sin Pages (`42.5%`).
  - `Python/DS`: `1` con Pages (`prueba_novela_grafica`) / `36` sin Pages (`2.7%`).
  - `Otros`: `0` / `9`.
- **Grupo de lenguaje vs Visibilidad:** $\chi^2 = 7.380, \text{dof} = 2, p = 0.025$.
  - `Python/DS` es mayormente privado (`27` privados vs `10` públicos); `Web/Frontend` es mayormente público (`21` públicos vs `19` privados).

### 1B. PCA + K-Means (`k = 5`, `silhouette = 0.316`)
- **PC1–PC4** explican **`74.50%`** de la varianza (`PC1 = 27.34%`, `PC2 = 22.18%`).
  - `PC1` separa **proyectos web públicos con Pages** (`is_public` $+0.56$, `has_pages` $+0.50$) de **servicios privados con Docker** (`has_docker` $-0.39$).
  - `PC2` captura **nivel de documentación y archivos** (`readme_len` $+0.57$, `n_top_files` $+0.43$, `n_topics` $+0.39$) frente a repos antiguos sin README (`age_days` $-0.50$).
- **Arquetipos principales:**
  - `Cluster 1` (`n = 18`): `100%` público, `94%` con GitHub Pages, `17/18` Web/Frontend.
  - `Cluster 0` (`n = 17`): `0%` público, `0%` Pages, `15/17` Python/DS privados.
  - `Cluster 2` (`n = 20`): repos recientes (`~2024.65`), `80%` privados, mezcla Python/DS y Web.

### 1C. Regresión Logística Multivariante para predecir `has_pages` (en los `37` repos públicos)
- **ROC-AUC (CV 5-fold):** **`0.783 ± 0.113`**
- **Coeficientes estandarizados (log-odds):**
  - `lang_group_Web/Frontend`: **`+1.589`** (predictor dominante)
  - `has_user_desc`: **`+0.431`**
  - `readme_len`: **`+0.199`**
  - `age_days`: `-0.256`

---

## Ejercicio 2: Evolución Temporal del Stack y Documentación (2018–2026)

| Etapa | `Otros` | `Python/DS` | `Web/Frontend` | `readme_len` promedio | `has_readme` | `has_pages` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Inicial (2018–2021)** | 6 | 8 | 15 | 306.97 chars | 66% | 34% |
| **2. Intermedia (2022–2023)** | 2 | 15 | 15 | 448.31 chars | 47% | 6% |
| **3. Reciente (2024–2026)** | 1 | 14 | 10 | **856.88** chars | 48% | 24% |

- Aunque el promedio de `readme_len` casi se triplicó en la etapa reciente (`857` chars vs `307`), la mitad de los repos recientes privados no tiene README (`has_readme = 48%`), por lo que Kruskal-Wallis no muestra diferencia significativa en la mediana ($H = 0.979, p = 0.613$).

---

## Ejercicio 3: NLP Multivariante (`TF-IDF + SVD + K-Means`)

Con `10` componentes SVD (`29.81%` varianza) y `k = 4` sobre los textos de los 86 repositorios, el clustering separó automáticamente 4 familias temáticas:
- **Cluster 0 (`n = 57`):** proyectos generales de Python, IA, MCP y datos (`[privado-mcp-finanzas]`, `[privado-ai-harness]`, `[privado-nlp-blog]`).
- **Cluster 1 (`n = 9`):** prácticas y apps en **React** (`React-redux`, `React-hooks`, `TeleportHQ-Project`).
- **Cluster 2 (`n = 12`):** proyectos documentados en **inglés** (`mycv`, `harmony-app`, `[privado-graph-nlp]`).
- **Cluster 3 (`n = 8`):** ecosistema completo de **plataforma de noticias automatizada** (`[privado-news-categorizer]`, `[privado-news-pipeline]`, `[privado-news-webhook]`).

---

## Ejercicio 4: Auditoría de 4 Proyectos de Ciencia de Datos

| Proyecto | Qué hace | Aciertos | Hallazgos / Mejoras según la Metodología |
| :--- | :--- | :--- | :--- |
| **`[privado-nlp-blog]`** (`main.ipynb`) | Limpieza HTML, `Doc2Vec(50D)`, `KMeans(k=5)` y t-SNE | Buen pipeline NLP end-to-end y filtrado de textos cortos (`> 400` chars) | 1) Usa `embeddings_2d` sin definirlo en orden en el notebook. 2) Elige `k=5` sin `silhouette`/codo ni palabras clave por cluster. |
| **`Cambios-Medibles`** (`México-covid.ipynb`) | Regresión lineal múltiple sobre IGAE (INEGI) | Uso de fuentes oficiales reales (INEGI/IMSS) y visualización clara | 1) **Identidad contable:** predice `Total ~ primario + secundario + terciario` ($R^2 \approx 1$ artificial). 2) `train_test_split` aleatorio sobre series de tiempo mensuales. |
| **`wizeline-challenge`** (`main.py`) | Inferencia con `model.pkl` y normalización Min-Max | Código limpio, desacoplado y con buenos comentarios MLOps | El `MinMaxScaler` se calcula manualmente re-leyendo `training_data.csv` en inferencia en lugar de ir empaquetado en un `Pipeline`. |
| **`[privado-gaming-etl]`** (`summarize.py`) | ETL de compras (`2021–2026`) y resumen mensual/anual | Regex robusto para montos y limpieza de CSVs | Corregido el orden de detección de columnas y separadas adquisiciones en `$0` vs pagadas en el caso de estudio Medallion. |

---

## Ejercicio 5 (Robusto): Radiografía Real de Ingeniería (`1,432` Commits, Tamaño, Lenguajes y CI/Docker)

Enriqueciendo los 86 repositorios con métricas reales de la API de GitHub ([enriquecer_metricas.py](./enriquecer_metricas.py) + [analisis_robusto_github.py](./analisis_robusto_github.py)):

### 5A. El contraste Público vs. Privado (dónde vive el trabajo pesado)
| Métrica | Públicos (`n = 37`) | Privados (`n = 49`) | `p-value` (Mann-Whitney / Chi²) |
| :--- | ---: | ---: | ---: |
| **Commits (mediana / media)** | `4.0` / `9.9` | **`13.0` / `21.8`** | **`7.34e-04`** |
| **Vida activa (`active_span_days` med.)** | `0.0` días | **`73.0` días** | **`2.10e-03`** |
| **Uso de Docker** | `0.0%` | **`34.7%`** | **`1.94e-04`** |
| **Manifest de dependencias** | `27.0%` | **`67.3%`** | **`4.93e-04`** |

> **Lectura clave:** los repos públicos son principalmente demos y showcases rápidos (`gamedeck-app`, `mycv`, `Latam-IA-MCP-client`); **los sistemas pesados de producción (hasta `173` commits por repo) están en privado.**

### 5B. Evolución de Madurez de Ingeniería (`2018–2026`)
- **Commits por repo (mediana):** `3.0` (`2018–21`) → **`14.5`** (`2022–23`) → `7.0` (`2024–26`, Kruskal-Wallis $p = 2.17 \times 10^{-4}$).
- **Lenguajes por repo (media):** `1.72` → **`2.72`** → `2.08` ($p = 3.35 \times 10^{-3}$).
- **CI/CD (`.github/`):** `3%` (`2018–21`) → `6%` (`2022–23`) → **`28%` (`2024–26`)**.
- **OLS `log1p(commit_count)` (`R² = 44.17%`, `Adj R² = 36.73%`, $F\text{-}p = 3.20 \times 10^{-8}$):** impulsado por `active_span_days` ($p = 5.21 \times 10^{-3}$) y la etapa `2022–2023` ($p = 0.0237$).

### 5C. Los 5 Arquetipos Reales de Ingeniería (`PCA` + `K-Means`, `k = 5`, `silhouette = 0.297`)
1. **Cluster 0 (`n = 12`) — Demos Web en Pages:** `100%` públicos, `100%` Pages, mediana `3` commits (*gamedeck-app*, *pokedex*, *Ruleta*).
2. **Cluster 1 (`n = 19`) — Sistemas Principales / Pesados:** mediana **`19` commits**, **`4,434 KB`**, `74%` privados (*harmony-app*, `[privado-news-platform]`, `[privado-monorepo]`).
3. **Cluster 2 (`n = 10`) — Proyectos con CI/CD:** mediana `16` commits, `1,538 KB`, `50%` Pages (*Latam-IA-MCP-client*, *TeleportHQ-Project*, `[privado-ontology-ml]`).
4. **Cluster 3 (`n = 28`) — PoCs / Pruebas Rápidas:** mediana `2.5` commits, `27 KB` (`[privado-rag-poc]`, `[privado-sdg-poc]`).
5. **Cluster 4 (`n = 17`) — Microservicios Privados Dockerizados:** **`100%` privados**, **`100%` Docker**, mediana `13` commits (`[privado-news-categorizer]`, `[privado-nlp-service]`, `[privado-marketing-api]`).

---

## Reproducibilidad

```bash
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/portafolio_github/ejercicios_github_multivariante.py
uv run python casos_estudio/portafolio_github/enriquecer_metricas.py
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/portafolio_github/analisis_robusto_github.py
```
