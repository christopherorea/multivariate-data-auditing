# Reporte de Auditoría y Análisis NLP — `Blog-Analysis` (Medium)

Re-análisis reproducible de [../Blog-Analysis](../../../Blog-Analysis/main.ipynb) sobre los **`159` archivos HTML** en `../Blog-Analysis/data/posts/` (`2023–2026`).

Script reproducible: [analisis_multivariante.py](./analisis_multivariante.py)

---

## 1. Inventario Real

- **Total de archivos HTML:** `159` (mediana `598` palabras, máximo `2,927`).
- **Artículos sustantivos (`>= 100` palabras):** **`97`** (los `62` restantes son respuestas/comentarios cortos).
- **Evolución anual (`97` artículos):**
  - `2023`: `1` (`1,838` palabras)
  - `2024`: `41` (`958` palabras med., `48.8%` en español)
  - `2025`: `50` (`801` palabras med., `62.0%` en español)
  - `2026`: `5` (`1,288` palabras med., `60.0%` en español)

---

## 2. Mejoras frente al Notebook Original (`main.ipynb`)

1. **Reproducibilidad 100%:** en el notebook original faltaba la definición de `embeddings_2d` antes de graficar t-SNE; aquí el pipeline corre de principio a fin.
2. **Selección objetiva de `k` por *silhouette*:** en vez de fijar `k = 5` (`silhouette = 0.1700`), el óptimo es **`k = 3`** (`silhouette = 0.2699`) con `TF-IDF + SVD (15D, 38.76% varianza)`.
3. **Extracción de palabras clave por cluster:**
   - **Tema 0 (`n = 42`):** IA, LLMs y Datos en **inglés** (`ai`, `data`, `model`, `llms`, `models`).
   - **Tema 1 (`n = 52`):** los mismos ejes temáticos (IA generativa, Knowledge Graphs, seguridad en LLMs) en **español** (`ia`, `información`, `datos`, `modelo`).
   - **Tema 2 (`n = 3`):** tu línea más reciente sobre **MCP / Agentes / Zero Trust** (`mcp`, `latam`, `client`, `universal`).

> **Conclusión clave:** la separación principal de tus artículos en Medium no es por categorías aisladas, sino **bilingüe (ES vs EN) sobre un mismo núcleo de IA generativa, LLMs y Knowledge Graphs**, más un sub-nicho emergente de **MCP y agentes**.

---

## 3. Subcategorías Temáticas Dentro de Cada Idioma (`k = 6` en ES, `k = 6` en EN)

Al separar primero por idioma (`ES = 54`, `EN = 43`), `TF-IDF + SVD + K-Means` descubre **6 subtemas reales** de tu escritura:

| Subcategoría temática | Artículos | Palabras clave | Ejemplos representativos |
| :--- | :---: | :--- | :--- |
| **1. LLMs, Seguridad, Sesgos y Crítica a Benchmarks** | `22 ES` + `27 EN` | `llm`, `security`, `chatgpt`, `benchmarks`, `biases` | *10 Riesgos de seguridad al usar LLM*, *Las Big Tech Mienten Sobre los Benchmarks*, *Should I use or not LLMs in my business?* |
| **2. Negocio, Emprendimiento, Sociedad y Mercado** | `18 ES` | `mercado`, `usuarios`, `trabajo`, `diversidad` | *Cómo la teoría de decisión me hizo un mejor emprendedor*, *Lo que Aprendí Después de Un Año de Construir mi Agencia Consultora de IA*, *Xook-AI* |
| **3. Proyectos Personales, Premios e Impacto** | `3 ES` + `8 EN` | `japón`, `premio`, `blockchain`, `depression`, `story` | *El cómo creé un modelo de Embeddings que ganó un premio en Japón*, *De Víctima a Master: Blockchain*, *Fruitful Life* |
| **4. Knowledge Graphs, Neo4j, RAG y Embeddings** | `4 ES` + `4 EN` | `knowledge graphs`, `neo4j`, `embeddings`, `rag` | *Embeddings + Knowledge Graphs*, *How I created a Neo4j Search Engine with Generative AI*, *The Power of Graphs in Data Science & AI* |
| **5. Crítica de Productos / Modelos y Psicología IA** | `5 ES` + `2 EN` | `grok`, `psicosis`, `rabbit r1`, `humane`, `pi` | *Cómo/Por qué Grok ya NO será el LLM definitivo*, *Psicosis e IA*, *Why Did the Rabbit R1 and Humane AI Pin Fail?* |
| **6. Agentes, MCP, Zero Trust y Costo de Tokens** | `2 ES` + `2 EN` | `mcp`, `zero trust`, `latam`, `usage cost`, `tokens` | *Construyendo un LLM Zero Trust Framework*, *Cliente MCP Open-Source*, *Teach "AI usage cost" using Game of Thrones* |

---

## 4. Análisis Multivariante Real (Estructura y Estilo de Escritura, `n = 97`)

*(Nota: el export de Medium no incluye vistas ni *claps* recibidos por tus artículos, por lo que el análisis multivariante se enfoca en las variables estructurales extraídas de cada HTML: extensión, subtítulos, enlaces, imágenes, código, listas, idioma, año y tipo de título).*

- **Simetría bilingüe (`ES` vs `EN`):** Mann-Whitney no muestra diferencias significativas en ninguna de las 6 métricas ($p > 0.21$ en todas; mediana `951` vs `897` palabras, `6` subtítulos, `7` imágenes).
- **PCA de Estilo (`PC1 + PC2 = 68.78%` varianza):**
  - `PC1` (`45.88%`): profundidad editorial (`word_count` $+0.537$, `n_headings` $+0.476$, `n_img` $+0.459$).
  - `PC2` (`22.90%`): **Tutorial técnico con código y listas** (`n_code` $+0.722$, `n_lists` $+0.462$) vs **ensayo visual** (`n_img` $-0.404$).
- **OLS Multivariante `log(word_count)` ($R^2 = 71.95\%$, $R^2_{\text{adj}} = 69.74\%$, $F\text{-}p = 6.29 \times 10^{-10}$):**
  - **`is_q` (título con pregunta):** **`+0.238`** ($p = 0.0157$) → los artículos titulados como pregunta son **`~27%` más largos**.
  - **`year_c`:** **`-0.141`** ($p = 0.0169$) → con los años te volviste **`~13%` más conciso** por artículo.
  - **`n_img`** (`+0.098`, $p = 1.18 \times 10^{-8}$), **`log(1 + n_links)`** (`+0.194`, $p = 8.57 \times 10^{-4}$) y **`n_headings`** (`+0.034`, $p = 0.0251$) explican juntos casi el `72%` de la extensión.

---

## 5. Reproducibilidad

```bash
uv run --with scikit-learn --with scipy python casos_estudio/blog_analysis/analisis_multivariante.py
```
