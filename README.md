# Portafolio GitHub & Casos de Análisis Multivariante

Workspace organizado en Python con **`uv`** que reúne:
1. El inventario, análisis y verificación de GitHub Pages de tus **86 repositorios**.
2. Una **metodología estándar** para análisis multivariante.
3. Tus **casos de estudio históricos** re-auditados con estadística multivariante y auditorías de repositorios de Ciencia de Datos.

---

## Estructura del Repositorio

```text
github-projects/
├── README.md                                  # Índice general y comandos
├── METODOLOGIA_ANALISIS_MULTIVARIANTE.md      # Guía estándar (5 fases + checklist)
├── pyproject.toml                             # Dependencias base gestionadas con uv
│
├── casos_estudio/                             # Casos multivariantes re-auditados
│   ├── portafolio_github/                     # Inventario de los 86 repos + Ejercicios 1–3
│   │   ├── main.py                            # Extracción vía gh CLI, GitHub Pages y CSV
│   │   ├── ejercicios_github_multivariante.py # Chi², PCA, K-Means, Logit, Evolución y NLP
│   │   ├── repos_analysis.csv                 # DataFrame completo (86 repos)
│   │   ├── repos_enriched.json                # Metadatos enriquecidos (caché)
│   │   ├── ai_descriptions.json               # Descripciones generadas por repo
│   │   └── REPORTE_EJERCICIOS_GITHUB.md       # Resultados de los 4 ejercicios
│   │
│   ├── sentiment_callcenter/                  # Caso Sentiment (Abril 2021) + EPL
│   │   ├── Study Case Sentiment1.xlsx - Raw Data.csv
│   │   ├── English_Level_EPL.csv
│   │   ├── Presentacion de Datos.pdf
│   │   ├── analisis_multivariante.py
│   │   └── REPORTE_ANALISIS_MULTIVARIANTE.md
│   │
│   └── metacritic_prensa/                     # Caso Metacritic (2011–2019)
│       ├── Metacritic_Videogames.ipynb
│       ├── metacritic_games.csv
│       ├── analisis_multivariante_metacritic.py
│       └── REPORTE_ANALISIS_MULTIVARIANTE.md
│   │
│   └── gaming_gastos/                         # Caso Gaming (Arquitectura Medallion)
│       ├── README.md
│       ├── bronze/                            # Datos crudos (pedidos, Mis_juegos, achivements, rawg_cache)
│       ├── silver/                            # Catálogos limpios (juegos_estandarizados.csv)
│       ├── scripts/                           # Pipelines ETL (Bronze -> Silver)
│       ├── gold/                              # Scripts de análisis y modelos multivariantes
│       └── reportes/                          # Reportes ejecutivos en Markdown
│   │
│   └── wizeline_challenge/                    # Caso Wizeline Challenge (Regresión 20 features)
│       ├── training_data.csv
│       ├── analisis_multivariante.py
│       └── REPORTE_ANALISIS_MULTIVARIANTE.md
│   │
│   └── cambios_medibles/                      # Caso IGAE México 1993–2023 (Pre/COVID/Post)
│       ├── datos/
│       ├── analisis_multivariante.py
│       ├── analisis_post_pandemia.py
│       └── REPORTE_ANALISIS_MULTIVARIANTE.md
│   │
│   └── blog_analysis/                         # Caso Medium Posts NLP (2023–2026)
│       ├── analisis_multivariante.py
│       └── REPORTE_ANALISIS_MULTIVARIANTE.md
```

> **Repositorios auditados:** viven fuera de este repositorio en la carpeta padre (`../`: `Blog-Analysis`, `Cambios-Medibles`, `gaming-analysis`, `Libro`, `mycv`, `wizeline-challenge`, entre otros). Por defecto los scripts los buscan en `..` (configurable mediante la variable de entorno `AUDIT_ROOT`).

---

## Comandos Rápidos (`uv`)

### 1. Sincronizar entorno base
```bash
uv sync
```

### 2. Actualizar inventario de GitHub y DataFrame (`repos_analysis.csv`)
```bash
# Desde caché local:
uv run casos_estudio/portafolio_github/main.py --from-cache

# Consultando la API de GitHub (requiere `gh auth login`):
uv run casos_estudio/portafolio_github/main.py
```

### 3. Ejecutar ejercicios multivariantes sobre el portafolio de GitHub
```bash
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/portafolio_github/ejercicios_github_multivariante.py
```

### 4. Reproducir los casos de estudio multivariantes
```bash
# Caso Sentiment Call Center:
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/sentiment_callcenter/analisis_multivariante.py

# Caso Metacritic Prensa vs Usuarios:
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/metacritic_prensa/analisis_multivariante_metacritic.py
```
