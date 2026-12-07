# Caso de Estudio: Gaming (Arquitectura Medallion)

Organización por capas **Bronze → Silver → Gold** para el análisis de compras, backlog curado, telemetría de logros de Xbox y enriquecimiento con RAWG (`2012–2026`).

---

## Estructura Medallion

```text
gaming_gastos/
├── README.md
├── .env                                   # RAWG_API (ignorado en git)
│
├── bronze/                                # Datos crudos inmutables y caché de API
│   ├── pedidos.csv                        # 153 transacciones Microsoft Store
│   ├── Mis_juegos.csv                     # 201 juegos del backlog curado
│   ├── achivements.csv                    # 1,651 logros desbloqueados (Xbox)
│   └── rawg_cache.json                    # Respuestas crudas de RAWG API
│
├── silver/                                # Datos limpios, unificados y estandarizados
│   ├── juegos_unificados.csv              # Unión inicial (307 filas)
│   ├── juegos_unificados_rawg.csv         # Con metadatos RAWG
│   └── juegos_estandarizados.csv          # Catálogo maestro limpio (287 juegos)
│
├── scripts/                               # Pipelines ETL (Bronze -> Silver)
│   ├── generar_lista_juegos.py
│   ├── enriquecer_rawg.py
│   └── estandarizar_juegos.py
│
└── gold/                                  # Scripts de análisis y modelos multivariantes
    ├── analisis_multivariante.py          # Análisis de pedidos.csv
    ├── analisis_mis_juegos.py             # Análisis de Mis_juegos.csv
    ├── analisis_achievements.py           # Telemetría Xbox vs backlog/pedidos
    ├── analisis_rawg_completo.py          # Géneros RAWG y Metacritic vs tu nota
    └── analisis_sagas.py                  # Efecto saga y arquetipos de logros

reportes/                                  # Reportes ejecutivos en Markdown
├── HISTORIA_DE_UN_GAMER.md                # Síntesis en formato storytelling
├── REPORTE_ANALISIS_MULTIVARIANTE.md
├── REPORTE_MIS_JUEGOS.md
├── REPORTE_ACHIEVEMENTS.md
├── REPORTE_RAWG_COMPLETO.md
└── REPORTE_SAGAS.md
```

---

## Ejecución (`uv`)

### 1. Pipeline Bronze → Silver
```bash
uv run --with scipy python casos_estudio/gaming_gastos/scripts/generar_lista_juegos.py
uv run python casos_estudio/gaming_gastos/scripts/enriquecer_rawg.py
uv run python casos_estudio/gaming_gastos/scripts/estandarizar_juegos.py
```

### 2. Análisis y Reportes (Gold)
```bash
uv run --with scipy --with statsmodels python casos_estudio/gaming_gastos/gold/analisis_multivariante.py
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/gaming_gastos/gold/analisis_mis_juegos.py
uv run --with scipy --with statsmodels python casos_estudio/gaming_gastos/gold/analisis_achievements.py
uv run --with scipy --with statsmodels python casos_estudio/gaming_gastos/gold/analisis_rawg_completo.py
```
