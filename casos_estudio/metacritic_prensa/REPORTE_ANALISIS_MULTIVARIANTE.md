# Reporte de Auditoría y Análisis Multivariante — `Analizando_a_Metacritic`

Contraste estadístico entre el análisis original en [Metacritic_Videogames.ipynb](./Metacritic_Videogames.ipynb) ([README.md](./README.md)) y un análisis multivariante actualizado sobre [metacritic_games.csv](./metacritic_games.csv) (`5,699` registros totales; `2,739` entre `PS4`, `XONE` y `Switch` de `2013` a `2019`).

Script reproducible: [analisis_multivariante_metacritic.py](./analisis_multivariante_metacritic.py)

---

## 1. Lo que Salió Bien en el Notebook Original

1. **Diseño de control con juegos multiplataforma:** aislar los `106` títulos que salieron simultáneamente en `PS4`, `XONE` y `Switch` (`318` filas) es metodológicamente la forma más justa de evaluar sesgo de plataforma manteniendo constante el juego.
2. **Normalización por tamaño de catálogo:** al analizar el Top 10% y Bottom 10%, dividir entre el total de juegos de cada plataforma (`%` del catálogo) evitó caer en la trampa de comparar conteos absolutos.
3. **Detección de la alineación en Nintendo Switch:** la intuición de que `Switch` es la plataforma donde prensa y usuarios están más cerca resultó totalmente cierta.
4. **Exploración visual ordenada:** uso consistente de `boxplot`, `pairplot` y `catplot` antes de redactar conclusiones.

---

## 2. Fallas Estadísticas y Metodológicas Detectadas

| Falla | Qué se hizo en el notebook | Por qué es incorrecto | Qué mostró la prueba correcta |
| :--- | :--- | :--- | :--- |
| **1. Chi-cuadrado sobre promedios** | `stats.chi2_contingency` sobre las medias (`~70–76`) de `metascore` y `user_score` (`p = 0.8868`) | Chi-cuadrado solo aplica a **conteos/frecuencias** enteros, no a promedios. Además, `p = 0.88` no significa *"88% de probabilidad de que `H0` sea cierta"* | Pruebas pareadas (`t-pareado` / `Wilcoxon`) muestran diferencias significativas dentro de las 3 consolas (`PS4` `p = 4.01e-94`, `XONE` `p = 2.84e-52`, `Switch` `p = 3.01e-04`) |
| **2. Confundir prueba de varianza con ANOVA** | Se llamó *"Prueba de Varianza"* a `stats.f_oneway` | `f_oneway` compara **medias**, no varianzas (para varianzas se usa **Levene** o **Bartlett**) | **Levene global** sobre `metascore`: $F = 2.30, p = 0.1004$ → **no hay diferencia significativa de varianzas** entre `PS4`, `XONE` y `Switch` |
| **3. No correr prueba estadística en los 106 multiplataforma** | Se filtraron los 106 juegos compartidos, pero solo se graficaron en barras | Sin prueba pareada (`Friedman`), no se aprovechó el diseño controlado | **Friedman** en los 106 juegos: `XONE` (`77.25`) > `Switch` (`75.26`) > `PS4` (`74.99`), $p = 1.31 \times 10^{-5}$ |
| **4. Ausencia de control multivariante (confusores)** | Pruebas bivariadas sueltas sin controlar por año, género o rating | `Switch` (`2017–2019`) se comparó contra `PS4`/`XONE` (`2013–2019`) sin ajustar | En OLS controlando por género, año y rating (y también en `2017–2019`), `XONE` y `Switch` superan a `PS4` en `metascore` |
| **5. Contradicción en conclusión sobre PS4** | Se asumió que *"PS4 podría haber sido favorecida por la prensa"* | PS4 tuvo el menor % en Top 10% (`6.65%`) y el mayor % en Bottom 10% (`11.20%`) | En realidad, **PS4 es la peor puntuada por la prensa** en juegos idénticos y en el modelo multivariante |

---

## 3. Resultados del Análisis Multivariante Actualizado

### 3.1 Resumen General (`PS4`, `XONE`, `Switch`)

| Plataforma | `n` | Años | `metascore` media (std) | `user_score` media (std) | Brecha (`gap`) | Correlación `r` (Prensa vs Usuarios) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **PS4** | 1,429 | 2013–2019 | — (`11.28`) | 64.16 (`13.72`) | **+7.02** | `0.558` |
| **XONE** | 784 | 2013–2019 | — (`11.01`) | 64.28 (`14.44`) | **+8.36** | `0.398` |
| **Switch** | 526 | 2017–2019 | — (`10.49`) | **72.70** (`9.73`) | **+1.01** | **`0.805`** |

### 3.2 Experimento Controlado: Juegos Multiplataforma Idénticos

- **Juegos presentes en las 3 consolas (`n = 106`):**
  - `metascore` medio: **`XONE` = 77.25**, **`Switch` = 75.26**, **`PS4` = 74.99** (Friedman $\chi^2 = 22.49, p = 1.31 \times 10^{-5}$).
  - `user_score` medio: **`Switch` = 73.81**, **`XONE` = 68.37**, **`PS4` = 66.92** (Friedman $\chi^2 = 46.99, p = 6.26 \times 10^{-11}$).
- **Juegos compartidos `PS4` vs `XONE` (`n = 590`):**
  - `metascore`: `XONE` = `73.59` vs `PS4` = `72.49` (`diff = -1.10` puntos para PS4, `t-pareado` $p = 1.40 \times 10^{-8}$).

### 3.3 Modelo Multivariante Completo (`n = 2,595`, controlando por género, año y rating; SE agrupados por `game`)

| Target | `R²` | `Switch` vs `PS4` (`coef`, `p`) | `XONE` vs `PS4` (`coef`, `p`) |
| :--- | ---: | :--- | :--- |
| **`metascore`** | `0.0359` | **`+1.973`** (`p = 1.173e-03`) | **`+1.276`** (`p = 8.283e-04`) |
| **`user_score`** | `0.1163` | **`+9.544`** (`p = 1.159e-42`) | `-0.163` (`p = 7.294e-01`) |
| **`gap` (`meta - user`)** | `0.1167` | **`-7.571`** (`p = 9.100e-41`) | **`+1.439`** (`p = 1.734e-03`) |

- **Periodo comparable `2017–2019` (`n = 1,458`, cuando ya existían las 3 consolas):** en `metascore`, **`XONE` = `+2.586`** ($p = 2.55 \times 10^{-6}$) y **`Switch` = `+2.013`** ($p = 1.59 \times 10^{-3}$) frente a `PS4`.

### 3.4 Análisis de Juegos Únicos / Exclusivos Estrictos (solo 1 plataforma en todo el dataset)

| Plataforma | `n` | `metascore` media (mediana) | `user_score` media | Brecha (`gap`) | Desv. Est. (`metascore`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PS4** | 531 | 68.82 (`71.0`) | 63.49 | +5.33 | 12.37 |
| **XONE** | 123 | 68.92 (`71.0`) | 62.77 | +6.15 | 12.91 |
| **Switch** | 263 | **72.24** (`75.0`) | **72.05** | **+0.19** | 10.92 |

- **OLS Multivariante en exclusivos (`n = 842`, ref = `PS4`):**
  - `PS4` y `XONE` son estadísticamente indistinguibles en `metascore` (`-1.073`, $p = 0.463$), `user_score` (`-1.471`, $p = 0.300$) y `gap` (`+0.399`, $p = 0.754$), aunque `PS4` tuvo **4.3× más exclusivos** (`531` vs `123`).
  - `Switch` lidera en `metascore` (**`+2.734`**, $p = 0.0163$) y en `user_score` (**`+8.448`**, $p = 1.73 \times 10^{-12}$), con consenso casi perfecto entre prensa y usuarios (`gap = +0.19`).
  - **Levene en exclusivos:** $F = 2.597, p = 0.075$ (sin diferencia significativa de varianza).

### 3.5 Preferencia de Usuarios (`user_score` sin prensa vs. controlando por `metascore`)

Para aislar si los usuarios prefieren una consola sobre otra *incluso comparando juegos con la misma nota de la prensa*:

| Alcance | Modelo | `R²` | `Switch` vs `PS4` | `XONE` vs `PS4` | Efecto `metascore` |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Catálogo general** (`n = 2,595`) | Sin `metascore` | `0.1163` | **`+9.544`** (`p = 1.16e-42`) | `-0.163` (`p = 0.729`) | — |
| **Catálogo general** (`n = 2,595`) | Con `metascore` | **`0.3940`** | **`+8.268`** (`p = 5.06e-53`) | **`-0.988`** (`p = 0.021`) | `+0.646` (`p = 1.48e-144`) |
| **Exclusivos estrictos** (`n = 842`) | Sin `metascore` | `0.1188` | **`+8.448`** (`p = 1.73e-12`) | `-1.471` (`p = 0.300`) | — |
| **Exclusivos estrictos** (`n = 842`) | Con `metascore` | **`0.5201`** | **`+6.529`** (`p = 1.11e-14`) | `-0.718` (`p = 0.527`) | `+0.702` (`p = 3.29e-119`) |

- **Porcentaje de reseñas positivas vs. negativas de usuarios:**
  - General: `Switch` (`60.78%` pos / `14.39%` neg), `PS4` (`54.13%` pos / `20.28%` neg), `XONE` (`54.33%` pos / `21.00%` neg).
  - Exclusivos: `Switch` (`59.45%` pos / `14.46%` neg), `PS4` (`55.81%` pos / `19.73%` neg), `XONE` (`53.56%` pos / `19.41%` neg).
- **Lectura:** Incluso a igualdad de `metascore`, los jugadores dan un bono de **`+8.27` puntos** en general (y **`+6.53`** en exclusivos) a **Switch** frente a PS4/XONE.

---

## 4. Guía Rápida de Pruebas Estadísticas (Lecciones Aprendidas)

- **Conteos / frecuencias en categorías** → **Chi-cuadrado** (`chi2_contingency`), nunca sobre promedios.
- **Comparar medias entre grupos independientes** → **ANOVA** (`f_oneway`) o **Kruskal-Wallis**.
- **Comparar el *mismo* elemento en varias condiciones (datos pareados)** → **t-pareada**, **Wilcoxon** o **Friedman**.
- **Comparar varianzas / dispersión** → **Levene** o **Bartlett** (no `f_oneway`).
- **Controlar confusores simultáneamente** → **Regresión multivariante** (OLS / efectos fijos).

---

## 5. Reproducibilidad

```bash
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/metacritic_prensa/analisis_multivariante_metacritic.py
```
