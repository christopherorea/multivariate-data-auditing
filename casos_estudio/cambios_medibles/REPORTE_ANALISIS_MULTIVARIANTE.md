# Reporte de Auditoría y Análisis Multivariante — `Cambios-Medibles` (IGAE 1993–2023)

Re-análisis de [../Cambios-Medibles](../../../Cambios-Medibles/Me%CC%81xico-covid.ipynb) usando las series originales completas del INEGI ([datos/IGAE_1.xlsx](./datos/IGAE_1.xlsx) e [datos/IGAE_2.xlsx](./datos/IGAE_2.xlsx), `365` meses de índice `1993–2023` y `353` meses de variación interanual `1994–2023`).

Script reproducible: [analisis_multivariante.py](./analisis_multivariante.py)

---

## 1. Contraste Metodológico: Notebook Original (2020) vs. Análisis Actual

| Aspecto | Notebook Original (`México-covid.ipynb`) | Análisis Multivariante Actual |
| :--- | :--- | :--- |
| **Objetivo del modelo** | `LinearRegression` de `Total ~ Primarias + Secundarias + Terciarias` (**identidad contable exacta**, $R^2 \approx 1$ artificial) | Predicción real `Total(t+1)` usando **rezagos** ($t, t-1$) de los 14 subsectores sin fuga contable |
| **Validación** | `train_test_split` **aleatorio** sobre serie mensual (mezcla pasado y futuro) | **Split temporal estricto** (`1994–2017` train vs `2017–2023` test) |
| **Ventana temporal** | Solo hasta `febrero 2020` (antes del choque real en México) | Serie completa **`1994–2023`**, midiendo Pre-COVID, COVID (`2020`) y Recuperación (`2021–2023`) |
| **Pruebas estadísticas** | Ninguna prueba formal ni estandarización de coeficientes | **Friedman**, **Mann-Whitney U**, **PCA + K-Means** y **Ridge** con coeficientes estandarizados |

---

## 2. Qué Mostraron los Datos Reales (Pre-COVID vs. 2020 vs. 2021–2023)

Prueba global **Friedman** entre las 3 etapas sobre los 14 subsectores: $\chi^2 = 13.286, p = 1.30 \times 10^{-3}$.

### 2.1 Sectores más golpeados en 2020 (`p < 0.001` vs `2015–2019`)
| Subsector | Media `2015–19` | Media `2020` | Peor mes `2020` | Media `2021–23` | Caída `2020 vs Pre` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`72_Alojam_Alimentos`** (Hoteles/Restaurantes) | `+3.26%` | **`-42.60%`** | **`-73.73%`** | `+39.08%` | **`-45.86 pp`** |
| **`71-81_Esparcimiento`** | `+1.37%` | **`-17.86%`** | `-34.63%` | `+8.82%` | **`-19.22 pp`** |
| **`48-51_Transp_Medios`** | `+5.06%` | **`-13.84%`** | `-31.17%` | `+11.78%` | **`-18.91 pp`** |
| **`23_Construccion`** | `-0.19%` | **`-17.37%`** | `-36.81%` | `+4.83%` | **`-17.18 pp`** |
| **`43_Comercio_Mayor`** | `+2.89%` | `-8.94%` | `-35.35%` | `+7.81%` | `-11.83 pp` |
| **`46_Comercio_Menor`** | `+2.38%` | `-8.60%` | `-35.07%` | `+8.28%` | `-10.98 pp` |
| **`31-33_Manufacturas`** | `+1.88%` | `-9.00%` | `-36.35%` | `+7.10%` | `-10.88 pp` |

### 2.2 Sectores inmunes al COVID (validando tu hipótesis original)
- **`Actividades Primarias`:** `+2.33%` (`2015–19`) vs **`+1.05%`** (`2020`) — **Mann-Whitney $p = 0.71$** (no sufrió caída estadísticamente significativa; además forma su propio **Cluster 0** aislado en `PCA + K-Means`).
- **`93_Gobierno`:** `+0.77%` vs **`+0.68%`** — **$p = 0.63$** (sin caída significativa).

### 2.3 Hallazgo post-COVID (2021–2023)
- Mientras la mayoría de sectores rebotó en `2021–2023`, **`54-56_Serv_Prof`** (Servicios profesionales, corporativos y de apoyo a negocios) cayó **`-19.02%` promedio** en `2021–2023` (reflejando la reforma de subcontratación/outsourcing en México), y **`22_Energia_Agua`** promedió `-5.25%`.

---

## 3. Modelo de Serie de Tiempo (`Total(t+1)` sin Identidad Contable)

- **Train (`1994-03` a `2017-06`, `n = 280`):** `Ridge` logra **`R² = 0.7311`** (`RMSE = 1.91`), con **`23_Construccion_lag1`** (`+0.665`) y **`31-33_Manufacturas_lag2`** (`+0.623`) como los principales indicadores adelantados.
- **Test (`2017-07` a `2023-05`, `n = 71`):** **`R² = -0.2563`** (`RMSE = 7.30`), demostrando que un choque exógeno como la pandemia de 2020 rompe cualquier modelo basado únicamente en rezagos históricos —un efecto que el `train_test_split` aleatorio del notebook original ocultaba.

---

## 4. Análisis Post-Pandemia (`2021–2023` vs. Nivel Real `2019 = 100`)

Usando [IGAE_1.xlsx](./datos/IGAE_1.xlsx) re-indexado a `promedio 2019 = 100` ([analisis_post_pandemia.py](./analisis_post_pandemia.py)):

- **Trayectoria del Total IGAE:** `2019 = 100.00` → `2020 = 92.25` → `2021 = 96.41` → `2022 = 99.14` → `2023 (ene–may) = 100.93` (~3 años para recuperar el nivel pre-pandemia).
- **Clustering de trayectorias (`PCA` `PC1+PC2 = 76.43%`, `K-Means k = 4`):**
  1. **Cluster 0 — Ganadores / Recuperación completa:** **`48-51_Transp_Medios`** (**`+8.92%`** sobre 2019 en `2022–23`, llegando a `112.64` en 2023), **`43_Comercio_Mayor`** (`+5.61%`), **`46_Comercio_Menor`** (`+5.60%`), **`31-33_Manufacturas`** (`+4.13%`), **`52-53_Financ_Inmob`** (`+3.02%`) y **`61-62_Educ_Salud`** (`+2.62%`).
  2. **Cluster 2 — Inmune acíclico (`Actividades Primarias`):** ni siquiera cayó en 2020 (`100.67`) y promedió **`+4.37%`** arriba de 2019 en `2022–23`.
  3. **Cluster 3 — Recuperación lenta / rezagados:** **`72_Alojam_Alimentos`** (mínimo `27.10` en 2020; recién cruzó `100` en 2023 con `102.43`) y **`71-81_Esparcimiento`** (`101.50` en 2023); **`23_Construccion`** (`-9.44%`) y **`22_Energia_Agua`** (`-20.10%`) siguieron por debajo de 2019.
  4. **Cluster 1 — Choque estructural post-COVID (`54-56_Serv_Prof`):** en 2020 se mantuvo en `99.76`, pero cayó a `81.57` en 2021 y **`53.41` (`-46.59%`)** en `2022–23` por la reforma de subcontratación/*outsourcing*.

---

## 5. Reproducibilidad

```bash
uv run --with scikit-learn --with scipy python casos_estudio/cambios_medibles/analisis_multivariante.py
uv run --with scikit-learn --with scipy python casos_estudio/cambios_medibles/analisis_post_pandemia.py
```
