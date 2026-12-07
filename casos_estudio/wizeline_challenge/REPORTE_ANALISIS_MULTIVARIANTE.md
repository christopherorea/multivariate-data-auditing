# Reporte de Auditoría y Contraste — `wizeline-challenge` vs. Caso Call Center

Auditoría técnica de [../wizeline-challenge](../../../wizeline-challenge/main.py) (`test.ipynb`, `model.pkl`, `main.py`, `streamlit_app.py`) sobre [training_data.csv](./training_data.csv) (`800` filas, `20` features numéricas continuas, `0` nulos) y contraste evolutivo frente al estudio del Call Center (`Abril 2021`).

Script reproducible: [analisis_multivariante.py](./analisis_multivariante.py)

---

## 1. Contraste Directo: Call Center (2021) vs. Wizeline Challenge

| Dimensión | Call Center (`Sentiment`, 2021) | Wizeline Challenge (`scikit-learn 1.6.1`) |
| :--- | :--- | :--- |
| **Manejo del target ($Y$)** | Imputado con la media (`62.5%` nulos) y binarizado con corte artificial `> 0.5` | **Correcto:** `0` nulos, tratado como regresión continua (`0.28–27.36`) con `R²` |
| **Diseño experimental** | Pruebas sueltas; clasificadores colapsados a clase `1` | **Matriz 2×2 estructurada** (Normalización × PCA) comparando `LinearRegression`, `RandomForest` y `DNN (1, 3, 5 capas)` |
| **Uso de Spearman** | No aplicado | **Aplicado correctamente** sobre variables cuantitativas |
| **Entrega / Ingeniería** | Solo presentación estática | **Producto desplegable:** `model.pkl`, `main.py`, `Dockerfile`, `streamlit_app.py` y visión MLOps |
| **¿Te habrían contratado?** | Nivel Junior (con mentoría) | **Nivel Mid / AI Engineer sólido** en ejecución de producto y experimentación |

---

## 2. Hallazgos del Análisis Multivariante Actualizado

### 2.1 Estructura de las 20 Features (`VIF` y Correlaciones)
- **Independencia total entre predictores:** `Max VIF = 1.040` (no hay multicolinealidad; las 20 features son prácticamente ortogonales).
- **Solo 4–5 variables gobiernan el `target`:**
  - `feature_2`: Pearson $r = +0.5518$ ($p = 6.27 \times 10^{-65}$), `PermImp = 0.6795`
  - `feature_13`: $r = +0.4047$ ($p = 7.03 \times 10^{-33}$), `PermImp = 0.4275`
  - `feature_9`: $r = +0.3619$ ($p = 3.61 \times 10^{-26}$), `PermImp = 0.3859`
  - `feature_11`: $r = +0.3228$ ($p = 7.40 \times 10^{-21}$), `PermImp = 0.1989`
  - **`feature_18` (relación no lineal oculta):** en correlación lineal no es significativa ($r = +0.0601, p = 0.0896$), pero en `RandomForest` aparece como **5.ª variable más importante (`PermImp = 0.0702`)**.

### 2.2 Comparativa de Modelos (Validación Cruzada 5-Fold)

| Modelo | `R²` (CV 5-fold) | `RMSE` (CV 5-fold) |
| :--- | ---: | ---: |
| `Ridge` (Lineal) | `0.6838 ± 0.0357` | `2.8434` |
| `LassoCV` (Lineal) | `0.6864 ± 0.0242` | `2.8347` |
| `OLS` (in-sample) | `0.7052` | — |
| `RandomForest (default)` *(tu elección)* | `0.7497 ± 0.0229` | `2.5314` |
| `ExtraTrees` | `0.7782 ± 0.0138` | `2.3853` |
| **`HistGradientBoosting`** *(XGBoost-style)* | **`0.8375 ± 0.0171`** | **`2.0379`** |

---

## 3. Los 3 Detalles Técnicos a Pulir del Notebook Original

1. **Por qué PCA sin estandarizar "parecía" comprimir mejor (Celda 24):** al tener escalas distintas (`feature_2` hasta ~900 vs `feature_11` en ~0–10), PCA sin estandarizar solo capturaba las columnas con números más grandes (`10` componentes). Al estandarizar, como las 20 variables son independientes (`VIF = 1.04`), PCA necesitó `18` componentes y aun así destruyó la señal predictiva (cayendo `R²` de `0.71` a `0.10–0.18`).
2. **Normalización innecesaria en `RandomForest`:** los árboles de decisión son invariantes a escalamientos monotónicos (por eso en tu notebook te dio `0.705` sin normalizar y `0.706` normalizado). Y en producción, la transformación debe ir dentro de un `sklearn.pipeline.Pipeline` en `model.pkl` en lugar de re-leer `training_data.csv` en `main.py` / `streamlit_app.py`.
3. **Salto a Gradient Boosting (confirmando tu intuición de la Celda 70):** en tus conclusiones propusiste probar XGBoost/tuning; al correr `HistGradientBoosting`, el $R^2$ sube **+8.8 puntos** (de `0.750` a **`0.838`**) gracias a que captura mucho mejor las interacciones y la no linealidad de `feature_18` y el top 4.

---

## 4. Reproducibilidad

```bash
uv run --with scikit-learn --with scipy --with statsmodels python casos_estudio/wizeline_challenge/analisis_multivariante.py
```
