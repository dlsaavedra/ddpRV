# Instalación y ejemplos de ddpRV

`ddpRV` permite seleccionar predictores y estimar la distribución condicional de una respuesta positiva. El modelo ajusta una mezcla de procesos de Dirichlet dependientes a la log-respuesta y permite calcular probabilidades de inclusión, funciones de supervivencia y cuantiles predictivos en la escala original.

## Instalar la versión 0.3.2

Se necesita R 4.2 o posterior. El archivo `ddpRV_0.3.2.tar.gz` contiene el código fuente y R compila las rutinas C++ durante la instalación.

- **Windows x64.** Instala la versión de Rtools que corresponda a tu versión de R. Por ejemplo, usa Rtools45 con R 4.5 o 4.6. Si instalas Rtools en la ubicación que propone el instalador, R lo detecta automáticamente. [Rtools en CRAN](https://cran.r-project.org/bin/windows/Rtools/)
- **Linux.** Instala las herramientas de compilación y las bibliotecas de desarrollo de R. En Ubuntu o Debian, si tienes permisos de administración, ejecuta `sudo apt install r-base-dev`. Este paquete incluye las dependencias necesarias para compilar y enlazar las rutinas con BLAS y LAPACK.

Descarga `ddpRV_0.3.2.tar.gz` desde [la versión 0.3.2 en GitHub](https://github.com/dlsaavedra/ddpRV/releases/tag/v0.3.2). El repositorio es privado, así que necesitas acceso en GitHub para descargarlo. Si ya tienes una copia, puedes usarla directamente.

En una sesión nueva de R, selecciona el archivo cuando se abra el cuadro de diálogo.

```r
install.packages(c("Rcpp", "RcppArmadillo"),
                 repos = "https://cloud.r-project.org")
install.packages(file.choose(), repos = NULL, type = "source")
library(ddpRV)
packageVersion("ddpRV")
```

En una sesión sin interfaz gráfica, reemplaza `file.choose()` por la ruta al archivo, por ejemplo `"ddpRV_0.3.2.tar.gz"` si está en el directorio de trabajo. Para esta versión, `packageVersion("ddpRV")` debe devolver `0.3.2`.

## Ejemplo 1. Ajustar el modelo y examinar la selección

Simulamos una respuesta Fréchet con tres predictores. En los datos generados, `x1` y `x3` afectan a la escala condicional, y el índice de cola es común a todas las observaciones. La matriz `X` contiene solo los predictores y `fit_ddp()` agrega el intercepto internamente.

```r
library(ddpRV)

X <- sim_design(n = 120, p = 3, seed = 271)$X
datos <- sim_regression(
  X,
  beta = c(0.5, 1.8, 0, -1.6),
  family = "frechet",
  index = "scale"
)

set.seed(371)
ajuste <- fit_ddp(
  y = datos$y,
  X = X,
  kernel = "laplace",
  mcmc = ddp_mcmc(n_iter = 2500, burn = 500, thin = 5)
)

inclusion_probs(ajuste)
model_probs(ajuste, top = 5)
```

`inclusion_probs()` devuelve la frecuencia posterior de inclusión de cada predictor. `model_probs()` ordena las configuraciones visitadas por su frecuencia posterior. La cadena es corta para que el ejemplo se ejecute rápidamente. Para un análisis, conviene comparar cadenas iniciadas desde distintos modelos con `fit_ddp_chains()` y `compare_chains()`.

## Ejemplo 2. Comparar cuantiles y supervivencia condicionales

Usamos el ajuste anterior para comparar dos perfiles que solo difieren en `x1`. Los perfiles siguen el orden de las columnas de `X` y las predicciones están en la escala original de la respuesta. Por defecto, `predict_quantile()` y `predict_survival()` promedian sobre los modelos visitados y usan las componentes ocupadas de cada iteración.

```r
perfil_bajo <- c(-1, 0, 0)
perfil_alto <- c(1, 0, 0)
niveles <- c(0.90, 0.95, 0.99)

q_bajo <- predict_quantile(ajuste, x = perfil_bajo, probs = niveles)
q_alto <- predict_quantile(ajuste, x = perfil_alto, probs = niveles)

data.frame(
  nivel = niveles,
  x1_bajo = q_bajo$predictive,
  x1_alto = q_alto$predictive
)

limite <- max(q_bajo$predictive, q_alto$predictive)
grilla <- exp(seq(log(1), log(limite), length.out = 100))
s_bajo <- predict_survival(ajuste, x = perfil_bajo, grid = grilla)
s_alto <- predict_survival(ajuste, x = perfil_alto, grid = grilla)

matplot(grilla, cbind(s_bajo$mean, s_alto$mean),
        type = "l", lty = c(1, 2), col = c("#184E77", "#B14B26"),
        log = "x", xlab = "Respuesta", ylab = "Probabilidad de excedencia")
legend("topright", legend = c("x1 = -1", "x1 = 1"),
       lty = c(1, 2), col = c("#184E77", "#B14B26"), bty = "n")
```

El campo `predictive` proviene de invertir la función de supervivencia predictiva. Los campos `lower` y `upper` de cada objeto resumen la incertidumbre posterior puntual de los cuantiles o de las probabilidades de excedencia.

## Ayuda y material de reproducción

Consulta `?ddpRV::fit_ddp`, `?ddpRV::predict_quantile` y `?ddpRV::eeg` en R. Para encontrar los scripts del manuscrito después de instalar, usa `system.file("reproduce", package = "ddpRV")`.
