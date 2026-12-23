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

## Ejemplo 3. Configurar los priors, el estado inicial y el muestreador

Usamos los datos simulados del Ejemplo 1. El prior sobre el espacio de modelos controla qué predictores entran en la mezcla. La medida base especifica las distribuciones a priori de los coeficientes activos y del parámetro del kernel. La concentración `M` del proceso de Dirichlet tiene su propio prior.

### Comparar los priors sobre el espacio de modelos y especificar la medida base

```r
y <- datos$y
n <- nrow(X)
p <- ncol(X)

model_priors <- list(
  Womack = model_prior_womack(zeta0 = 1),
  Bernoulli = model_prior_bernoulli(omega = 1 / 3),
  Beta_binomial = model_prior_betabinom(a = 1, b = 2)
)

sizes <- 0:p
size_probs <- vapply(
  model_priors,
  function(pr) exp(lchoose(p, sizes) + log_prior_by_size(pr, p)),
  numeric(length(sizes))
)
round(data.frame(size = sizes, size_probs), 3)

base_prior <- ddp_prior(
  mu0 = c(0, rep(0, p)),
  tau = 5,
  a_sigma2 = 3,
  b_sigma2 = 1,
  a_M = 2,
  b_M = 1
)
```

- **Espacio de modelos.** `zeta0` controla el peso relativo que el prior de Womack da a los modelos más pequeños. `omega` es la probabilidad de inclusión fija bajo el prior Bernoulli independiente. En el prior beta-binomial, la probabilidad de inclusión común tiene distribución Beta(`a`, `b`). La tabla suma la masa de todos los modelos de cada tamaño. `log_prior_by_size()` devuelve el logaritmo de la probabilidad de un solo modelo de cada tamaño.
- **Parámetros de las componentes.** `mu0` es la media a priori de los coeficientes, con el intercepto primero. Se puede usar un escalar como media común. La covarianza condicional de los coeficientes activos es `tau * sigma2 * I`. `a_sigma2` y `b_sigma2` son la forma y la escala del prior gamma inverso de `sigma2`, que representa la escala del kernel Laplace o la varianza del kernel gaussiano.
- **Concentración.** `a_M` y `b_M` son la forma y la tasa del prior gamma. En este ejemplo, la media a priori de `M` es 2. El estado inicial de cada cadena especifica un valor de partida para `M` por separado.

### Inicializar y ajustar dos cadenas

La primera cadena parte del modelo completo, con tres componentes formadas mediante cuantiles de la log-respuesta. La segunda parte del modelo con solo intercepto y usa una partición explícita en la mediana muestral. Ambas usan el prior beta-binomial y la representación aumentada del kernel Laplace.

```r
initial_states <- list(
  ddp_init(
    gamma = rep(1L, p), n_clusters = 3, M = 1.5,
    s = NULL, v = rep(0.5, n)
  ),
  ddp_init(
    gamma = rep(0L, p), M = 0.5,
    s = as.integer(y > median(y)), v = rep(0.5, n)
  )
)

mcmc_control <- ddp_mcmc(
  n_iter = 4000, burn = 1000, thin = 5,
  n_gamma_flips = 1,
  keep_alloc = TRUE, alloc_thin = 5, verbose = FALSE,
  update_M = TRUE, update_v = TRUE,
  anneal_every = 10, n_anneal = 12, anneal_tmin = 0.002,
  n_split_merge = 1, n_split_merge_anneal = 1,
  exact_theta = TRUE, laplace_method = "augmented", m_aux = 4
)

set.seed(915)
chains <- fit_ddp_chains(
  y = y, X = X,
  n_chains = length(initial_states), inits = initial_states,
  kernel = "laplace",
  model_prior = model_priors$Beta_binomial,
  prior = base_prior,
  mcmc = mcmc_control,
  scale_y = TRUE
)

diagnostics <- compare_chains(chains)
diagnostics$inclusion
diagnostics$max_diff_inclusion
diagnostics$acceptance
plot_trace(chains)
```

| Argumentos | Qué controlan |
| --- | --- |
| `kernel`, `scale_y` | Elige `"laplace"` o `"gaussian"`. Con `scale_y = TRUE`, los priors corresponden al modelo para la log-respuesta centrada y escalada, y las predicciones se transforman de vuelta. |
| `gamma`, `n_clusters`, `M`, `s`, `v` | Fijan el modelo, el número de componentes, la concentración, las asignaciones y las escalas latentes iniciales. Un vector `s` con una asignación por observación reemplaza a `n_clusters`. Las escalas latentes se usan en el muestreador Laplace aumentado. Para una sola cadena, usa `init = ddp_init(...)` en `fit_ddp()`. Para varias, usa `inits`. |
| `n_iter`, `burn`, `thin`, `keep_alloc`, `alloc_thin`, `verbose` | Controlan la duración, el descarte inicial, las iteraciones que se guardan y los mensajes de avance. Aquí se conservan 600 iteraciones por cadena y se guardan las asignaciones cada cinco iteraciones conservadas. |
| `n_gamma_flips`, `n_split_merge`, `n_split_merge_anneal` | En los muestreadores gaussiano y Laplace aumentado, controlan los cambios de un predictor a la vez y las fusiones y divisiones de componentes fuera y dentro del annealing, respectivamente. |
| `anneal_every`, `n_anneal`, `anneal_tmin` | Fijan el intervalo entre propuestas, el número de pasos de annealing y el menor multiplicador positivo de la varianza. Usa `NULL` para que el paquete elija `n_anneal` o `anneal_tmin`. Con annealing, las medias de las pendientes en `mu0` deben ser cero. En la versión 0.3.2, el muestreador Laplace directo exige medias cero para las pendientes incluso cuando se desactiva el annealing. |
| `laplace_method`, `exact_theta`, `m_aux` | El muestreador Laplace directo usa `m_aux` componentes auxiliares en el Algoritmo 8 de Neal. En el muestreador Laplace aumentado, `exact_theta` agrega una actualización de los parámetros de las componentes con las escalas latentes integradas. |
| `update_M`, `update_v` | Déjalos activados para muestrear `M` y, con Laplace aumentado, las escalas latentes. Fijar alguno en `FALSE` en el muestreador correspondiente condiciona en el valor inicial de esa variable. |

`fit_ddp_chains()` puede ejecutarse con R base. Si está instalado `future.apply`, usa el plan activo de `future::plan()` y secuencias independientes de números aleatorios. Si está instalado `coda`, `compare_chains()` también entrega factores de reducción potencial de escala para el tamaño del modelo y la log-verosimilitud marginal condicional cuando se pueden calcular. Revisa las trazas y las diferencias de probabilidades de inclusión entre cadenas para decidir si hace falta extenderlas.

El muestreador predeterminado de la versión 4 usa `laplace_method = "direct"`. Para ajustarlo con los mismos priors, cambia ese argumento en `mcmc_control` y vuelve a ejecutar el ajuste. Esta variante usa `m_aux` y la propuesta con annealing. Si fijas `anneal_every = 0` en este muestreador, el modelo queda fijo en su indicador inicial. `ddp_mcmc_v3()` usa el algoritmo aumentado anterior para reproducir los resultados de la versión 3. Actualiza un predictor a la vez y puede mezclar lentamente en muestras grandes.

### Configurar el resumen predictivo

La siguiente comparación usa la primera cadena y contrasta el promedio sobre los modelos con el resultado condicionado en el modelo de mayor probabilidad posterior. Ambos resúmenes usan el mismo perfil y los pesos de las componentes ocupadas.

```r
profile <- c(1, 0, 0)
probs <- c(0.90, 0.95, 0.99)

q_bma <- predict_quantile(
  fit = chains[[1]], x = profile, probs = probs, scale = "y",
  model = "bma", include_base = FALSE, n_base = 500,
  level = 0.90, return_draws = TRUE
)
q_hpm <- predict_quantile(
  fit = chains[[1]], x = profile, probs = probs, scale = "y",
  model = "hpm", include_base = FALSE, n_base = 500,
  level = 0.90, return_draws = TRUE
)

data.frame(
  probability = probs,
  bma = q_bma$predictive, bma_lower = q_bma$lower, bma_upper = q_bma$upper,
  hpm = q_hpm$predictive, hpm_lower = q_hpm$lower, hpm_upper = q_hpm$upper
)

tail_index_eff(chains[[1]], x = profile, y0 = c(10, 100),
               model = "bma", level = 0.90)
```

Usa `scale = "log"` para obtener los resúmenes en la escala de la log-respuesta. Con `include_base = TRUE`, la contribución de la medida base tiene peso `M / (n + M)` en cada iteración. `n_base` controla su aproximación Monte Carlo y solo se usa cuando se incluye esta contribución. La medida base puede afectar los cuantiles muy altos cuando la probabilidad de excedencia es del mismo orden que ese peso. `level` fija la probabilidad de los intervalos puntuales y `return_draws` devuelve los valores con los que se calcula el resumen. `tail_index_eff()` evalúa el índice de cola efectivo en niveles dados de la respuesta original.

## Ayuda y material de reproducción

Consulta `?ddpRV::fit_ddp`, `?ddpRV::ddp_prior`, `?ddpRV::model_priors`, `?ddpRV::ddp_mcmc`, `?ddpRV::predict_quantile` y `?ddpRV::eeg` en R. Para encontrar los scripts del manuscrito después de instalar, usa `system.file("reproduce", package = "ddpRV")`.
