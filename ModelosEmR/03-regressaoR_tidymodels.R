###############################################################
# FUNDAMENTOS DE APRENDIZADO DE MÁQUINA
#
# Regressão linear, regressão polinomial e regularização
#
# Implementação: tidymodels
# Dados: airquality
#
# Resposta: Ozone
# Preditores: Temp, Wind e Solar.R
###############################################################

# install.packages(c("tidymodels", "glmnet"))
library(tidymodels)
set.seed(123)


###############################################################
# 1. DADOS E DIVISÃO TREINO / VALIDAÇÃO / TESTE
###############################################################
dim(airquality)
View(airquality)

dados <- airquality |>
  select(Ozone, Temp, Wind, Solar.R) |>
  drop_na()


# Divisão:
# 60% treino
# 20% validação
# 20% teste

split <- initial_validation_split(
  dados,
  prop = c(0.60, 0.20)
)


treino <- training(split)
validacao <- validation(split)
teste <- testing(split)

treino_validacao <- bind_rows( # dados para ajuste final, após HP tuning
  treino,
  validacao
)




###############################################################
# 2. DESCRITIVA BREVE DOS DADOS
###############################################################

# Medidas resumo
summary(dados)

# Correlações
round(
  cor(dados),
  2
)

# Scatterplot matrix
pairs(
  dados,
  pch = 19,
  main = "airquality"
)



###############################################################
# 3. MODELO LINEAR
###############################################################

# O modelo linear não possui, neste exemplo,
# hiperparâmetros que precisam ser escolhidos.
# Podemos ajustá-lo nos dados treino + validação.

modelo_linear <- linear_reg() |>
  set_engine("lm")


recipe_linear <- recipe(
  Ozone ~ Temp + Wind + Solar.R,
  data = treino_validacao
)


workflow_linear <- workflow() |>
  add_recipe(recipe_linear) |>
  add_model(modelo_linear)


fit_linear <- workflow_linear |>
  fit(
    data = treino_validacao
  )


# Resultado do ajuste
fit_linear 

tidy(fit_linear)

fit_linear %>% 
  extract_fit_engine() %>% 
  summary() 



###############################################################
# 4. REGRESSÃO POLINOMIAL
###############################################################

# Suspeitamos que o efeito de Temp sobre Ozone possa não ser linear.
# Consideraremos:
# Temp, Temp^2, ..., Temp^d
# O modelo continua sendo LINEAR NOS PARÂMETROS.
# O grau d é um HIPERPARÂMETRO.


modelo_poly <- linear_reg() |>
  set_engine("lm")


recipe_poly <- recipe(
  Ozone ~ Temp + Wind + Solar.R, 
  data = treino) |>
  step_normalize(
    all_numeric_predictors()
  ) |>
  step_poly(
    Temp,
    degree = tune(),
    options = list(raw = TRUE)
  ) 


workflow_poly <- workflow() |>
  add_recipe(recipe_poly) |>
  add_model(modelo_poly)



###############################################################
# 5. ESCOLHA DO GRAU DO POLINÔMIO
###############################################################

graus <- tibble(
  degree = 1:10
)

# Objeto usado pelo tidymodels durante o tuning:
val_set <- validation_set(split)

tuning_grau <- tune_grid(
  workflow_poly,
  resamples = val_set,
  grid = graus,
  metrics = metric_set(
    rmse
  )
)

collect_metrics(tuning_grau)



###############################################################
# 6. REAJUSTE DO POLINÔMIO ESCOLHIDO
#    usando TREINO + VALIDAÇÃO
###############################################################
grau_escolhido <- 2


workflow_poly_final <- finalize_workflow(
  workflow_poly,
  tibble(degree = grau_escolhido)
)


fit_poly <- workflow_poly_final |>
  fit(
    data = treino_validacao
  )


fit_poly
tidy(fit_poly)



###############################################################
# 7. POLINÔMIO DE GRAU ELEVADO + REGULARIZAÇÃO
###############################################################

# RECIPE DO MODELO RIDGE
grau_alto <- 10

recipe_ridge <- recipe(
  Ozone ~ Temp + Wind + Solar.R,
  data = treino
  ) |>
  step_normalize(all_numeric_predictors()) |>
  step_poly(
    Temp,
    degree = 10,
    options = list(raw = TRUE)
  ) |>
  step_normalize(all_numeric_predictors())


# MODELO RIDGE
modelo_ridge <- linear_reg(
  penalty = tune(),
  mixture = 0   # mixture = 0 --> Ridge
) |>
  set_engine(
    "glmnet",
    standardize = FALSE # já estamos padronizando na recipe
  )


# WORKFLOW
workflow_ridge <- workflow() |>
  add_recipe(recipe_ridge) |>
  add_model(modelo_ridge)


###############################################################
# 8. ESCOLHA DE lambda NO CONJUNTO DE VALIDAÇÃO
###############################################################

grid_lambda <- tibble(
  penalty = 10^seq(-4,3,length.out = 20)
)


tuning_ridge <- tune_grid(
  workflow_ridge,
  resamples = val_set,
  grid = grid_lambda,
  metrics = metric_set(
    rmse
  )
)

collect_metrics(tuning_ridge)


###############################################################
# 9. REAJUSTAR O RIDGE
#    usando TREINO + VALIDAÇÃO
###############################################################

melhor_lambda <- 10^-4

workflow_ridge_final <- finalize_workflow(
  workflow_ridge,
  tibble(penalty = melhor_lambda)
)


fit_ridge <- workflow_ridge_final |>
  fit(
    data = treino_validacao
  )


fit_ridge
tidy(fit_ridge)


###############################################################
# 10. FINALMENTE: ABRIR O CONJUNTO DE TESTE
###############################################################

# MODELO 1 — LINEAR
pred_linear <- predict(
  fit_linear,
  new_data = teste
)


resultado_linear <- tibble(
  Modelo = "Linear",
  RMSE = rmse_vec(
    truth = teste$Ozone,
    estimate = pred_linear$.pred
  ),
  
  R2 = rsq_trad_vec(
    truth = teste$Ozone,
    estimate = pred_linear$.pred
  )
)

resultado_linear



# MODELO 2 — POLINOMIAL COM GRAU ESCOLHIDO
pred_poly <- predict(
  fit_poly,
  new_data = teste
)


resultado_poly <- tibble(
  Modelo = paste0(
    "Polinomial (grau ",
    grau_escolhido,
    ")"
  ),
  RMSE = rmse_vec(
    truth = teste$Ozone,
    estimate = pred_poly$.pred
  ),
  R2 = rsq_trad_vec(
    truth = teste$Ozone,
    estimate = pred_poly$.pred
  )
)

resultado_poly



# MODELO 3 — RIDGE COM GRAU 10
pred_ridge <- predict(
  fit_ridge,
  new_data = teste
)


resultado_ridge <- tibble(
  Modelo = paste0(
    "Ridge grau ",
    grau_alto
  ),
  RMSE = rmse_vec(
    truth = teste$Ozone,
    estimate = pred_ridge$.pred
  ),
  R2 = rsq_trad_vec(
    truth = teste$Ozone,
    estimate = pred_ridge$.pred
  )
)

resultado_ridge



###############################################################
# 11. COMPARAÇÃO FINAL
###############################################################


# Métricas
comparacao <- bind_rows(
  resultado_linear,
  resultado_poly,
  resultado_ridge
) 

comparacao


# Gráfico
predicoes_teste <- bind_rows(
  
  tibble(
    Observado = teste$Ozone,
    Predito = pred_linear$.pred,
    Modelo = "Linear"
  ),
  
  tibble(
    Observado = teste$Ozone,
    Predito = pred_poly$.pred,
    Modelo = paste0(
      "Polinomial (grau ",
      grau_escolhido,
      ")"
    )
  ),
  
  tibble(
    Observado = teste$Ozone,
    Predito = pred_ridge$.pred,
    Modelo = paste0(
      "Ridge (grau ",
      grau_alto,
      ")"
    )
  )
)


predicoes_teste |>
  ggplot(aes(x = Observado,y = Predito)) +
  geom_point() +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = 2
    ) +
  facet_wrap(~ Modelo) +
  coord_equal() +
  labs(
    x = "Ozone observado",
    y = "Ozone predito",
    title = "Desempenho no conjunto de teste"
  ) +
  theme_minimal()


# Modelo escolhido
fit_poly
tidy(fit_poly)
