###############################################################
# FUNDAMENTOS DE APRENDIZADO DE MÁQUINA
# Regressão logística
# Dados: Sonar (pacote mlbench)
# Resposta: Class
#   M = mine  (classe positiva)
#   R = rock  (classe negativa)
# Preditores: V1, ..., V10
###############################################################

# install.packages(c("tidymodels", "mlbench"))
library(tidymodels)
library(mlbench)
set.seed(123)


###############################################################
# 1. DADOS E DIVISÃO TREINO / VALIDAÇÃO / TESTE
###############################################################
data(Sonar)
dim(Sonar)
View(Sonar)
?Sonar

dados <- Sonar |>
  select(Class, V1:V10) |>
  mutate(
    # O yardstick usa, por padrão, o primeiro nível como classe positiva.
    Class = factor(Class, levels = c("M", "R"))
  )


# Divisão estratificada:
# 60% treino
# 20% validação
# 20% teste

split <- initial_validation_split(
  dados,
  prop = c(0.60, 0.20),
  strata = Class
)


treino <- training(split)
validacao <- validation(split)
teste <- testing(split)


treino_validacao <- bind_rows(
  treino,
  validacao
)


###############################################################
# 2. DESCRITIVA BREVE DOS DADOS
###############################################################

# Distribuição das classes
count(treino, Class)

prop.table(
  table(treino$Class)
)

# Medidas resumo
summary(treino)

# Correlações entre os preditores
round(
  cor(treino |> select(-Class)), 
  2
)

# Visualização simples de alguns preditores
pairs(
  treino |>
    select(V1:V5),
  pch = 19,
  main = "Sonar: alguns preditores"
)


###############################################################
# 3. REGRESSÃO LOGÍSTICA
###############################################################

modelo_logistica <- logistic_reg() |>
  set_engine("glm")


recipe_logistica <- recipe( Class ~ ., data = treino_validacao)


workflow_logistica <- workflow() |>
  add_recipe(recipe_logistica) |>
  add_model(modelo_logistica)


fit_logistica <- workflow_logistica |>
  fit(
    data = treino_validacao
  )


# Resultado do ajuste
fit_logistica |>
  extract_fit_engine() |>
  summary()


###############################################################
# 4. ODDS RATIOS
###############################################################
# Para um aumento de uma unidade em x_j:
#   beta_j      = mudança no log-odds
#   exp(beta_j) = fator multiplicativo nos odds


coeficientes <- fit_logistica |>
  extract_fit_engine() |>
  tidy() |>
  mutate(
    odds_ratio01 = exp(0.1*estimate)
  )

coeficientes


###############################################################
# 5. PROBABILIDADES E RÓTULOS
###############################################################

# Probabilidades preditas no conjunto de teste.
pred_prob <- predict(
  fit_logistica,
  new_data = teste,
  type = "prob"
)
pred_prob


# Com limiar c = 0.5:
#   se P(M | x) >= 0.5 -> prediz M
#   se P(M | x) <  0.5 -> prediz R

pred_classe <- pred_prob |>
  transmute(
    .pred_class = factor(
      if_else(.pred_M >= 0.5, "M", "R"),
      levels = c("M", "R")
    )
  )


resultado_teste <- bind_cols(
  teste |>
    select(Class),
  pred_prob,
  pred_classe
)

resultado_teste


###############################################################
# 6. MATRIZ DE CONFUSÃO
###############################################################

matriz_confusao <- conf_mat(
  resultado_teste,
  truth = Class,
  estimate = .pred_class
)

matriz_confusao

# Visualização
matriz_confusao |>
  autoplot(
    type = "heatmap"
  )


###############################################################
# 7. MÉTRICAS BASEADAS NOS RÓTULOS
###############################################################

# Classe positiva: M
#
# Sensitivity / Recall / TPR = TP / (TP + FN)
# Specificity / TNR          = TN / (TN + FP)
# Precision / PPV            = TP / (TP + FP)
# Accuracy                   = (TP + TN) / total
# F1                         = média harmônica entre Precision e Recall

metricas <- metric_set(
  accuracy,
  sens,
  spec,
  ppv,
  f_meas
)

metricas_teste <- resultado_teste |>
  metricas(
    truth = Class,
    estimate = .pred_class,
    event_level = "first"
  )

metricas_teste


###############################################################
# 8. MÉTRICAS BASEADAS NAS PROBABILIDADES
###############################################################

# Codificação numérica para a classe positiva M:
# M -> 1
# R -> 0
brier_class_vec(
  truth = resultado_teste$Class,
  estimate = resultado_teste$.pred_M
)


###############################################################
# 9. CURVA ROC E AUC
###############################################################

# ROC:
# eixo x = False Positive Rate = 1 - Specificity
# eixo y = True Positive Rate  = Sensitivity / Recall
#
# A curva é construída variando o limiar de classificação.

roc_teste <- roc_curve(
  resultado_teste,
  truth = Class,
  .pred_M
)

roc_teste

roc_teste |>
  autoplot() +
  geom_point(aes(x = 0.3, y = 0.78), size=3)
     

auc_roc <- roc_auc(
  resultado_teste,
  truth = Class,
  .pred_M
)

auc_roc


###############################################################
# 10. EFEITO DO LIMIAR DE CLASSIFICAÇÃO
###############################################################

# Para estudar o efeito do threshold sem usar o conjunto de teste,
# ajustamos temporariamente o modelo APENAS no treino e observamos
# o que ocorre na validação.

recipe_logistica_treino <- recipe(
  Class ~ .,
  data = treino
) 


workflow_logistica_treino <- workflow() |>
  add_recipe(recipe_logistica_treino) |>
  add_model(modelo_logistica)


fit_logistica_treino <- workflow_logistica_treino |>
  fit(
    data = treino
  )


prob_validacao <- predict(
  fit_logistica_treino,
  new_data = validacao,
  type = "prob"
) |>
  bind_cols(
    validacao |>
      select(Class)
  )


limiares <- seq(
  0.05,
  0.95,
  by = 0.05
)


metricas_limiar <- purrr::map_dfr(
  limiares,
  function(corte){
    
    prob_validacao |>
      mutate(
        .pred_class = factor(
          if_else(.pred_M >= corte, "M", "R"),
          levels = c("M", "R")
        )
      ) |>
      metricas(
        truth = Class,
        estimate = .pred_class,
        event_level = "first"
      ) |>
      mutate(
        Threshold = corte
      )
  }
)


metricas_limiar <- metricas_limiar |>
  select(
    Threshold,
    .metric,
    .estimate
  ) |>
  pivot_wider(
    names_from = .metric,
    values_from = .estimate
  ) |>
  mutate(
    FPR = 1 - spec
  )

metricas_limiar



metricas_limiar |>
  ggplot(
    aes(
      x = FPR,
      y = sens
    )
  ) +
  geom_path() +
  geom_point() +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = 2
  ) +
  coord_equal() +
  labs(
    x = "False Positive Rate",
    y = "Recall / Sensitivity",
    title = "Efeito do threshold no espaço ROC"
  ) +
  theme_minimal()


###############################################################
# 11. MODELO FINAL COM LIMIAR ESCOLHIDO
###############################################################

# O limiar foi escolhido usando o conjunto de validação.
limiar_escolhido <- 0.4


# Reajustamos o modelo usando TREINO + VALIDAÇÃO.
fit_logistica_final <- workflow_logistica |>
  fit(
    data = treino_validacao
  )


# Probabilidades no conjunto de TESTE
resultado_teste_final <- predict(
  fit_logistica_final,
  new_data = teste,
  type = "prob"
) |>
  bind_cols(
    teste |>
      select(Class)
  ) |>
  # Converte probabilidades em rótulos usando c = 0.4
  mutate(
    .pred_class = factor(
      if_else(
        .pred_M >= limiar_escolhido,
        "M",
        "R"
      ),
      levels = c("M", "R")
    )
  )


resultado_teste_final


metricas_teste_final <- resultado_teste_final |>
  metricas(
    truth = Class,
    estimate = .pred_class
  )

metricas_teste_final


###############################################################
# 11. COMPARAÇÃO FINAL
###############################################################

comparacao_limiares <- bind_rows(
  metricas_teste |>
    mutate(Threshold = 0.5),
  
  metricas_teste_final |>
    mutate(Threshold = 0.4)
) |>
  select(
    Threshold,
    .metric,
    .estimate
  ) |>
  pivot_wider(
    names_from = .metric,
    values_from = .estimate
  )

comparacao_limiares

###############################################################
# 13. MODELO FINAL
###############################################################

# Ajuste do modelo
fit_logistica_final


coeficientes_final <- fit_logistica_final |>
  extract_fit_engine() |>
  tidy() |>
  mutate(
    odds_ratio01 = exp(0.1*estimate)
  )

coeficientes_final


