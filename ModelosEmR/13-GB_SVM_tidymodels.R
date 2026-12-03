###############################################################
# FUNDAMENTOS DE APRENDIZADO DE MÁQUINA
# Gradient Boosting, SVM linear e SVM não linear
# Dados: Sonar (mlbench), 208 observações e 60 preditores
# Resposta: Class; M = mina (positiva), R = rocha (negativa)
###############################################################

if (!require("pacman")) install.packages("pacman")
pacman::p_load("tidymodels", "mlbench", "xgboost", "kernlab")
tidymodels_prefer()


###############################################################
# 1. DADOS E VALIDAÇÃO CRUZADA NO TREINO
###############################################################

# Organizando os dados
data("Sonar", package = "mlbench")
dados <- Sonar |>
  select(Class, everything()) |>
  mutate(Class = factor(Class, levels = c("M", "R")))

# Divisão Treino e Teste
set.seed(123)
split <- initial_split(dados, prop = 0.80, strata = Class)
treino <- training(split)
dim(treino)
count(treino, Class)

# Separação dos folds
set.seed(123)
folds <- vfold_cv(treino, v = 5, strata = Class)
folds

# Receita de cada modelo
recipe_gb <- recipe(Class ~ ., data = treino)
recipe_svm <- recipe(Class ~ ., data = treino) |>
  step_zv(all_predictors()) |> # zero variance filter
  step_normalize(all_numeric_predictors()) # padronização
# A recipe padroniza para a SVM usando somente a parte de ajuste
# de cada fold durante a cv.



###############################################################
# 2. GRADIENT BOOSTING COM ÁRVORES
###############################################################
# GB para classificação com perda logística: as novas árvores aproximam direções de correção dessa perda.
# XGBoost é uma implementação de GB com árvores, com recursos adicionais para regularização e eficiência.

modelo_gb <- boost_tree(
  trees = tune(),      # número de etapas de boosting
  learn_rate = tune(), # tamanho da contribuição de cada nova árvore
  tree_depth = 2L,     # profundidade máxima de cada árvore
  min_n = 5L,          # relacionado ao número min de obs. em cada nó filho
  loss_reduction = 0,  # sem exigência adicional de ganho mínimo
  sample_size = 1      # usa todas as observações em cada etapa
) |>
  set_engine("xgboost") |>
  set_mode("classification")


# Workflow
workflow_gb <- workflow() |>
  add_recipe(recipe_gb) |>
  add_model(modelo_gb)


# Escolha da métrica: Critério definido antes do tuning - maior AUC média nos mesmos folds.
metricas <- metric_set(roc_auc, accuracy)
controle <- control_grid(save_pred = FALSE, # guarda as métricas de cada fold, mas não guarda as predições
                         allow_par = FALSE) # sem paralelismo


# Grid + tuning
grid_gb <- tidyr::expand_grid(
  trees = c(100L, 300L), learn_rate = c(0.01, 0.05, 0.10)
)

set.seed(123)
tuning_gb <- tune_grid(
  workflow_gb, 
  resamples = folds, 
  grid = grid_gb,
  metrics = metricas, 
  control = controle
)
collect_notes(tuning_gb)


# Resultados dos folds
show_best(tuning_gb, metric = "roc_auc", n = 6)
print(autoplot(tuning_gb))
melhor_gb <- select_best(tuning_gb, metric = "roc_auc")
melhor_gb



###############################################################
# 3. SVM LINEAR E MARGEM SUAVE 
###############################################################
# A fronteira é um hiperplano nos 60 preditores padronizados.
# A SVM equilibra margem ampla e penalização de violações da margem.

modelo_linear <- svm_linear(cost = tune()) |>
  set_engine("kernlab", scaled = FALSE) |>
  set_mode("classification")
# scaled = FALSE deixa a padronização a cargo da recipe.


# Workflow
workflow_linear <- workflow() |>
  add_recipe(recipe_svm) |>
  add_model(modelo_linear)

  
# Grid + tuning
grid_linear <- tibble(cost = c(0.01, 0.1, 1, 10))

set.seed(123)
tuning_linear <- tune_grid(
  workflow_linear, 
  resamples = folds, 
  grid = grid_linear,
  metrics = metricas, 
  control = controle
)
collect_notes(tuning_linear)

# Resultados dos folds
show_best(tuning_linear, metric = "roc_auc", n = 4)
print(autoplot(tuning_linear))
melhor_linear <- select_best(tuning_linear, metric = "roc_auc")
melhor_linear
# Quanto maior C, maior chance overfitting.



###############################################################
# 4. SVM NÃO LINEAR COM KERNEL RADIAL 
###############################################################
# O kernel RBF permite fronteiras não lineares no espaço original.
# No kernlab: K(x,z) = exp(-rbf_sigma * ||x-z||^2).
# rbf_sigma equivale a gamma nessa fórmula. 
# rbf_sigma maior dá influência mais local e pode aumentar flexibilidade.
# Ajustamos C e rbf_sigma juntos, em escalas multiplicativas.

modelo_radial <- svm_rbf(cost = tune(), rbf_sigma = tune()) |>
  set_engine("kernlab", scaled = FALSE) |>
  set_mode("classification")

workflow_radial <- workflow() |>
  add_recipe(recipe_svm) |>
  add_model(modelo_radial)

grid_radial <- tidyr::expand_grid(
  cost = c(0.1, 1, 10), rbf_sigma = c(0.001, 0.01, 0.1)
)

set.seed(123)
tuning_radial <- tune_grid(
  workflow_radial, 
  resamples = folds, 
  grid = grid_radial,
  metrics = metricas, 
  control = controle
)
collect_notes(tuning_radial)

show_best(tuning_radial, metric = "roc_auc", n = 9)
print(autoplot(tuning_radial))
melhor_radial <- select_best(tuning_radial, metric = "roc_auc")
melhor_radial


###############################################################
# 5. COMPARAÇÃO E ESCOLHA SEM ABRIR O TESTE
###############################################################
# A mesma CV escolhe hiperparâmetros e método. 
# O teste reservado fornece a avaliação final posteriormente.

comparacao_cv <- bind_rows(
  show_best(tuning_gb, metric = "roc_auc", n = 1) |>
    mutate(Modelo = "GB"),
  show_best(tuning_linear, metric = "roc_auc", n = 1) |>
    mutate(Modelo = "SVM linear"),
  show_best(tuning_radial, metric = "roc_auc", n = 1) |>
    mutate(Modelo = "SVM radial")
) |>
  select(Modelo, mean, std_err) |>
  arrange(desc(mean), Modelo)
print(comparacao_cv)


modelo_escolhido <- comparacao_cv$Modelo[1]


comparacao_cv1 <- tibble(   # da aula 09.R usando a mesma partição de folds
  Modelo = c("RF", "KNN", "CART"),
  mean = c(0.928, 0.906, 0.756),
  std_err = c(0.0251, 0.0222, 0.0211)
)

rbind(comparacao_cv, comparacao_cv1) %>% arrange(desc(mean), Modelo)

###############################################################
# 6. AJUSTE NO TREINO COMPLETO E TESTE FINAL 
###############################################################
# last_fit reaprende a recipe e ajusta o vencedor em training(split).
# Depois prevê em testing(split) e calcula as métricas.
set.seed(123)

workflow_final <- finalize_workflow(
  workflow_radial, melhor_radial
)

ajuste_final <- last_fit(workflow_final, split = split, metrics = metricas)
print(collect_metrics(ajuste_final))


resultado_teste <- collect_predictions(ajuste_final)
matriz_confusao <- conf_mat(
  resultado_teste, truth = Class, estimate = .pred_class
)
print(matriz_confusao)
print(autoplot(matriz_confusao, type = "heatmap"))
print(roc_curve(resultado_teste, truth = Class, .pred_M) |> autoplot())
# Não retunar nem trocar o vencedor após observar esse resultado.

