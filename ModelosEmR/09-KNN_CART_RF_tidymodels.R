###############################################################
# FUNDAMENTOS DE APRENDIZADO DE MÁQUINA
# KNN, CART e Random Forest: tuning com validação cruzada
# Dados: Sonar (mlbench), 208 observações e 60 preditores
# Resposta: Class; M = mina (positiva), R = rocha (negativa)
###############################################################

# install.packages(c("tidymodels", "mlbench", "kknn", "rpart", "ranger", "rpart.plot", "vip"))
library(tidymodels)
library(mlbench)
tidymodels_prefer()
set.seed(123)

###############################################################
# 1. DADOS E DIVISÃO TREINO / TESTE
###############################################################
data("Sonar", package = "mlbench")
dados <- Sonar |>
  select(Class, everything()) |>
  mutate(Class = factor(Class, levels = c("M", "R")))


split <- initial_split(dados, prop = 0.80, strata = Class)
treino <- training(split)
dim(treino)
count(treino, Class)


###############################################################
# 2. VALIDAÇÃO CRUZADA NO TREINO
###############################################################

# Separação dos folds
set.seed(123)
folds <- vfold_cv(treino, v = 5, strata = Class)
folds
folds$splits

# Receita de cada modelo
recipe_arvores <- recipe(Class ~ ., data = treino)
recipe_knn <- recipe_arvores |>
  step_zv(all_predictors()) |> # zero variance filter
  step_normalize(all_numeric_predictors()) # padronização


###############################################################
# 3. KNN
###############################################################

# KNN com distância euclidiana e pesos iguais (rectangular).
modelo_knn <- nearest_neighbor(
  neighbors = tune(), weight_func = "rectangular", dist_power = 2) |>
  set_engine("kknn") |>
  set_mode("classification")

# workflow
workflow_knn <- workflow() |>
  add_recipe(recipe_knn) |>
  add_model(modelo_knn)

# Escolha da métrica: Critério definido antes do tuning - maior AUC média na CV.
metricas <- metric_set(roc_auc, accuracy)
controle <- control_grid(save_pred = F, allow_par = FALSE)

# Grid + tuning
grid_knn <- tibble(neighbors = c(1, 3, 5, 9, 15, 25))

tuning_knn <- tune_grid(
  workflow_knn, 
  resamples = folds, 
  grid = grid_knn,
  metrics = metricas, 
  control = controle
)

# Resultados dos folds
collect_metrics(tuning_knn, summarize = FALSE)
collect_metrics(tuning_knn)
show_best(tuning_knn, metric = "roc_auc", n = 6)
autoplot(tuning_knn)

melhor_knn <- select_best(tuning_knn, metric = "roc_auc")
melhor_knn


###############################################################
# 4. CART
###############################################################
# CART usando impureza Gini (Brier score)
# cost_complexity (cp): controla quantos % uma divisão precisa melhorar 
#                       o ajuste para justificar uma árvore maior.

# Modelo CART
modelo_cart <- decision_tree(
  cost_complexity = tune(), tree_depth = 8L, min_n = 10L) |>
  set_engine("rpart") |>
  set_mode("classification")

# Workflow
workflow_cart <- workflow() |>
  add_recipe(recipe_arvores) |>
  add_model(modelo_cart)


# Grid + tuning
grid_cart <- tibble(cost_complexity = c(0, 0.001, 0.01, 0.05, 0.10))

tuning_cart <- tune_grid(
  workflow_cart, 
  resamples = folds, 
  grid = grid_cart,
  metrics = metricas, 
  control = controle
)

# Resultados dos folds
collect_metrics(tuning_cart, summarize = FALSE)
collect_metrics(tuning_cart, type="wide")
show_best(tuning_cart, metric = "roc_auc", n = 5)
melhor_cart <- select_best(tuning_cart, metric = "roc_auc")
melhor_cart


# Após escolha do hiperparâmetro, ajuste apenas no treino completo.
fit_cart <- workflow_cart |>
  finalize_workflow(tibble(cost_complexity = 0.01)) |>
  fit(data = treino)


# Visualização
extract_cart <- extract_fit_engine(fit_cart)

rpart.plot::rpart.plot(extract_cart, extra = 104, roundint = FALSE)

importancia <- extract_cart$variable.importance
importancia

vip::vip(extract_cart, num_features = 10)
# O rpart soma, para cada variável, o ganho de impureza dos cortes em que ela foi usada.



###############################################################
# 5. RANDOM FOREST
###############################################################

# Modelo RF
modelo_rf <- rand_forest(mtry = tune(), trees = 300L, min_n = 10L) |>
  set_engine("ranger") |>
  set_mode("classification")


# Workflow
workflow_rf <- workflow() |>
  add_recipe(recipe_arvores) |>
  add_model(modelo_rf)


# Grid + tuning
grid_rf <- tibble(mtry = c(3L, 8L, 15L, 20L, 60L))

set.seed(123)
tuning_rf <- tune_grid(
  workflow_rf, 
  resamples = folds, 
  grid = grid_rf,
  metrics = metricas, 
  control = controle
)


# Resultados dos folds
collect_metrics(tuning_rf, type="wide")
show_best(tuning_rf, metric = "roc_auc", n = 4)
melhor_rf <- select_best(tuning_rf, metric = "roc_auc")
melhor_rf


###############################################################
# 6. COMPARAÇÃO E ESCOLHA SEM ABRIR O TESTE
###############################################################
# O teste mede o desempenho DEPOIS que tanto o método quanto o hiperparâmetro já foram escolhidos.
# Comparamos os três métodos pela MESMA CV, não OOB contra CV.

# Melhor configuração de cada método, segundo o mesmo critério.
comparacao_cv <- bind_rows(
  show_best(tuning_knn, metric = "roc_auc", n = 1) |>
    mutate(Modelo = "KNN"),
  
  collect_metrics(tuning_cart) |>
    filter(.metric == "roc_auc", near(cost_complexity, 0.01)) |>
    mutate(Modelo = "CART"),
  
  collect_metrics(tuning_rf) |>
    filter(.metric == "roc_auc", mtry == 8) |>
    mutate(Modelo = "RF")
) |>
  select(Modelo, mean, std_err) |>
  arrange(desc(mean), Modelo)

print(comparacao_cv)


# Melhor modelo
modelo_escolhido <- comparacao_cv$Modelo[1]

workflow_final <- workflow_rf |> 
  finalize_workflow(tibble(mtry = 8))

ajuste <- workflow_final |>
  fit(data = treino)


extract_fit_engine(ajuste)$prediction.error # Brier score OOB


# Alternativa: usar CV aninhada para estimar, para cada método, o desempenho de todo o processo de tuning.
# rsample::nested_cv() monta os folds
# nestedtune::nested_tune_grid() usa esses folds para:
#     1. escolher o hiperparâmetro na CV interna, 
#     2. reajustar o modelo e calcular a AUC na validação externa. 




###############################################################
# 7. DESEMPENHO FINAL - Conjunto de teste
###############################################################
# last_fit: ajusta o workflow em training(split), prevê em testing(split) e calcula as métricas
# last_fit reaprende também a padronização usando apenas o treino.
set.seed(123)
ajuste_final <- last_fit(workflow_final, split = split, metrics = metricas)
print(collect_metrics(ajuste_final))


resultado_teste <- collect_predictions(ajuste_final)

matriz_confusao <- conf_mat(
  resultado_teste, truth = Class, estimate = .pred_class
)
print(matriz_confusao)
print(autoplot(matriz_confusao, type = "heatmap"))


