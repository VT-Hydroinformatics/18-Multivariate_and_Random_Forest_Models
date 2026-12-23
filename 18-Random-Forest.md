# Chapter 18: Multivariate Models and Random Forest
JP Gannon
2026-12-23

# Multivariate Models and Random Forest

## Introduction

<https://github.com/VT-Hydroinformatics/18-Multivariate_and_Random_Forest_Models>

*Goals for this chapter:*

- Explain how data-driven models differ from process-based models like
  HBV
- Fit a multiple linear regression and test it on new data
- Describe how a regression tree works, and how many trees make a random
  forest
- Fit a random forest with the ranger package and interpret it
- Recognize situations where a random forest will mislead you

## Reading for this section

- Addor et al. (2018), *A ranking of hydrological signatures based on
  their predictability in space*: <https://ueaeprints.uea.ac.uk/68270/>

## Questions for today:

- *Can we predict how a watershed behaves from its climate, topography,
  soils, and vegetation?*
- *How do we know if a model is actually good?*
- *What is a random forest, and when is it worth using instead of a
  regression?*

In the last two chapters we used HBV, which is a **process-based**
model. That model and other process based models rely on a perceptual
understanding of how a system works. We calibrated the parameters of
that model to make that perceptual understanding fit the data.

In this chapter we will explore **data-driven** models. These models
don’t rely on any kind of process understanding! We just feed them a
bunch of data and they produce a model that best reproduces the target
variable. Just like process based models they can be wrong, and useful.

What do you think we gain by not informing the model with processes?
What do we give up by doing that? What would happen if we didn’t feed
the model data that was crucial to predicting our target variable?

We will use a few new packages for this chapter. ranger fits random
forests and rpart.plot will allow us to visualize regression trees.
There are two new packages this time. ranger fits random forests and
rpart.plot draws regression trees. rpart makes single regression trees,
and the maps package will give us state outlines for visualization.

``` r
#install.packages(c("ranger", "rpart.plot", "maps"))
library(tidyverse)
library(patchwork)
library(ranger)     #random forests
library(rpart)      #single regression trees
library(rpart.plot) #for drawing trees

theme_set(theme_classic())
```

## The data: CAMELS

\*\*\*\*Stopped writing\*\*\*\* We will use the CAMELS dataset, which
has attributes for 671 watersheds across the contiguous US that have
minimal human impact. Each row is one watershed. The original data come
in several tables, which have already been joined together by gauge_id
for you.

Note that we read in gauge_id and huc_02 as characters. Why? What would
happen to a gauge ID that starts with zero if we didn’t?

``` r
camels <- read_csv("camels_attributes.csv",
                   col_types = cols(gauge_id = "c", huc_02 = "c"))

dim(camels)
```

    [1] 671  60

The thing we want to predict is called the **response**. We will start
with baseflow_index, the fraction of streamflow that is baseflow. A
value near 1 means flow is steady and mostly fed by groundwater and
other slow pathways. A value near 0 means most of the flow is quick
runoff from storms. Think back to the storages in HBV: which ones would
produce a high baseflow index?

The things we use to make the prediction are the **predictors**. We will
use 21 of them:

| Type | Columns |
|----|----|
| Topography | elev_mean, slope_mean, area_gages2 |
| Climate | p_mean, pet_mean, p_seasonality, frac_snow, aridity, high_prec_freq, low_prec_freq |
| Vegetation | frac_forest, lai_max, gvf_max |
| Soil | soil_depth_pelletier, soil_porosity, soil_conductivity, max_water_content, sand_frac, clay_frac |
| Geology | carbonate_rocks_frac, geol_permeability |

Aridity is potential evapotranspiration divided by precipitation, so
bigger numbers are drier. lai_max is maximum leaf area index and gvf_max
is maximum green vegetation fraction. high_prec_freq and low_prec_freq
are the number of high precipitation days and dry days per year.

Below we save the predictor names as a vector so we don’t have to type
them over and over. Then we make a smaller dataset with just what we
need, and drop rows with missing values.

``` r
predictors <- c("elev_mean", "slope_mean", "area_gages2",
                "p_mean", "pet_mean", "p_seasonality", "frac_snow",
                "aridity", "high_prec_freq", "low_prec_freq",
                "frac_forest", "lai_max", "gvf_max",
                "soil_depth_pelletier", "soil_porosity", "soil_conductivity",
                "max_water_content", "sand_frac", "clay_frac",
                "carbonate_rocks_frac", "geol_permeability")

bfi <- camels |>
  select(baseflow_index, all_of(predictors)) |>
  drop_na()

nrow(bfi)
```

    [1] 671

### Look at the data first

Before modeling anything, make a map. Where is the baseflow index
highest and lowest? Do you have a guess about why?

``` r
camels |>
  drop_na(baseflow_index) |>
  ggplot(aes(gauge_lon, gauge_lat, color = baseflow_index)) +
  borders("state", colour = "grey80") +
  geom_point() +
  scale_color_viridis_c() +
  coord_quickmap() +
  labs(x = NULL, y = NULL, color = "baseflow index")
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-4-1.png)

Next, let’s see how the predictors relate to one another. The plot below
shows the correlation between each pair. Dark red and dark blue squares
are pairs of variables that carry a lot of the same information.
Remember this plot, because it will cause us trouble later.

``` r
bfi |>
  select(all_of(predictors)) |>
  cor() |>
  as_tibble(rownames = "var1") |>
  pivot_longer(-var1, names_to = "var2", values_to = "r") |>
  ggplot(aes(var1, var2, fill = r)) +
  geom_tile() +
  scale_fill_gradient2(low = "darkblue", mid = "white", high = "darkred",
                       limits = c(-1, 1)) +
  labs(x = NULL, y = NULL) +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5))
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-5-1.png)

## A fair test: training and testing data

When we calibrated HBV, we picked the parameters that gave the best NSE
and then reported that same NSE. That is a bit like giving students the
answer key and then being impressed with their test scores.

A flexible enough model can memorize the data it was built with,
including all the noise. This is called **overfitting**. An overfit
model looks great on the data it has seen and does poorly on anything
new.

To check for this, we split our data:

- **Training data** (75% here): used to build the model
- **Testing data** (25% here): locked away, and only used to see how
  well the model does

We use set.seed() so we get the same “random” split every time we run
the code.

``` r
set.seed(42)

train_rows <- sample(nrow(bfi), size = round(0.75 * nrow(bfi)))

train <- bfi[train_rows, ]
test  <- bfi[-train_rows, ]

nrow(train)
```

    [1] 503

``` r
nrow(test)
```

    [1] 168

We also need to measure how well a model does. We will write functions
for two measures:

- **RMSE** (root mean squared error): the typical size of an error, in
  the units of the response. Lower is better.
- **R²**: how much better the model is than just guessing the mean every
  time. 1 is perfect, 0 is no better than the mean, and it can be
  negative if the model is worse than the mean.

Look carefully at the R² function. Where have you seen this equation
before?

``` r
rmse <- function(obs, pred) {
  sqrt(mean((obs - pred)^2))
}

r2 <- function(obs, pred) {
  1 - sum((obs - pred)^2) / sum((obs - mean(obs))^2)
}
```

That’s right, it’s the Nash-Sutcliffe efficiency!

## Multiple linear regression

Start with the simplest reasonable model. If a fancy model can’t beat
it, we don’t need the fancy model.

A linear regression with one predictor is a line: y = b0 + b1\*x.
Multiple linear regression just adds more predictors, each with its own
coefficient:

y = b0 + b1\*x1 + b2\*x2 + b3\*x3 …

In R, the formula `baseflow_index ~ .` means “predict baseflow_index
using every other column.”

``` r
bfi_lm <- lm(baseflow_index ~ ., data = train)

lm_train_pred <- predict(bfi_lm, train)
lm_test_pred  <- predict(bfi_lm, test)

r2(train$baseflow_index, lm_train_pred)
```

    [1] 0.4033094

``` r
r2(test$baseflow_index, lm_test_pred)
```

    [1] 0.3769341

``` r
rmse(test$baseflow_index, lm_test_pred)
```

    [1] 0.1316906

Let’s plot predicted against observed for the test data, along with the
residuals (observed - predicted). If the model is good, points should
fall along the 1:1 line in the first plot, and the second plot should be
a shapeless cloud around zero.

Do you see any patterns in the residuals? What does that tell you about
using a linear model here?

``` r
lm_results <- tibble(obs = test$baseflow_index, pred = lm_test_pred)

p1 <- ggplot(lm_results, aes(obs, pred)) +
  geom_point(alpha = 0.6) +
  geom_abline(color = "red") +
  labs(x = "Observed baseflow index", y = "Predicted baseflow index")

p2 <- ggplot(lm_results, aes(pred, obs - pred)) +
  geom_point(alpha = 0.6) +
  geom_hline(yintercept = 0, color = "red") +
  labs(x = "Predicted baseflow index", y = "Residual")

p1 + p2
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-9-1.png)

### The trouble with correlated predictors

One nice thing about regression is that you can read the coefficients.
But be careful. When predictors are correlated, the model can’t tell
which one deserves the credit, and the coefficients become unstable.

Below we fit the model with and without elev_mean, which is highly
correlated with frac_snow (the fraction of precipitation that falls as
snow). What happened to the frac_snow coefficient? How much did the
model’s performance change?

``` r
bfi_lm_noelev <- lm(baseflow_index ~ . - elev_mean, data = train)

coef(bfi_lm)["frac_snow"]
```

      frac_snow 
    -0.04609033 

``` r
coef(bfi_lm_noelev)["frac_snow"]
```

    frac_snow 
    0.1280011 

``` r
r2(test$baseflow_index, predict(bfi_lm, test))
```

    [1] 0.3769341

``` r
r2(test$baseflow_index, predict(bfi_lm_noelev, test))
```

    [1] 0.3600326

## Other multivariate approaches

Regression and random forest are two options of many. Here are some
others you will run into.

| Approach | What it’s good for | Watch out for |
|----|----|----|
| Multiple linear regression | Simple, readable baseline | Assumes straight-line relationships |
| Generalized additive model (GAM) | Smooth curved relationships you can still plot and read | You have to specify interactions yourself |
| PCA and clustering | Simplifying many variables or grouping similar sites | There is no response, so they don’t predict anything |
| Single regression tree | Easy to draw and explain | Overfits, and changes a lot with small changes in data |
| Random forest | Curves, thresholds, and interactions with little tuning | Can’t extrapolate, harder to interpret |
| Boosted trees | Often very accurate on tabular data | More settings to tune, easier to overfit |
| Neural networks (e.g. LSTM) | Large datasets, long time series, images | Need a lot of data, hard to interpret |

Why might a hydrologist expect thresholds and interactions to matter?
Can you think of an example?

## Regression trees

A random forest is made of regression trees, so we need to understand
those first.

A regression tree makes predictions by asking a series of yes or no
questions, like “is less than 20% of precipitation snow?” Each question
splits the data into two groups. At the end, the prediction is just the
mean of the training data in the group you land in.

### One split

How does the tree choose the question? It tries every possible split and
keeps the one that makes the two groups as internally similar as
possible. We measure that by adding up the squared differences between
each value and its group’s mean (sum of squared errors, or SSE).

Let’s do it for one predictor, frac_snow. **Before running the code**,
look at this plot and decide where you would put a vertical line to
split the data into two groups.

``` r
ggplot(train, aes(frac_snow, baseflow_index)) +
  geom_point(alpha = 0.5)
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-11-1.png)

Now we will use a for loop to try a bunch of splits and calculate the
SSE for each.

``` r
#possible places to split
splits <- seq(0.01, 0.8, by = 0.01)

#blank vector to fill in
SSE <- rep(NA, length(splits))

for(i in 1:length(splits)){
  left  <- train$baseflow_index[train$frac_snow < splits[i]]
  right <- train$baseflow_index[train$frac_snow >= splits[i]]

  SSE[i] <- sum((left - mean(left))^2) + sum((right - mean(right))^2)
}

best_split <- splits[which.min(SSE)]
best_split
```

    [1] 0.22

``` r
left_mean  <- mean(train$baseflow_index[train$frac_snow < best_split])
right_mean <- mean(train$baseflow_index[train$frac_snow >= best_split])

p1 <- ggplot(tibble(splits, SSE), aes(splits, SSE)) +
  geom_line() +
  geom_vline(xintercept = best_split, color = "red") +
  labs(x = "frac_snow split")

p2 <- ggplot(train, aes(frac_snow, baseflow_index)) +
  geom_point(alpha = 0.3) +
  geom_vline(xintercept = best_split, color = "red") +
  annotate("segment", x = min(train$frac_snow), xend = best_split,
           y = left_mean, yend = left_mean, color = "blue", linewidth = 1) +
  annotate("segment", x = best_split, xend = max(train$frac_snow),
           y = right_mean, yend = right_mean, color = "blue", linewidth = 1)

p1 + p2
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-13-1.png)

The blue lines are the predictions from our one-split tree. How close
was your guess? Why might watersheds with more snow have more baseflow?

### A whole tree

A real tree does this for every predictor, picks the best one, and then
repeats the process within each of the two new groups. The rpart
function does this for us. We will limit it to three levels of questions
so we can read it.

In each box, the top number is the prediction and the percent is how
much of the training data ended up there. Follow a path through the
tree. Does it make sense hydrologically?

``` r
small_tree <- rpart(baseflow_index ~ ., data = train,
                    control = rpart.control(maxdepth = 3))

rpart.plot(small_tree)
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-14-1.png)

### Overfitting in action

What if we let the tree keep going until it can’t split anymore?

``` r
big_tree <- rpart(baseflow_index ~ ., data = train,
                  control = rpart.control(cp = 0, minsplit = 2, maxdepth = 30))

#small tree
r2(train$baseflow_index, predict(small_tree, train))
```

    [1] 0.4269048

``` r
r2(test$baseflow_index, predict(small_tree, test))
```

    [1] 0.307598

``` r
#big tree
r2(train$baseflow_index, predict(big_tree, train))
```

    [1] 1

``` r
r2(test$baseflow_index, predict(big_tree, test))
```

    [1] 0.07106629

The big tree is essentially perfect on the training data. How did it do
on the testing data? What did it learn?

## From a tree to a forest

A big tree is flexible, but it memorizes noise. A random forest fixes
this by growing a lot of big trees that are each wrong in different
ways, and averaging them. The errors tend to cancel out and the real
pattern remains.

To make the trees different from one another, a random forest adds
randomness in two places:

1.  **Each tree gets a different random sample of the rows.** The sample
    is the same size as the original data but drawn *with replacement*,
    so some watersheds show up more than once and others not at all.
    This is called a **bootstrap sample**.
2.  **Each split only gets to consider a few randomly chosen
    predictors.** Otherwise the strongest predictor would be at the top
    of every tree, and all the trees would look alike.

## Challenge: Build a forest with a for loop

You already know how to do the first part! Write a for loop that:

1.  Draws a bootstrap sample of the rows in train (hint: sample() with
    replace = TRUE)
2.  Fits a big tree to that sample
3.  Predicts baseflow_index for the test data, and saves the prediction
    as a column in a matrix

Do this for 25 trees, then average the predictions with rowMeans() and
calculate R². How does it compare to a single big tree?

``` r
set.seed(42)

n_trees <- 25

#blank matrix: one row per test watershed, one column per tree
tree_preds <- matrix(NA, nrow = nrow(test), ncol = n_trees)

for(i in 1:n_trees){
  boot_rows <- sample(nrow(train), replace = TRUE)

  one_tree <- rpart(baseflow_index ~ ., data = train[boot_rows, ],
                    control = rpart.control(cp = 0, minsplit = 2, maxdepth = 30))

  tree_preds[, i] <- predict(one_tree, test)
}

#average the trees and check
r2(test$baseflow_index, rowMeans(tree_preds))
```

    [1] 0.6621807

This is called bagging (short for bootstrap aggregating). Add the random
choice of predictors at each split and you have a random forest.

## Fit a random forest with ranger

Now we will let ranger do the work. The most important settings are:

- **num.trees**: how many trees to grow. More is more stable but slower.
  (default 500)
- **mtry**: how many predictors each split gets to choose from. (default
  is the square root of the number of predictors, rounded down)
- **min.node.size**: a group with this many watersheds or fewer won’t be
  split again. Bigger numbers make simpler trees. (default 5 for
  regression)

We also ask for permutation importance, which we will use in a minute.

``` r
bfi_rf <- ranger(baseflow_index ~ ., data = train,
                 num.trees = 500,
                 importance = "permutation",
                 seed = 42)

bfi_rf
```

    Ranger result

    Call:
     ranger(baseflow_index ~ ., data = train, num.trees = 500, importance = "permutation",      seed = 42) 

    Type:                             Regression 
    Number of trees:                  500 
    Sample size:                      503 
    Number of independent variables:  21 
    Mtry:                             4 
    Target node size:                 5 
    Variable importance mode:         permutation 
    Splitrule:                        variance 
    OOB prediction error (MSE):       0.01081802 
    R squared (OOB):                  0.5798468 

Look at the last line of the output. Because each tree only sees some of
the watersheds, we can test each tree on the ones it didn’t see. This is
called **out-of-bag** (OOB) error, and it is a free estimate of how the
model does on new data without ever touching the test data.

To get predictions from a ranger model, you have to add \$predictions to
the end.

``` r
rf_train_pred <- predict(bfi_rf, train)$predictions
rf_test_pred  <- predict(bfi_rf, test)$predictions

bfi_scores <- tibble(
  model = c("Linear regression", "Small tree", "Big tree", "Random forest"),
  train_R2 = c(r2(train$baseflow_index, lm_train_pred),
               r2(train$baseflow_index, predict(small_tree, train)),
               r2(train$baseflow_index, predict(big_tree, train)),
               r2(train$baseflow_index, rf_train_pred)),
  test_R2 = c(r2(test$baseflow_index, lm_test_pred),
              r2(test$baseflow_index, predict(small_tree, test)),
              r2(test$baseflow_index, predict(big_tree, test)),
              r2(test$baseflow_index, rf_test_pred)),
  test_RMSE = c(rmse(test$baseflow_index, lm_test_pred),
                rmse(test$baseflow_index, predict(small_tree, test)),
                rmse(test$baseflow_index, predict(big_tree, test)),
                rmse(test$baseflow_index, rf_test_pred)))

bfi_scores |> mutate(across(where(is.numeric), \(x) round(x, 2)))
```

    # A tibble: 4 × 4
      model             train_R2 test_R2 test_RMSE
      <chr>                <dbl>   <dbl>     <dbl>
    1 Linear regression     0.4     0.38      0.13
    2 Small tree            0.43    0.31      0.14
    3 Big tree              1       0.07      0.16
    4 Random forest         0.93    0.65      0.1 

Which model would you choose? Compare the training R² to the testing R²
for the random forest. Which one should you report? How close was the
out-of-bag R² to the testing R²?

``` r
ggplot(tibble(obs = test$baseflow_index, pred = rf_test_pred), aes(obs, pred)) +
  geom_point(alpha = 0.6) +
  geom_abline(color = "red") +
  labs(x = "Observed baseflow index", y = "Predicted baseflow index")
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-19-1.png)

Where does the model struggle? Look at the watersheds with the highest
and lowest observed values.

### A random forest is not always better

Let’s do the same comparison for mean flow (q_mean, mm/day).

``` r
flow <- camels |>
  select(q_mean, all_of(predictors)) |>
  drop_na()

set.seed(42)
flow_rows  <- sample(nrow(flow), size = round(0.75 * nrow(flow)))
flow_train <- flow[flow_rows, ]
flow_test  <- flow[-flow_rows, ]

flow_lm <- lm(q_mean ~ ., data = flow_train)
flow_rf <- ranger(q_mean ~ ., data = flow_train, seed = 42)

#regression
r2(flow_test$q_mean, predict(flow_lm, flow_test))
```

    [1] 0.9408223

``` r
#random forest
r2(flow_test$q_mean, predict(flow_rf, flow_test)$predictions)
```

    [1] 0.9072392

The two are about the same. Why might mean flow be easy for a linear
model, when the baseflow index isn’t? If you had to explain your mean
flow model to a water manager, which would you use?

## What did the forest learn?

We can’t draw 500 trees and read them, so we need other ways to look
inside.

### Permutation importance

The idea is simple. Take one predictor and shuffle its values, so it is
now garbage. How much worse do the predictions get? If they get a lot
worse, the model was relying on that predictor. If nothing changes, it
wasn’t.

``` r
tibble(variable = names(bfi_rf$variable.importance),
       importance = bfi_rf$variable.importance) |>
  ggplot(aes(importance, fct_reorder(variable, importance))) +
  geom_col() +
  labs(x = "Permutation importance (increase in squared error)", y = NULL)
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-21-1.png)

### Partial dependence

Importance tells us *which* predictors matter, but not *how*. For that
we can use a partial dependence plot. We set frac_snow to the same value
for every watershed, predict, and average the predictions. Then we do it
again for the next value of frac_snow, and so on. Another job for a for
loop!

``` r
snow_values <- seq(quantile(train$frac_snow, 0.05),
                      quantile(train$frac_snow, 0.95),
                      length.out = 40)

avg_pred <- rep(NA, length(snow_values))

for(i in 1:length(snow_values)){
  fake_data <- train
  fake_data$frac_snow <- snow_values[i]

  avg_pred[i] <- mean(predict(bfi_rf, fake_data)$predictions)
}

ggplot(tibble(snow_values, avg_pred), aes(snow_values, avg_pred)) +
  geom_line() +
  labs(x = "Fraction of precipitation as snow", y = "Average predicted baseflow index")
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-22-1.png)

Is this relationship a straight line? What does this tell you about why
the forest did better than the regression?

## Where random forests mislead you

### 1. They can’t extrapolate

Remember that a tree’s prediction is a mean of training data. So a
forest can never predict a value higher than the highest value it was
trained on, or lower than the lowest.

To see this, we will train both models to predict mean flow from
precipitation, but only with watersheds that get less than 4 mm/day.
Then we will predict for all of them.

``` r
dry <- filter(flow, p_mean < 4)

dry_lm <- lm(q_mean ~ p_mean, data = dry)
dry_rf <- ranger(q_mean ~ p_mean, data = dry, min.node.size = 20, seed = 42)

flow |>
  mutate(Regression = predict(dry_lm, flow),
         `Random forest` = predict(dry_rf, flow)$predictions) |>
  pivot_longer(c(Regression, `Random forest`),
               names_to = "model", values_to = "pred") |>
  ggplot(aes(p_mean)) +
  geom_point(aes(y = q_mean), alpha = 0.15) +
  geom_line(aes(y = pred, color = model), linewidth = 1) +
  geom_vline(xintercept = 4, linetype = "dashed") +
  labs(x = "Mean precipitation (mm/day)", y = "Mean flow (mm/day)", color = NULL)
```

![](18-Random-Forest_files/figure-commonmark/unnamed-chunk-23-1.png)

What happens to the right of the dashed line? The regression isn’t right
either, but how do the two models fail differently? Why would this be a
problem if you wanted to use a random forest to predict flow in a
changing climate?

### 2. Correlated predictors share importance

High elevation watersheds get more snow, so frac_snow and elev_mean
carry a lot of the same information. Let’s take frac_snow out and see
what happens.

``` r
bfi_rf_nosnow <- ranger(baseflow_index ~ . - frac_snow, data = train,
                        importance = "permutation", seed = 42)

#out-of-bag R2 with and without frac_snow
bfi_rf$r.squared
```

    [1] 0.5798468

``` r
bfi_rf_nosnow$r.squared
```

    [1] 0.5628723

``` r
#top five predictors with and without frac_snow
sort(bfi_rf$variable.importance, decreasing = TRUE)[1:5]
```

        frac_snow    slope_mean     elev_mean low_prec_freq   frac_forest 
      0.006817593   0.005110366   0.004778963   0.003989781   0.002945751 

``` r
sort(bfi_rf_nosnow$variable.importance, decreasing = TRUE)[1:5]
```

        elev_mean    slope_mean low_prec_freq   frac_forest     clay_frac 
      0.006092296   0.006078988   0.004273300   0.003397147   0.003252225 

We removed the most important predictor and the model barely changed!
Other variables stepped in to cover for it. Which ones? Does this mean
snow doesn’t matter?

The importance scores tell you what *this model* used. They do not tell
you what *causes* a watershed to have a lot of baseflow. For more on
this problem see [Strobl et
al. (2008)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2491635/).

### 3. Neighbors make the test too easy

Watersheds near each other tend to be similar. With a random split,
almost every test watershed has a close neighbor in the training data.
That’s fine if you want to fill in gaps between gauges, but not if you
want to predict somewhere new.

A harder test is to leave out a whole region. huc_02 is the major river
basin each watershed is in, and there are 18 of them. We will loop
through them, each time training on the other 17 and predicting the one
we left out.

``` r
regional <- camels |>
  select(huc_02, baseflow_index, all_of(predictors)) |>
  drop_na()

#blank vector to fill in
region_pred <- rep(NA, nrow(regional))

for(h in unique(regional$huc_02)){
  held_out <- regional$huc_02 == h

  region_rf <- ranger(baseflow_index ~ . - huc_02,
                      data = regional[!held_out, ], seed = 42)

  region_pred[held_out] <- predict(region_rf, regional[held_out, ])$predictions
}

#random split: testing and out-of-bag
r2(test$baseflow_index, rf_test_pred)
```

    [1] 0.6525421

``` r
bfi_rf$r.squared
```

    [1] 0.5798468

``` r
#leaving out whole regions
r2(regional$baseflow_index, region_pred)
```

    [1] 0.3411113

Which of these numbers would you give someone who wants to use your
model in a region with no gauges? For more on this see [Meyer et
al. (2019)](https://arxiv.org/abs/1908.07805).

# ACTIVITY: Random Forest

Address each of the questions in the code chunk below and/or by typing
outside the chunk (for written answers). Problems 1 and 8 are done on
paper.

Your group will be assigned one of these flow characteristics to
predict:

| Column | What it is |
|----|----|
| q5 | Low flow: the flow exceeded 95% of the time (mm/day) |
| runoff_ratio | Fraction of precipitation that becomes streamflow |
| low_q_freq | Days per year with low flow (less than 0.2 times the mean) |
| high_q_freq | Days per year with high flow (more than 9 times the median) |
| hfd_mean | Day of the water year when half of the year’s flow has passed the gauge |

## Problem 1 (on paper)

**Before you run any code**, write down the three predictors you think
will be most important for your flow characteristic. For each, explain
the hydrologic process behind your choice and sketch the shape you
expect the relationship to have.

## Problem 2

Load the libraries and data. Make a map of your flow characteristic and
describe any patterns you see.

## Problem 3

Create a dataset with your response and your predictors, drop missing
values, and split it into 75% training and 25% testing data.

There are several columns in the camels data that you should NOT use as
predictors, even though they would make your model look great. Name two
of them and explain why using them would be a problem.

## Problem 4

Fit a multiple linear regression to the training data. Report R² and
RMSE for the training and testing data.

## Problem 5

Fit a random forest with the default settings. Report the training,
out-of-bag, and testing R². Which of these three would you ignore, and
why? Did the forest beat the regression? Was it by enough to be worth
it?

## Problem 6

Use for loops to explore the settings, and plot the out-of-bag R² for
each:

- mtry from 1 to 21
- min.node.size of 1, 5, 10, 20, 50, and 100
- num.trees of 10, 25, 50, 100, 250, 500, and 1000

Which setting mattered the most? Why are we using the out-of-bag R² for
this, and not the testing R²?

## Problem 7

1.  Plot the permutation importance. How does it compare to your
    prediction in Problem 1?
2.  Make a partial dependence plot for your top predictor. Does the
    shape match your sketch?
3.  Remove your top predictor and fit the model again. What happened to
    the out-of-bag R² and the importance of the other predictors?
    Explain why.
4.  Test your model by leaving out whole regions (huc_02), as we did
    above. How does it compare to your random split?

## Problem 8 (on paper)

Make a map of the errors (observed - predicted) from Problem 7d and use
it to answer the following:

A colleague wants to use your model to estimate your flow characteristic
at a site with no gauge. Would you recommend it? In which parts of the
country would you trust it the most and the least? Support your answer
with at least two pieces of evidence from your results, and suggest one
watershed characteristic that isn’t in the dataset that might improve
the model.

# Data and references

CAMELS data are available under a CC BY 4.0 license from
<https://zenodo.org/records/15529996>. The file used here joins the
attribute tables by gauge_id.

- Addor, N., Newman, A. J., Mizukami, N., and Clark, M. P. (2017). The
  CAMELS data set: catchment attributes and meteorology for large-sample
  studies. *Hydrology and Earth System Sciences*, 21, 5293–5313.
  <https://doi.org/10.5194/hess-21-5293-2017>
- Addor, N., Nearing, G., Prieto, C., Newman, A. J., Le Vine, N., and
  Clark, M. P. (2018). A ranking of hydrological signatures based on
  their predictability in space. *Water Resources Research*, 54,
  8792–8812.
- Meyer, H., et al. (2019). Importance of spatial predictor variable
  selection in machine learning applications. *Ecological Modelling*,
  411, 108815. <https://arxiv.org/abs/1908.07805>
- Strobl, C., et al. (2008). Conditional variable importance for random
  forests. *BMC Bioinformatics*, 9, 307.
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2491635/>
