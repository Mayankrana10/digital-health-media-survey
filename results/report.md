# Analysis report

> **Synthetic data.** These numbers come from the synthetic dataset, which matches the thesis' published frequencies but not its individual answers. They demonstrate the pipeline; they are not study results.

Respondents: **152**. High future-use intent (Q24 = 4 or 5): **70** (46.1%).

## 1. Reliability of the perception scale (Q16-Q21)

Cronbach's alpha = **0.57** across six items. Values of 0.70 or more are
usually read as acceptable internal consistency.

## 2. Who intends to use digital health services? (logistic regression)

Outcome: high intent (Q24 >= 4). Model as in thesis section 4.6.1.
n = 152, likelihood-ratio chi-square = 4.33 (p = 0.228),
McFadden R2 = 0.021.

| predictor | coef | odds_ratio | or_ci_low | or_ci_high | p |
| --- | --- | --- | --- | --- | --- |
| trust | 0.016 | 1.016 | 0.684 | 1.511 | 0.936 |
| informative | 0.512 | 1.668 | 1.018 | 2.735 | 0.042 |
| health_engagement | 0.050 | 1.051 | 0.718 | 1.538 | 0.798 |

![Odds ratios](figures/odds_ratios.png)

## 3. Does trust differ by age or education? (ANOVA)

| factor | F | p | eta_squared | kruskal_p |
| --- | --- | --- | --- | --- |
| age_group | 1.038 | 0.398 | 0.034 | 0.436 |
| education | 3.183 | 0.044 | 0.041 | 0.066 |

## 4. Correlations (Holm-adjusted p-values)

| pair | n | pearson_r | pearson_p_holm | spearman_rho | spearman_p_holm |
| --- | --- | --- | --- | --- | --- |
| trust ~ informative | 152 | 0.037 | 1.000 | 0.068 | 1.000 |
| trust ~ future_use | 152 | 0.081 | 0.964 | 0.063 | 1.000 |
| health_engagement ~ future_use | 152 | -0.041 | 1.000 | -0.010 | 1.000 |
| informative ~ future_use | 152 | 0.289 | 0.001 | 0.246 | 0.009 |

![Correlations](figures/correlations.png)

## 5. High intent by group (chi-square)

| factor | chi2 | dof | p_holm | cramers_v | cells_expected_below_5 |
| --- | --- | --- | --- | --- | --- |
| education | 3.088 | 2 | 1.000 | 0.143 | 0 |
| area | 0.932 | 2 | 1.000 | 0.078 | 0 |
| gender | 0.236 | 1 | 1.000 | 0.039 | 0 |
| dh_encountered | 2.122 | 2 | 1.000 | 0.118 | 0 |
| sought_info | 0.953 | 2 | 1.000 | 0.079 | 0 |
| used_service | 3.049 | 2 | 1.000 | 0.142 | 2 |

Cells with expected counts below 5 make the chi-square approximation less
reliable; read those rows with care.

## 6. Comparison with the values reported in the thesis

| test | thesis_value | thesis_p | this_run_value | this_run_p |
| --- | --- | --- | --- | --- |
| logit coef: trust | -0.183 | 0.387 | 0.016 | 0.936 |
| logit coef: informative | 0.694 | 0.009 | 0.512 | 0.042 |
| logit coef: health_engagement | -0.072 | 0.724 | 0.050 | 0.798 |
| ANOVA F: trust by age_group | 0.277 | 0.925 | 1.038 | 0.398 |
| ANOVA F: trust by education | 0.362 | 0.781 | 3.183 | 0.044 |
| Pearson r: trust ~ informative | 0.177 | 0.029 | 0.037 | 0.653 |
| Pearson r: trust ~ future_use | 0.040 | 0.625 | 0.081 | 0.321 |
| Pearson r: health_engagement ~ future_use | -0.005 | 0.950 | -0.041 | 0.616 |
| Pearson r: informative ~ future_use | 0.303 | 0.001 | 0.289 | 0.000 |

## 7. Answer distributions

![Likert items](figures/likert_items.png)
