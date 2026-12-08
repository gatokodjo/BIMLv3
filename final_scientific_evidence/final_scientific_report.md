# BIMLv3 — Final Scientific Evidence Report

## 1. Research objective

To investigate whether biological equation constraints
improve annual malaria incidence forecasting, geographical
generalization and learning under limited training-data
availability.

## 2. Dataset and experimental design

The study uses annual malaria incidence and daily
environmental forcing from 45 countries covering 2000–2023.

The forecasting task is retrospective rolling one-year-ahead
prediction, using historical incidence and environmental
forcing available at the forecast origin.

The final experiments comprise:

- 40-country training: 720 country-year observations.
- 18-country training: 324 country-year observations.
- 9-country training: 162 country-year observations.
- Two matched neural model families.
- Five random seeds per model and training condition.
- Thirty final model configurations.
- Common temporal test: 120 country-year observations.
- External geographical test: 15 country-year observations.
- Independent test period: 2021–2023.
- Total independent predictions: 4,050.

BIMLv3 incorporates a biological residual loss with a frozen
weight of 10. The matched neural network uses a biological
loss weight of zero.

## 3. Independent predictive performance

BIMLv3 achieves lower mean MAE in
4 of six aggregate test conditions.

### Full training condition

With 40 training countries, external geographical MAE
decreases from 5.7350
to 4.8990, corresponding to an
improvement of 14.58%.

The geographical improvement is not statistically
significant after Holm correction
(adjusted p = 0.5625).

Temporal MAE improves by
2.59%.

### Intermediate training-data condition

With 18 training countries, geographical MAE deteriorates
by 54.01% and
common temporal MAE deteriorates by
3.93%.

This condition demonstrates that biological regularization
does not provide universal predictive benefits.

### Severe training-data scarcity

With nine training countries, corresponding to 22.5% of
full training observations, common temporal MAE decreases
from 12.4478
to 11.8070.

The relative improvement is
5.15%, with a
95% country-cluster bootstrap interval of
[2.57%,
8.19%].

The paired sign-flip test gives a Holm-adjusted
p-value of 0.0012.

External geographical MAE improves by
4.38%, but this
improvement is not statistically significant.

## 4. Seen and unseen country performance

For the nine-country model, MAE improves by
1.16% in
training countries and by
6.80% in
31 development countries excluded from final refitting.

The latter subgroup accounts for
93.44% of the aggregate
common temporal MAE difference.

This is a descriptive arithmetic decomposition.
The development-unseen subgroup is not equivalent
to the fully external geographical test.

## 5. Biological consistency

Biological residual losses decrease in
6 of six independent
evaluation conditions.

The observed residual reductions range from
45.84% to
99.89%.

The 18-country condition demonstrates that substantial
improvement in equation consistency can coexist with
predictive deterioration.

Therefore, equation consistency and predictive accuracy
must be evaluated as distinct scientific outcomes.

## 6. Geographical robustness

The full-training geographical improvement remains
positive in all five country-exclusion experiments.

The improvement ranges from
9.71% to
18.64%.

These experiments exclude countries from evaluation
without retraining the models.

## 7. Training stability

The final configurations include 7
initialization-only runs.

All five seeds are retained in the primary results.
Trained-only comparisons are reported separately as
secondary descriptive sensitivity analyses.

The model families received different validation-selected
optimizer budgets. Their comparison therefore concerns
the complete optimized learning procedures.

## 8. Main scientific conclusion

Biological equation constraints consistently improve
agreement with the prescribed governing equations.

Their predictive contribution is conditional on the
training configuration and evaluation setting.

The strongest statistical evidence is observed in the
nine-country common temporal test, while the full-training
model demonstrates a descriptive geographical advantage
that remains positive under individual country exclusion.

The intermediate training-data condition demonstrates
that improved biological consistency does not guarantee
improved predictive performance.

The findings support conditional predictive benefits of
biologically informed learning rather than universal
predictive superiority.

## 9. Publication outputs

- Nine publication figures.
- Thirty-six figure files.
- Nine verified 600 DPI RGB TIFF files.
- Ten publication tables.
- Statistical uncertainty and robustness analyses.
- Scientific claims and limitations registers.
- Reproducibility manifest.

No independent test-based optimization was performed
during final evidence consolidation.