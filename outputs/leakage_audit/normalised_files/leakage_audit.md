# HalluRE-Med detection-track leakage audit

## render_mode = `legacy`

Instances: 24054, positive prior 0.7339

| Rule | Acc. | F1 | Bal. acc. |
|---|---|---|---|
| always_hallucinated | 0.7339 | 0.8465 | 0.5 |
| role_rule (hallucinated iff any role non-empty) | 0.7339 | 0.8465 | 0.5 |
| NON_rule (hallucinated iff no NON shown) | 0.8618 | 0.914 | 0.7404 |
| empty_rule (clean iff no relations shown) | 0.7339 | 0.8465 | 0.5 |
| context_rule (hallucinated iff context non-empty) | 0.7339 | 0.8465 | 0.5 |

| Binary classifier | Features | ROC-AUC | Bal. acc. |
|---|---|---|---|
| logistic_regression | format | 0.7397 | 0.7404 |
| gradient_boosting | format | 0.7403 | 0.7404 |
| logistic_regression | structure | 0.8457 | 0.7595 |
| gradient_boosting | structure | 0.8936 | 0.7818 |

| Type classifier | Features | Macro-F1 | Bal. acc. |
|---|---|---|---|
| logistic_regression | format | 0.101 | 0.25 |
| gradient_boosting | format | 0.1648 | 0.2501 |
| majority_class_reference | format | 0.1151 |  |
| stratified_chance_reference | format | 0.2432 |  |
| logistic_regression | structure | 0.3825 | 0.4098 |
| gradient_boosting | structure | 0.4519 | 0.486 |
| majority_class_reference | structure | 0.1151 |  |
| stratified_chance_reference | structure | 0.2432 |  |

## render_mode = `canonical`

Instances: 24054, positive prior 0.7339

| Rule | Acc. | F1 | Bal. acc. |
|---|---|---|---|
| always_hallucinated | 0.7339 | 0.8465 | 0.5 |
| role_rule (hallucinated iff any role non-empty) | 0.7973 | 0.8787 | 0.6191 |
| NON_rule (hallucinated iff no NON shown) | 0.7339 | 0.8465 | 0.5 |
| empty_rule (clean iff no relations shown) | 0.7973 | 0.8787 | 0.6191 |
| context_rule (hallucinated iff context non-empty) | 0.7339 | 0.8465 | 0.5 |

| Binary classifier | Features | ROC-AUC | Bal. acc. |
|---|---|---|---|
| logistic_regression | format | 0.6179 | 0.6191 |
| gradient_boosting | format | 0.618 | 0.6191 |
| logistic_regression | structure | 0.6758 | 0.6386 |
| gradient_boosting | structure | 0.7415 | 0.6625 |

| Type classifier | Features | Macro-F1 | Bal. acc. |
|---|---|---|---|
| logistic_regression | format | 0.101 | 0.25 |
| gradient_boosting | format | 0.1648 | 0.2501 |
| majority_class_reference | format | 0.1151 |  |
| stratified_chance_reference | format | 0.2432 |  |
| logistic_regression | structure | 0.3825 | 0.4098 |
| gradient_boosting | structure | 0.4548 | 0.4892 |
| majority_class_reference | structure | 0.1151 |  |
| stratified_chance_reference | structure | 0.2432 |  |
