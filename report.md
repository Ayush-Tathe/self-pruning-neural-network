# Self-Pruning Neural Network

## Why L1 causes sparsity
L1 regularization penalizes the magnitude of gate values, pushing many towards zero. Since gates control whether weights are active, this results in pruning.

---

## Results

| Lambda | Accuracy | Sparsity |
|--------|----------|----------|
| 1e-3   | 45.00%   | 13.96%   |
| 1e-2   | 29.44%   | 14.00%   |
| 1e-1   | 10.00%   | 13.98%   |

---

## Observation

As lambda increases:
- Accuracy decreases significantly
- Sparsity increases initially but stabilizes around ~14%

This indicates a trade-off between model performance and sparsity. Excessive regularization reduces accuracy without significantly improving sparsity.

---