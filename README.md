# MNIST Digit Classifier

A pluggable MNIST digit classifier with a single prediction API:

```python
from digit_classifier import DigitClassifier

classifier = DigitClassifier("cnn")  # "cnn", "rf", or "rand"
digit = classifier.predict(image)     # 28x28x1 image -> integer 0-9
```

## Algorithms

- `cnn`: PyTorch CNN adapter. Supply a trained PyTorch model with `model=...`; otherwise an untrained default CNN is used.
- `rf`: scikit-learn Random Forest adapter. Supply a fitted estimator with `model=...`; otherwise a fitted fallback classifier is used.
- `rand`: uniformly random digit from 0–9. Use `random_seed=...` for reproducible results.

`DigitClassificationInterface` defines the common `predict(image)` contract. New models should implement this interface.

Training is intentionally not implemented. `DigitClassifier.train()` raises `NotImplementedError`.

## Run

```bash
python predict.py  # saves prediction.png and exits
python -m unittest -v test_digit_classifier.py
```
