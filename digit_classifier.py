# A small, pluggable classifier interface for 28x28 MNIST images

from __future__ import annotations

from abc import ABC, abstractmethod
import random
from typing import Any

import numpy as np


IMAGE_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def _prepare_image(image: Any) -> np.ndarray:
    """Validate an image and return its pixels normalized to the 0..1 range."""
    array = np.asarray(image, dtype=np.float32)
    if array.shape != IMAGE_SHAPE:
        raise ValueError(f"Expected image shape {IMAGE_SHAPE}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Image pixels must all be finite numbers")
    if array.size and (array.min() < 0 or array.max() > 255):
        raise ValueError("Image pixels must be in the range 0..255")
    if array.max(initial=0) > 1:
        array = array / 255.0
    return array


def _digit(value: Any) -> int:
    result = int(value)
    if result < 0 or result >= NUM_CLASSES:
        raise ValueError(f"Model returned {result}; expected a digit from 0 to 9")
    return result


class DigitClassificationInterface(ABC):
    # Interface implemented by each digit-classification algorithm

    @abstractmethod
    def predict(self, image: Any) -> int:
        """Return one digit for a single 28x28x1 image."""


class CNNModel(DigitClassificationInterface):
    # PyTorch CNN adapter; an optional model can be a loaded trained network

    def __init__(self, model: Any | None = None) -> None:
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ImportError("CNN support requires PyTorch (pip install torch)") from exc

        self._torch = torch
        if model is None:
            class MNISTCNN(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.layers = nn.Sequential(
                        nn.Conv2d(1, 16, kernel_size=3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, kernel_size=3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Flatten(),
                        nn.Linear(32 * 7 * 7, 64),
                        nn.ReLU(),
                        nn.Linear(64, NUM_CLASSES),
                    )

                def forward(self, tensor: Any) -> Any:
                    return self.layers(tensor)

            model = MNISTCNN()

        self.model = model
        self.model.eval()

    def predict(self, image: Any) -> int:
        array = _prepare_image(image)
        tensor = self._torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        with self._torch.inference_mode():
            logits = self.model(tensor)
            prediction = int(logits.argmax(dim=1).item())
        return _digit(prediction)


class RandomForestModel(DigitClassificationInterface):
    # Adapter for a fitted scikit-learn RandomForestClassifier

    def __init__(self, model: Any | None = None) -> None:
        if model is None:
            try:
                from sklearn.ensemble import RandomForestClassifier
            except ImportError as exc:
                raise ImportError(
                    "Default Random Forest support requires scikit-learn "
                    "(pip install scikit-learn)"
                ) from exc

            features = np.zeros((NUM_CLASSES, 28 * 28), dtype=np.float32)
            for digit in range(NUM_CLASSES):
                features[digit, digit::NUM_CLASSES] = 1.0
            model = RandomForestClassifier(
                n_estimators=10,
                random_state=0,
            )
            model.fit(features, np.arange(NUM_CLASSES))
        self.model = model

    def predict(self, image: Any) -> int:
        array = _prepare_image(image).reshape(1, -1)
        prediction = self.model.predict(array)
        return _digit(np.asarray(prediction).reshape(-1)[0])


class RandomModel(DigitClassificationInterface):
    # Return a uniformly random digit from 0 through 9

    def __init__(self, seed: int | None = None) -> None:
        self._random = random.Random(seed)

    def predict(self, image: Any) -> int:
        _prepare_image(image)
        return self._random.randrange(NUM_CLASSES)


class DigitClassifier:
    # Select a classifier while keeping the same predict(image) -> int API

    def __init__(
        self,
        algorithm: str,
        model: Any | None = None,
        random_seed: int | None = None,
    ) -> None:
        try:
            selected_algorithm = algorithm.lower()
        except AttributeError as exc:
            raise ValueError(
                "algorithm must be one of: 'cnn', 'rf', 'rand'"
            ) from exc

        if selected_algorithm == "cnn":
            self._classifier = CNNModel(model=model)
        elif selected_algorithm == "rf":
            self._classifier = RandomForestModel(model=model)
        elif selected_algorithm == "rand":
            self._classifier = RandomModel(seed=random_seed)
        else:
            raise ValueError("algorithm must be one of: 'cnn', 'rf', 'rand'")

    def predict(self, image: Any) -> int:
        return self._classifier.predict(image)

    def train(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Training is not implemented")
