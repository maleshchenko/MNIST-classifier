import unittest

import numpy as np

from digit_classifier import DigitClassifier, RandomForestModel, RandomModel


class ConstantEstimator:
    def predict(self, features):
        assert features.shape == (1, 784)
        return np.array([7])


class DigitClassifierTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((28, 28, 1), dtype=np.uint8)

    def test_random_algorithm_returns_single_digit(self):
        prediction = DigitClassifier("rand", random_seed=3).predict(self.image)
        self.assertIsInstance(prediction, int)
        self.assertIn(prediction, range(10))

    def test_random_forest_adapter_uses_one_flattened_image(self):
        prediction = DigitClassifier("rf", model=ConstantEstimator()).predict(
            self.image
        )
        self.assertEqual(prediction, 7)

    def test_random_forest_default_model_returns_single_digit(self):
        prediction = RandomForestModel().predict(self.image)
        self.assertIsInstance(prediction, int)
        self.assertIn(prediction, range(10))

    def test_invalid_image_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected image shape"):
            RandomModel().predict(np.zeros((28, 28)))

    def test_training_is_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            DigitClassifier("rand").train()

    def test_unknown_algorithm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "algorithm must be"):
            DigitClassifier("svm")


if __name__ == "__main__":
    unittest.main()
