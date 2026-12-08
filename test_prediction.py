"""Member 2: tests for the price level module."""
import os
import tempfile
import unittest

from prediction_module import (FEATURES, LEVELS, compare_settings, evaluate,
                               explain_rules, load_model, load_model_data, make_row,
                               predict_level, prepare_data, price_level,
                               save_model, train_best_tree)

STRONG_LAPTOP = {"RAM_GB": 32, "Storage_GB": 1024, "Storage_Type": "SSD", "CPU_Tier": 5,
                 "CPU_Generation": 13, "GPU_Type": "Dedicated", "GPU_VRAM_GB": 8,
                 "Condition": "New"}
WEAK_LAPTOP = {"RAM_GB": 4, "Storage_GB": 128, "Storage_Type": "HDD", "CPU_Tier": 1,
               "CPU_Generation": 4, "GPU_Type": "Integrated", "GPU_VRAM_GB": 0,
               "Condition": "Used"}


class TestPriceLevelRules(unittest.TestCase):
    """Example limits: low = 100,000 and high = 200,000."""

    def test_cheap_laptop_is_basic(self):
        self.assertEqual(price_level(50_000, 100_000, 200_000), "Basic")

    def test_price_on_low_limit_is_basic(self):
        self.assertEqual(price_level(100_000, 100_000, 200_000), "Basic")

    def test_middle_price_is_mid_range(self):
        self.assertEqual(price_level(150_000, 100_000, 200_000), "Mid-Range")

    def test_price_on_high_limit_is_mid_range(self):
        self.assertEqual(price_level(200_000, 100_000, 200_000), "Mid-Range")

    def test_expensive_laptop_is_premium(self):
        self.assertEqual(price_level(300_000, 100_000, 200_000), "Premium")


class TestData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_model_data()
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, cls.limits = prepare_data()

    def test_price_is_not_an_input(self):
        self.assertNotIn("Price_PKR", FEATURES)

    def test_inputs_have_no_missing_values(self):
        self.assertEqual(self.df[FEATURES].isna().sum().sum(), 0)

    def test_split_is_80_20(self):
        self.assertEqual(len(self.X_train) + len(self.X_test), len(self.df))
        self.assertAlmostEqual(len(self.X_test) / len(self.df), 0.20, places=2)

    def test_no_laptop_is_in_both_sets(self):
        self.assertFalse(set(self.X_train.index) & set(self.X_test.index))

    def test_limits_come_from_training_prices_only(self):
        train_prices = self.df.loc[self.X_train.index, "Price_PKR"]
        self.assertEqual(self.limits, (train_prices.quantile(0.33),
                                       train_prices.quantile(0.67)))

    def test_training_levels_are_balanced(self):
        share = self.y_train.value_counts(normalize=True)
        for level in LEVELS:
            self.assertTrue(0.30 <= share[level] <= 0.37, level)


class TestDecisionTree(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Trains a fresh tree, so the tests do not depend on a saved file.
        X_train, X_test, y_train, y_test, cls.limits = prepare_data()
        cls.table = compare_settings(X_train, y_train)
        tree = train_best_tree(X_train, y_train, cls.table)
        cls.scores, cls.matrix = evaluate(tree, X_test, y_test)
        cls.test_size = len(y_test)
        cls.saved = {"model": tree}

    def test_eight_settings_compared(self):
        self.assertEqual(len(self.table), 8)

    def test_model_is_good_enough(self):
        # Guessing among 3 levels would be right about 33% of the time.
        self.assertGreaterEqual(self.scores["Accuracy"], 0.70)
        self.assertGreaterEqual(self.scores["F1"], 0.70)

    def test_confusion_matrix_counts_every_test_laptop(self):
        self.assertEqual(self.matrix.shape, (3, 3))
        self.assertEqual(self.matrix.sum(), self.test_size)

    def test_strong_laptop_is_premium(self):
        self.assertEqual(predict_level(STRONG_LAPTOP, self.saved), "Premium")

    def test_weak_laptop_is_basic(self):
        self.assertEqual(predict_level(WEAK_LAPTOP, self.saved), "Basic")

    def test_integrated_graphics_ignore_vram(self):
        row = make_row({**WEAK_LAPTOP, "GPU_VRAM_GB": 8})
        self.assertEqual(row["GPU_VRAM_GB"].iloc[0], 0)

    def test_rules_are_explained(self):
        rules = explain_rules(STRONG_LAPTOP, self.saved)
        self.assertGreater(len(rules), 0)
        self.assertIn("Condition is New", rules)

    def test_saved_model_can_be_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.joblib")
            save_model(self.saved["model"], self.limits, self.scores, self.matrix, path)
            loaded = load_model(path)
        self.assertEqual(predict_level(STRONG_LAPTOP, loaded), "Premium")


if __name__ == "__main__":
    unittest.main(verbosity=2)
