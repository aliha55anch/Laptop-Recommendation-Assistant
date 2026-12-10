"""Member 3: tests for the clustering module."""
import os
import tempfile
import unittest

from clustering_module import (FEATURES, K_VALUES, assign_groups, build_saved,
                               choose_k, compare_k, load_model, make_row,
                               predict_group, prepare_data, save_model,
                               similar_laptops)

STRONG_LAPTOP = {"RAM_GB": 32, "Storage_GB": 1024, "CPU_Tier": 5, "CPU_Generation": 13,
                 "GPU_Type": "Dedicated", "GPU_VRAM_GB": 8, "Screen_Inches": 15.6}
WEAK_LAPTOP = {"RAM_GB": 4, "Storage_GB": 128, "CPU_Tier": 1, "CPU_Generation": 4,
               "GPU_Type": "Integrated", "GPU_VRAM_GB": 0, "Screen_Inches": 14.0}


class TestClustering(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df, cls.scaler, cls.scaled = prepare_data()
        cls.table = compare_k(cls.scaled)
        cls.k = choose_k(cls.table)
        cls.saved, cls.groups = build_saved(cls.df, cls.scaler, cls.scaled, cls.k)

    def test_price_is_not_an_input(self):
        self.assertNotIn("Price_PKR", FEATURES)

    def test_inputs_have_no_missing_values(self):
        self.assertEqual(self.df[FEATURES].isna().sum().sum(), 0)

    def test_inputs_are_scaled(self):
        self.assertTrue(abs(self.scaled.mean(axis=0)).max() < 1e-6)
        self.assertTrue(abs(self.scaled.std(axis=0) - 1).max() < 1e-6)

    def test_every_k_is_compared(self):
        self.assertEqual(list(self.table["k"]), K_VALUES)

    def test_chosen_k_has_best_silhouette(self):
        best = self.table["Silhouette"].max()
        row = self.table[self.table["k"] == self.k].iloc[0]
        self.assertEqual(row["Silhouette"], best)

    def test_groups_are_separate_enough(self):
        self.assertGreater(self.saved["silhouette"], 0.2)

    def test_every_laptop_has_one_group(self):
        self.assertEqual(len(self.groups), len(self.df))
        self.assertEqual(set(self.groups), set(range(1, self.k + 1)))

    def test_no_group_is_tiny(self):
        sizes = self.groups.value_counts()
        self.assertGreaterEqual(sizes.min(), 0.03 * len(self.df))

    def test_group_numbers_follow_average_price(self):
        average = self.df.groupby(self.groups)["Price_PKR"].mean()
        self.assertTrue(average.is_monotonic_increasing)

    def test_profile_counts_every_laptop(self):
        self.assertEqual(int(self.saved["profile"]["Laptops"].sum()), len(self.df))

    def test_assign_groups_matches_training(self):
        self.assertTrue((assign_groups(self.df, self.saved) == self.groups).all())

    def test_integrated_graphics_ignore_vram(self):
        row = make_row({**WEAK_LAPTOP, "GPU_VRAM_GB": 8})
        self.assertEqual(row["GPU_VRAM_GB"].iloc[0], 0)

    def test_strong_laptop_is_in_a_pricier_group_than_weak(self):
        self.assertGreater(predict_group(STRONG_LAPTOP, self.saved),
                           predict_group(WEAK_LAPTOP, self.saved))

    def test_similar_laptops_come_from_the_same_group(self):
        group, similar = similar_laptops(STRONG_LAPTOP, self.saved, self.df, count=5)
        self.assertEqual(len(similar), 5)
        self.assertTrue((self.groups[similar.index] == group).all())
        self.assertTrue(similar["Distance"].is_monotonic_increasing)

    def test_saved_model_can_be_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.joblib")
            save_model(self.saved, path)
            loaded = load_model(path)
        self.assertEqual(predict_group(STRONG_LAPTOP, loaded),
                         predict_group(STRONG_LAPTOP, self.saved))


if __name__ == "__main__":
    unittest.main(verbosity=2)
