import os
import unittest
import pandas as pd

from data_module import CLEAN_FILE, MAX_PRICE, MIN_PRICE, filter_laptops, load_clean_data
from price_module import MODEL_FILE, check_price, deal_label, estimate_price, load_model

SAMPLE_SPECS = {"RAM_GB": 16, "Storage_GB": 512, "Storage_Type": "SSD", "CPU_Tier": 4,
                "CPU_Generation": 12, "GPU_Type": "Integrated", "GPU_VRAM_GB": 0,
                "Screen_Inches": 15.6, "Condition": "Used", "Brand": "Dell"}


class TestCleanData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_clean_data()

    def test_clean_file_exists(self):
        self.assertTrue(os.path.exists(CLEAN_FILE))

    def test_enough_rows(self):
        self.assertGreaterEqual(len(self.df), 1000)

    def test_required_columns_present(self):
        required = ["Brand", "CPU_Brand", "CPU_Series", "CPU_Generation", "CPU_Tier",
                    "RAM_GB", "Storage_GB", "Storage_Type", "GPU_Name", "GPU_Type",
                    "GPU_VRAM_GB", "Screen_Inches", "Resolution", "Condition",
                    "City", "Price_PKR"]
        for col in required:
            self.assertIn(col, self.df.columns, f"missing column {col}")

    def test_no_missing_values_in_model_columns(self):
        cols = ["Price_PKR", "RAM_GB", "Storage_GB", "CPU_Tier", "CPU_Generation",
                "GPU_VRAM_GB", "Screen_Inches", "Brand", "Condition"]
        self.assertEqual(self.df[cols].isna().sum().sum(), 0)

    def test_prices_in_realistic_range(self):
        self.assertTrue(self.df["Price_PKR"].between(MIN_PRICE, MAX_PRICE).all())

    def test_no_duplicate_listings(self):
        key = ["Brand", "Model", "CPU", "RAM_GB", "Storage_GB", "Storage_Type",
               "GPU", "Screen_Inches", "Condition"]
        self.assertFalse(self.df.duplicated(subset=key).any())

    def test_encoded_columns_are_0_or_1(self):
        coded = ["Condition_Code", "GPU_Type_Code", "Storage_Type_Code", "CPU_Power_Code"]
        coded += [c for c in self.df.columns if c.startswith("Brand_")]
        for col in coded:
            self.assertTrue(self.df[col].isin([0, 1]).all(), f"{col} is not 0/1")

    def test_each_laptop_has_exactly_one_brand(self):
        brand_cols = [c for c in self.df.columns if c.startswith("Brand_")]
        self.assertTrue((self.df[brand_cols].sum(axis=1) == 1).all())

    def test_integrated_graphics_have_no_vram(self):
        integrated = self.df[self.df["GPU_Type"] == "Integrated"]
        self.assertTrue((integrated["GPU_VRAM_GB"] == 0).all())

    def test_cpu_tier_between_1_and_5(self):
        self.assertTrue(self.df["CPU_Tier"].between(1, 5).all())


class TestFilter(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_clean_data()

    def test_results_within_budget(self):
        result = filter_laptops(self.df, budget=150_000)
        self.assertFalse(result.empty)
        self.assertTrue((result["Price_PKR"] <= 150_000).all())

    def test_minimum_ram_and_storage(self):
        result = filter_laptops(self.df, budget=500_000, min_ram=16, min_storage=512)
        self.assertTrue((result["RAM_GB"] >= 16).all())
        self.assertTrue((result["Storage_GB"] >= 512).all())

    def test_condition_filter(self):
        result = filter_laptops(self.df, budget=500_000, condition="Used")
        self.assertTrue((result["Condition"] == "Used").all())

    def test_gaming_needs_dedicated_graphics(self):
        result = filter_laptops(self.df, budget=400_000, use="Gaming / Design")
        self.assertFalse(result.empty)
        self.assertTrue((result["GPU_VRAM_GB"] > 0).all())

    def test_programming_needs_16gb_ram(self):
        result = filter_laptops(self.df, budget=300_000, use="Programming")
        self.assertTrue((result["RAM_GB"] >= 16).all())

    def test_impossible_budget_returns_empty(self):
        result = filter_laptops(self.df, budget=10_000, use="Gaming / Design")
        self.assertTrue(result.empty)

    def test_top_n_limit(self):
        result = filter_laptops(self.df, budget=1_000_000, top_n=5)
        self.assertLessEqual(len(result), 5)


class TestDealLabel(unittest.TestCase):
    """Proposal: Good Deal = at least 10% below the estimate,
    Overpriced = at least 10% above, otherwise Fair."""

    def test_good_deal(self):
        self.assertEqual(deal_label(80_000, 100_000), "Good Deal") 

    def test_exactly_10_percent_below_is_good_deal(self):
        self.assertEqual(deal_label(90_000, 100_000), "Good Deal")

    def test_fair_below(self):
        self.assertEqual(deal_label(95_000, 100_000), "Fair")      

    def test_fair_equal(self):
        self.assertEqual(deal_label(100_000, 100_000), "Fair")

    def test_fair_above(self):
        self.assertEqual(deal_label(105_000, 100_000), "Fair")     

    def test_exactly_10_percent_above_is_overpriced(self):
        self.assertEqual(deal_label(110_000, 100_000), "Overpriced")

    def test_overpriced(self):
        self.assertEqual(deal_label(150_000, 100_000), "Overpriced") 


class TestPriceModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.saved = load_model()

    def test_model_file_exists(self):
        self.assertTrue(os.path.exists(MODEL_FILE))

    def test_model_beats_minimum_quality(self):
        self.assertGreaterEqual(self.saved["test_scores"]["R2"], 0.80)

    def test_estimate_is_realistic(self):
        price = estimate_price(SAMPLE_SPECS, self.saved)
        self.assertTrue(MIN_PRICE <= price <= MAX_PRICE)

    def test_new_laptop_costs_more_than_used(self):
        used = estimate_price(SAMPLE_SPECS, self.saved)
        new = estimate_price({**SAMPLE_SPECS, "Condition": "New"}, self.saved)
        self.assertGreater(new, used)

    def test_unknown_brand_still_works(self):
        price = estimate_price({**SAMPLE_SPECS, "Brand": "UnknownBrand"}, self.saved)
        self.assertGreater(price, 0)

    def test_check_price_returns_valid_result(self):
        fair, label, diff = check_price(SAMPLE_SPECS, 150_000, self.saved)
        self.assertGreater(fair, 0)
        self.assertIn(label, ["Good Deal", "Fair", "Overpriced"])
        self.assertIsInstance(diff, float)


if __name__ == "__main__":
    unittest.main(verbosity=2)