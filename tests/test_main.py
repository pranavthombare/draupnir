# tests/test_main.py

import os
import tempfile
import unittest

import pandas as pd

from draupnir.utils import (
    load_dataset,
    post_process_synthetic_dataset,
    save_dataset,
    validate_responses,
)


class TestLoadDataset(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_data = pd.DataFrame({
            "prompt": ["What is 2+2?", "What is the capital of France?"],
            "answer": ["4", "Paris"]
        })

    def test_load_csv(self):
        csv_path = os.path.join(self.temp_dir, "test.csv")
        self.test_data.to_csv(csv_path, index=False)
        
        loaded = load_dataset(csv_path)
        self.assertEqual(len(loaded), 2)
        self.assertIn("prompt", loaded.columns)

    def test_load_jsonl(self):
        jsonl_path = os.path.join(self.temp_dir, "test.jsonl")
        self.test_data.to_json(jsonl_path, orient="records", lines=True)
        
        loaded = load_dataset(jsonl_path)
        self.assertEqual(len(loaded), 2)
        self.assertIn("prompt", loaded.columns)

    def test_load_unsupported_format(self):
        with self.assertRaises(AssertionError):
            load_dataset("test.txt")


class TestSaveDataset(unittest.TestCase):
    def setUp(self):
        self.test_data = pd.DataFrame({
            "prompt": ["Test prompt"],
            "synthetic": [True]
        })
        # Ensure output directory exists
        os.makedirs("output", exist_ok=True)

    def test_save_csv(self):
        save_dataset(self.test_data, "test_output.csv")
        self.assertTrue(os.path.exists("output/test_output.csv"))
        os.remove("output/test_output.csv")

    def test_save_jsonl(self):
        save_dataset(self.test_data, "test_output.jsonl")
        self.assertTrue(os.path.exists("output/test_output.jsonl"))
        os.remove("output/test_output.jsonl")


class TestPostProcessSyntheticDataset(unittest.TestCase):
    def test_removes_duplicates(self):
        test_data = pd.DataFrame({
            "prompt": ["Question 1", "Question 1", "Question 2"],
            "synthetic": [True, True, False]
        })
        
        result = post_process_synthetic_dataset(test_data)
        self.assertEqual(len(result), 2)

    def test_handles_generated_question_prefix(self):
        long_text = " ".join(["word"] * 150)
        test_data = pd.DataFrame({
            "prompt": [f"Generated question:{long_text}", "Normal question"],
            "synthetic": [True, False]
        })
        
        result = post_process_synthetic_dataset(test_data)
        # The cleaned prompt should not have the prefix
        self.assertNotIn("Generated question:", result["prompt"].iloc[0])


class TestValidateResponses(unittest.TestCase):
    def test_filters_short_entries(self):
        test_data = pd.DataFrame({
            "prompt": ["OK", "This is a valid response with enough content"],
            "synthetic": [True, True]
        })
        
        result = validate_responses(test_data, min_length=10)
        self.assertEqual(len(result), 1)

    def test_filters_empty_entries(self):
        test_data = pd.DataFrame({
            "prompt": ["", "   ", "Valid content here"],
            "synthetic": [True, True, True]
        })
        
        result = validate_responses(test_data, min_length=5)
        self.assertEqual(len(result), 1)

    def test_filters_repetitive_content(self):
        test_data = pd.DataFrame({
            "prompt": ["word word word word word word word word word word", "Varied content with different words"],
            "synthetic": [True, True]
        })
        
        result = validate_responses(test_data, min_length=5)
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
