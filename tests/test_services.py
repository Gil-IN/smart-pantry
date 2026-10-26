import json
import unittest
from unittest import mock

import numpy as np

from pantry import db
from pantry.services import recipes
from pantry.services.openfoodfacts import ProductInfo, parse_product
from pantry.services.registry import Registry
from pantry.vision.detector import Detection

from .helpers import temp_config


class FakeOFF:
    def __init__(self, info=None):
        self.info = info
        self.calls = 0

    def lookup(self, code):
        self.calls += 1
        return self.info

    def download(self, url):
        return None


class RecipeValidationTest(unittest.TestCase):
    def test_drops_hallucinated_ids_and_empty_recipes(self):
        data = {"recipes": [
            {"title": "Good", "uses_item_ids": [1, "2", 99], "steps": ["a", "b"]},
            {"title": "Only fake ids", "uses_item_ids": [42], "steps": ["a"]},
            {"title": "No steps", "uses_item_ids": [1], "steps": []},
        ]}
        out = recipes.validate(data, {1, 2})
        self.assertEqual([r["title"] for r in out], ["Good"])
        self.assertEqual(out[0]["uses_item_ids"], [1, 2])

    def test_extracts_json_from_markdown_fence(self):
        raw = 'Sure!\n```json\n{"recipes": []}\n```'
        self.assertEqual(recipes._extract_json(raw), {"recipes": []})

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            recipes.validate({"nope": 1}, {1})

    def test_retries_once_then_errors(self):
        cfg, _ = temp_config(llm_provider="gemini", gemini_api_key="x")
        conn = db.open_db(cfg.db_path)
        db.add_item(conn, "Kale", "manual", expires_at=db.now() + 86400)
        with mock.patch.object(recipes, "_gemini", side_effect=["not json", "still not"]) as g:
            with self.assertRaises(recipes.RecipeError):
                recipes.generate(cfg, conn)
            self.assertEqual(g.call_count, 2)

    def test_retry_recovers(self):
        cfg, _ = temp_config(llm_provider="openai", openai_api_key="x")
        conn = db.open_db(cfg.db_path)
        kale = db.add_item(conn, "Kale", "manual", expires_at=db.now() + 86400)
        good = json.dumps({"recipes": [{"title": "Kale chips", "uses_item_ids": [kale],
                                        "steps": ["Bake it."], "minutes": "15"}]})
        with mock.patch.object(recipes, "_openai", side_effect=["{oops", good]):
            res = recipes.generate(cfg, conn)
        self.assertEqual(res["recipes"][0]["title"], "Kale chips")
        self.assertEqual(res["recipes"][0]["minutes"], 15)

    def test_prompt_mentions_ids_and_staples(self):
        p = recipes.build_prompt([{"id": 7, "name": "Leek", "quantity": 1, "days_left": 0.5}], ["salt"])
        self.assertIn("id 7: Leek", p)
        self.assertIn("salt", p)

    def test_missing_key_is_clear(self):
        cfg, _ = temp_config(llm_provider="gemini", gemini_api_key="")
        with self.assertRaises(recipes.RecipeError) as ctx:
            recipes._gemini(cfg, "hi")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))


class OpenFoodFactsTest(unittest.TestCase):
    def test_parse(self):
        payload = {"status": 1, "product": {"product_name": "Greek Yogurt", "brands": "Tara, Other",
                                            "image_front_small_url": "http://x/y.jpg",
                                            "categories_tags": ["en:dairies", "en:yogurts"]}}
        info = parse_product("7290000066318", payload)
        self.assertEqual((info.name, info.brand, info.image_url), ("Greek Yogurt", "Tara", "http://x/y.jpg"))
        self.assertIsNone(parse_product("1", {"status": 0}))


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = temp_config()
        self.frame = np.full((480, 640, 3), 128, np.uint8)

    def test_offline_barcode_is_saved_then_enriched(self):
        off = FakeOFF(None)  # network down
        reg = Registry(self.cfg, off=off)
        item_id = reg.register_barcode("7290000066318", self.frame, (100, 100, 200, 150))
        reg._pool.shutdown(wait=True)
        item = db.get_item(reg.conn, item_id)
        self.assertEqual(item["enriched"], 0)
        self.assertEqual(item["name"], "Product 7290000066318")
        self.assertTrue((self.cfg.images_dir / item["image_path"]).exists())

        off.info = ProductInfo("7290000066318", "Cottage cheese", categories_tags=["en:cheeses"])
        self.assertTrue(reg.enrich(item_id, "7290000066318"))
        item = db.get_item(reg.conn, item_id)
        self.assertEqual((item["name"], item["category"], item["enriched"]), ("Cottage cheese", "dairy", 1))
        self.assertAlmostEqual((item["expires_at"] - item["added_at"]) / 86400, 21)

        # second scan of the same product is served from the cache: no network call
        calls = off.calls
        second = reg.register_barcode("7290000066318", self.frame)
        self.assertEqual(db.get_item(reg.conn, second)["name"], "Cottage cheese")
        self.assertEqual(off.calls, calls)
        reg.conn.close()

    def test_produce_groups_quantity(self):
        reg = Registry(self.cfg, off=FakeOFF())
        dets = [Detection("apple", 0.8, (10, 10, 100, 100)), Detection("apple", 0.6, (200, 10, 300, 100))]
        item = db.get_item(reg.conn, reg.register_produce("apple", dets, self.frame))
        self.assertEqual((item["name"], item["quantity"], item["confidence"]), ("Apple", 2, 0.8))
        self.assertAlmostEqual((item["expires_at"] - item["added_at"]) / 86400, 30)
        reg.close()


if __name__ == "__main__":
    unittest.main()
