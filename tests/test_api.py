import unittest

from pantry import db
from pantry.api.app import create_app

from .helpers import temp_config


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = temp_config(llm_provider="mock")
        self.app = create_app(self.cfg)
        self.client = self.app.test_client()

    def add(self, name="Tomato", days=10, quantity=1):
        r = self.client.post("/api/items", json={"name": name, "days": days, "quantity": quantity})
        self.assertEqual(r.status_code, 201, r.json)
        return r.json

    def test_serves_web_app(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Pantry", r.data)
        self.assertEqual(self.client.get("/app.js").status_code, 200)

    def test_add_and_list_with_freshness(self):
        item = self.add("Tomato", days=10)
        self.assertEqual(item["level"], "green")
        self.assertAlmostEqual(item["freshness"], 1.0, places=2)
        self.assertEqual(item["emoji"], "🍅")
        items = self.client.get("/api/items").json
        self.assertEqual([i["name"] for i in items], ["Tomato"])

    def test_manual_add_uses_produce_default(self):
        item = self.client.post("/api/items", json={"name": "banana"}).json
        self.assertAlmostEqual(item["days_left"], 5, delta=0.1)

    def test_validation_errors(self):
        self.assertEqual(self.client.post("/api/items", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/items/999/consume").status_code, 404)
        self.assertEqual(self.client.get("/api/items?status=bogus").status_code, 400)

    def test_swipe_undo_flow(self):
        item = self.add()
        r = self.client.post(f"/api/items/{item['id']}/waste")
        self.assertEqual(r.json["status"], "wasted")
        self.assertEqual(self.client.post(f"/api/items/{item['id']}/waste").status_code, 409)
        self.assertEqual(self.client.get("/api/stats").json["current"]["wasted"], 1)
        self.client.post(f"/api/items/{item['id']}/restore")
        self.assertEqual(self.client.get("/api/stats").json["current"]["wasted"], 0)
        self.client.post(f"/api/items/{item['id']}/consume")
        stats = self.client.get("/api/stats").json
        self.assertEqual((stats["current"]["consumed"], stats["current"]["wasted"]), (1, 0))

    def test_naming_unknown_item_applies_produce_shelf_life(self):
        conn = db.open_db(self.cfg.db_path)
        item_id = db.add_item(conn, "Unknown item", "unknown", expires_at=db.now() + 7 * 86400)
        conn.close()
        r = self.client.patch(f"/api/items/{item_id}", json={"name": "Avocado"})
        self.assertEqual(r.json["source"], "manual")
        self.assertAlmostEqual(r.json["days_left"], 4, delta=0.1)

    def test_edit_days_and_discard(self):
        item = self.add("Milk", days=7)
        r = self.client.patch(f"/api/items/{item['id']}", json={"days_left": 1})
        self.assertEqual(r.json["level"], "red")
        self.assertEqual(self.client.delete(f"/api/items/{item['id']}").status_code, 200)
        self.assertEqual(self.client.get("/api/items").json, [])

    def test_recipes_and_cook(self):
        a = self.add("Spinach", days=1, quantity=1)
        b = self.add("Carrot", days=2, quantity=3)
        self.add("Rice", days=300)
        res = self.client.post("/api/recipes").json
        self.assertEqual(res["provider"], "mock")
        self.assertGreaterEqual(len(res["recipes"]), 2)
        self.assertEqual([i["name"] for i in res["items"]][:2], ["Spinach", "Carrot"])
        self.assertEqual(self.client.get("/api/recipes/last").json["recipes"], res["recipes"])
        cooked = self.client.post("/api/recipes/cook", json={"item_ids": [a["id"], b["id"], 9999]}).json
        self.assertEqual(cooked["skipped"], [9999])
        left = {i["name"]: i["quantity"] for i in self.client.get("/api/items").json}
        self.assertNotIn("Spinach", left)       # 1 → 0, consumed
        self.assertEqual(left["Carrot"], 2)     # 3 → 2

    def test_recipes_with_empty_fridge(self):
        r = self.client.post("/api/recipes")
        self.assertEqual(r.status_code, 502)
        self.assertIn("scan something", r.json["error"])

    def test_staples(self):
        n = len(self.client.get("/api/staples").json)
        lst = self.client.post("/api/staples", json={"name": "Butter"}).json
        self.assertEqual(len(lst), n + 1)
        sid = next(s["id"] for s in lst if s["name"] == "Butter")
        self.assertEqual(len(self.client.delete(f"/api/staples/{sid}").json), n)

    def test_status_reports_offline_scanner(self):
        s = self.client.get("/api/status").json
        self.assertFalse(s["scanner"]["online"])
        conn = db.open_db(self.cfg.db_path)
        db.kv_set(conn, "scanner", {"state": "idle", "fps": 8})
        conn.close()
        self.assertTrue(self.client.get("/api/status").json["scanner"]["online"])


class PhoneScanTest(unittest.TestCase):
    def setUp(self):
        import cv2

        from pantry.services.registry import Registry

        from .helpers import render_ean13
        from .test_services import FakeOFF

        self.cfg, _ = temp_config()
        self.app = create_app(self.cfg)
        self.app.config["REGISTRY"] = Registry(self.cfg, off=FakeOFF(None))
        self.client = self.app.test_client()
        self.png = cv2.imencode(".png", render_ean13("7290000066318", module=3))[1].tobytes()
        self.tilted = cv2.imencode(".png", cv2.warpAffine(
            render_ean13("7290000066318", module=4),
            cv2.getRotationMatrix2D((640, 360), 40, 1.0), (1280, 720), borderValue=(110, 110, 110)))[1].tobytes()

    def post(self, data):
        import io
        return self.client.post("/api/scan", data={"photo": (io.BytesIO(data), "p.png")},
                                content_type="multipart/form-data")

    def test_photo_with_barcode_is_registered(self):
        r = self.post(self.png)
        self.assertEqual(r.status_code, 201, r.json)
        self.assertEqual(r.json["items"][0]["barcode"], "7290000066318")
        self.assertEqual(len(self.client.get("/api/items").json), 1)

    def test_tilted_photo(self):
        r = self.post(self.tilted)
        self.assertEqual(r.status_code, 201, r.json)

    def test_photo_without_barcode(self):
        import cv2
        import numpy as np
        blank = cv2.imencode(".png", np.full((400, 600, 3), 200, np.uint8))[1].tobytes()
        r = self.post(blank)
        self.assertEqual(r.status_code, 422)
        self.assertIn("No barcode", r.json["error"])

    def test_not_an_image(self):
        self.assertEqual(self.post(b"hello").status_code, 400)


if __name__ == "__main__":
    unittest.main()
