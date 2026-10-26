import unittest

from pantry import db
from pantry.shelf_life import DAY, classify_packaged, freshness, urgency_level

from .helpers import temp_config


class DbTest(unittest.TestCase):
    def setUp(self):
        self.cfg, _ = temp_config()
        self.conn = db.open_db(self.cfg.db_path)

    def tearDown(self):
        self.conn.close()

    def test_wal_and_seeded_staples(self):
        mode = self.conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode, "wal")
        self.assertGreaterEqual(len(db.list_staples(self.conn)), 5)

    def test_list_sorted_by_urgency(self):
        now = db.now()
        a = db.add_item(self.conn, "Milk", "barcode", expires_at=now + 5 * DAY)
        b = db.add_item(self.conn, "Banana", "yolo", expires_at=now + 1 * DAY)
        c = db.add_item(self.conn, "Salt", "manual", expires_at=None)
        self.assertEqual([i["id"] for i in db.list_items(self.conn)], [b, a, c])

    def test_swipe_and_undo_keep_stats_honest(self):
        i = db.add_item(self.conn, "Tomato", "yolo", quantity=3, expires_at=db.now() + DAY)
        db.resolve_item(self.conn, i, "wasted")
        m = db.monthly_stats(self.conn)[-1]
        self.assertEqual((m["consumed"], m["wasted"]), (0, 3))
        db.restore_item(self.conn, i)
        self.assertEqual(db.monthly_stats(self.conn), [])
        self.assertEqual(db.get_item(self.conn, i)["status"], "active")
        db.resolve_item(self.conn, i, "consumed")
        m = db.monthly_stats(self.conn)[-1]
        self.assertEqual((m["consumed"], m["wasted"], m["waste_rate"]), (3, 0, 0.0))

    def test_cannot_resolve_twice(self):
        i = db.add_item(self.conn, "Egg", "manual")
        db.resolve_item(self.conn, i, "consumed")
        with self.assertRaises(LookupError):
            db.resolve_item(self.conn, i, "wasted")

    def test_consume_units_partial_then_complete(self):
        i = db.add_item(self.conn, "Apple", "yolo", quantity=2)
        self.assertEqual(db.consume_units(self.conn, i)["remaining"], 1)
        self.assertEqual(db.get_item(self.conn, i)["status"], "active")
        db.consume_units(self.conn, i)
        self.assertEqual(db.get_item(self.conn, i)["status"], "consumed")
        self.assertEqual(db.monthly_stats(self.conn)[-1]["consumed"], 2)

    def test_discard_is_not_counted(self):
        i = db.add_item(self.conn, "Unknown item", "unknown")
        db.discard_item(self.conn, i)
        self.assertIsNone(db.get_item(self.conn, i))
        self.assertEqual(db.monthly_stats(self.conn), [])

    def test_top_wasted(self):
        for _ in range(2):
            db.resolve_item(self.conn, db.add_item(self.conn, "Lettuce", "manual"), "wasted")
        db.resolve_item(self.conn, db.add_item(self.conn, "Bread", "manual"), "wasted")
        month = db.monthly_stats(self.conn)[-1]["month"]
        top = db.top_wasted(self.conn, month)
        self.assertEqual(top[0], {"name": "Lettuce", "quantity": 2})

    def test_update_rejects_unknown_columns(self):
        i = db.add_item(self.conn, "X", "manual")
        with self.assertRaises(ValueError):
            db.update_item(self.conn, i, **{"name; DROP TABLE items": "x"})

    def test_events_since(self):
        start = db.last_event_id(self.conn)
        db.add_item(self.conn, "Cheese", "manual")
        evs = db.events_since(self.conn, start)
        self.assertEqual([e["type"] for e in evs], ["added"])


class ShelfLifeTest(unittest.TestCase):
    def test_freshness_scale(self):
        self.assertEqual(freshness(0, 100, 0), 1.0)
        self.assertEqual(freshness(0, 100, 50), 0.5)
        self.assertEqual(freshness(0, 100, 200), 0.0)
        self.assertIsNone(freshness(0, None, 10))

    def test_levels(self):
        self.assertEqual(urgency_level(0.9, 9), "green")
        self.assertEqual(urgency_level(0.4, 4), "yellow")
        self.assertEqual(urgency_level(0.1, 1), "red")
        self.assertEqual(urgency_level(0.6, 1.0), "red")  # short-lived items go red by days too

    def test_off_categories(self):
        self.assertEqual(classify_packaged(["en:dairies", "en:yogurts"]), ("dairy", 14))
        self.assertEqual(classify_packaged(["en:fresh-meats"])[0], "meat")
        self.assertEqual(classify_packaged([])[1], 14)


if __name__ == "__main__":
    unittest.main()
