import time
import unittest
from unittest.mock import Mock
from harness_scene import LatestScene


class LatestSceneTest(unittest.TestCase):
    def test_decisions_read_cache_and_post_action_waits_for_new_capture(self):
        capture = Mock(side_effect=lambda: {"ok": True, "begin": time.monotonic()})
        def produce():
            result = capture()
            time.sleep(0.02)
            return result
        stream = LatestScene(produce, lambda: False, 2)
        stream.thread.start()
        try:
            old = stream.read()
            end = time.monotonic()
            fresh = stream.read(after=end)
            self.assertGreater(fresh["begin"], end)
            self.assertIsNot(old, fresh)
        finally:
            stream.close()
        self.assertFalse(stream.thread.is_alive())

    def test_empty_or_failed_frame_replaces_earlier_detections(self):
        stream = LatestScene(None, lambda: False, 1)
        for latest in ({"ok": True, "objects": []}, {"ok": False, "error": "camera failed"}):
            stream.latest = time.monotonic(), latest
            self.assertIs(stream.read(), latest)
