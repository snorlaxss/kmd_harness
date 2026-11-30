import json
import unittest
from unittest.mock import Mock

from task_harness import ResponsesTaskHarness


class VocabularyTest(unittest.TestCase):
    def select(self, items):
        planner = ResponsesTaskHarness(model="offline", observe=Mock(), execute=Mock(),
                                       objects={"test_tube": ["pick"]})
        planner._request = Mock(return_value={"output": [{"type": "function_call",
            "name": "set_sam_vocabulary", "arguments": json.dumps({"items": items})}]})
        choices = planner.select_vocabulary("把桌上的物体放到旁边", b"jpeg")
        payload = planner._request.call_args.args[0]
        self.assertEqual(payload["input"][0]["content"][1]["image_url"], "data:image/jpeg;base64,anBlZw==")
        self.assertEqual([t["name"] for t in payload["tools"]], ["set_sam_vocabulary"])
        planner.execute.assert_not_called()
        return choices

    def test_same_category_and_uncalibrated_object(self):
        self.assertEqual(self.select([{"prompt": "test tube", "count": 2},
                                      {"prompt": "blue mug", "count": 1}]),
                         {"test tube": 2, "blue mug": 1})

    def test_empty_and_invalid_inventory(self):
        self.assertEqual(self.select([]), {})
        with self.assertRaises(ValueError):
            self.select([{"prompt": "toy, pen", "count": 1}])
