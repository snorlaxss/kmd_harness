"""Offline recovery regression: run with python -m unittest test_harness_empty_grasp."""
import json
import unittest
from task_harness import ResponsesTaskHarness


class EmptyGraspTest(unittest.TestCase):
    def run_table(self, toys, recover=True):
        motions = []
        scenes = []
        table = list(toys)
        held = []

        def observe():
            scenes.append(1)
            return dict(ok=True, inventory_complete=True, objects=[
                dict(name=name, instance_id=f"{name}_{len(scenes)}", available_actions=["pick"],
                     pose={"position_m": [0.6, 0.1, 0.65]}) for name in table])

        def execute(object, instance_id, action):
            motions.append((object, action))
            if object == "toy":
                return dict(ok=False, execution_status="completed", empty_grasp_recovered=recover,
                            verification_failed=not recover, error="empty or unknown")
            if action == "pick":
                held.append(object)
                table.remove(object)
            else:
                held.pop()
            return dict(ok=True, execution_status="completed",
                        siglip2=dict(camera="left", matched=True, actual="grasping"))

        h = ResponsesTaskHarness(model="mock", objects={n: ["pick"] for n in toys},
                                 observe=observe, execute=execute, place_enabled=True)

        def request(payload):
            scene = json.loads(payload["input"][-1]["content"][0]["text"].split(": ", 1)[1])
            item = min((o for o in scene["objects"] if "pick" in o["available_actions"]),
                       key=lambda o: 3 - o.get("remaining_pick_attempts", 3))
            args = dict(object=item["name"], instance_id=item["instance_id"], action="pick")
            return dict(output=[dict(type="function_call", name="execute_action", arguments=json.dumps(args),
                                     call_id=str(len(scenes)))])

        h._request = request
        with self.assertRaisesRegex(RuntimeError, "未清空" if recover else "unknown"):
            h.run("把桌面上的物体放到旁边")
        return motions, scenes

    def test_three_misses_with_reindexed_target_and_one_other_placement(self):
        motions, _ = self.run_table(["toy", "pen"])
        self.assertEqual(motions, [("toy", "pick"), ("pen", "pick"), ("home", "location"),
                                   ("toy", "pick"), ("toy", "pick")])

    def test_uncertain_verification_stops_before_next_observation(self):
        motions, scenes = self.run_table(["toy"], recover=False)
        self.assertEqual((len(motions), len(scenes)), (1, 1))


class PlacementCompletionTest(unittest.TestCase):
    def test_empty_scene_with_second_item_held(self):
        table = ["test tube", "toy"]
        actions = []
        def observe():
            return dict(ok=True, inventory_complete=True, objects=[
                dict(name=n, instance_id=n, available_actions=["pick"]) for n in table])
        def execute(object, instance_id, action):
            actions.append(action)
            if action == "pick":
                table.remove(object)
            return dict(ok=True, execution_status="completed",
                        siglip2=dict(camera="right", actual="grasping", matched=True))
        h = ResponsesTaskHarness(model="mock", observe=observe, execute=execute,
                                 objects={n: ["pick"] for n in table}, place_enabled=True)
        def request(payload):
            seq = ["pick", "place_at_location", "pick", "finish", "place_at_location", "finish"]
            name = seq[h.response_turn - 1]
            args = {}
            if h.response_turn == 5:
                self.assertIn("Still holding toy", payload["input"][-1]["output"])
            if name == "pick":
                name = "execute_action"
                args = dict(object=table[0], instance_id=table[0], action="pick")
            elif name == "finish":
                args = dict(status="success", summary="empty table")
            return dict(output=[dict(type="function_call", name=name, arguments=args,
                                     call_id=str(h.response_turn))])
        h._request = request
        result = h.run("将桌上两件物品转移至侧边")
        self.assertEqual(result["status"], "success")
        self.assertFalse(h.holding)
        self.assertEqual(actions, ["pick", "location", "pick", "location"])
