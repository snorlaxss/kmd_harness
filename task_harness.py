"""Small Responses API planner for the SAM3/FlowPose robot task loop."""

from __future__ import annotations

import json
import os
import math
import re
import time
from collections import Counter
from base64 import b64encode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SYSTEM_PROMPT = """You are a task planner for a physical robot. Follow the user's task using only the registered tools.
Use the initial scene and the fresh scene supplied automatically with each action result to choose your next tool. Never issue two physical actions without a new observation between them. For a requested pick and place, pick the observed object, then use place_at_location after a successful pick and a fresh observation. This tool releases the held object at the calibrated nearby station. For pick, use the returned wrist siglip2 verdict as grasp evidence. The lift at the end of pick and a change in detected coordinates never establish placement. Report location completion only after its controller acknowledgement; directly observed release is separate evidence. For a pick-only instruction do not place. The initial observation is provided for you. For a whole-table clearance request, choose the order yourself. Use the structured in-work-area pickable list, not background masks. Repeat confirmed pick and calibrated placement for each item, observing again after placement. Finish only when the latest valid source-area observation is empty and every required item was placed. Do not invent coordinates, trajectories, object IDs, or capabilities. Use finish only after observing evidence that the task is complete; report uncertainty instead of claiming success."""


class ResponsesTaskHarness:
    """Plan one bounded action at a time through an OpenAI Responses-compatible API."""

    def __init__(self, *, model, observe, execute, objects, api_base_url=None,
                 api_key=None, place_enabled=False, stopped=lambda: False, max_turns=24, timeout_s=120, max_run_s=900):
        if not str(model or "").strip():
            raise ValueError("Set harness.model or HARNESS_MODEL before starting the Harness")
        self.model = str(model).strip()
        self.observe = observe
        self.execute = execute
        self.max_turns = max(1, min(int(max_turns), 100))
        self.timeout_s = max(1, int(timeout_s))
        self.max_run_s = max(1, int(max_run_s))
        self.endpoint = (api_base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        if not self.endpoint.endswith("/responses"):
            self.endpoint += "/responses"
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.stopped = stopped
        self.clear_table = False
        self.required_items = Counter()
        self.placed_items = Counter()
        self.failed_picks = []
        self.pick_tracks = {}
        self.held_name = None
        self.source_empty = False
        self.place_enabled = place_enabled
        self.holding = False
        self.placed = False
        self.allow_held_finish = False
        self.requires_pick = False
        self.requires_place = False
        self.objects = objects
        self.last_observed = 0
        self.last_observed_turn = 0
        self.last_action_observation = 0
        self.response_turn = 0
        self.action_blocked = False
        self.finished = False
        self.finish_summary = ""
        self.finish_status = ""
        self.tools = [
            {"type": "function", "name": "execute_action",
             "description": "Execute one available calibrated object action. Requires a fresh observation after the previous action.",
             "parameters": {"type": "object", "properties": {
                 "object": {"type": "string", "enum": sorted(objects)},
                 "instance_id": {"type": "string", "description": "Exact instance ID from the latest observation."},
                 "action": {"type": "string", "enum": sorted({a for acts in objects.values() for a in acts})}},
                 "required": ["object", "instance_id", "action"],
                 "additionalProperties": False}, "strict": True},
            {"type": "function", "name": "finish",
             "description": "End the task after checking fresh visual evidence.",
             "parameters": {"type": "object", "properties": {
                 "status": {"type": "string", "enum": ["success", "failure", "give_up"]},
                 "summary": {"type": "string"}},
                 "required": ["status", "summary"], "additionalProperties": False},
             "strict": True},
        ]

        if place_enabled:
            self.tools.append({"type": "function", "name": "place_at_location",
                               "description": "Use the previous picking arm to release the held object at the calibrated nearby home/location waypoint.",
                               "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                               "strict": True})

    def _request(self, payload):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Harness model API returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Harness model API connection failed: {error.reason}") from error

    def select_vocabulary(self, instruction, jpeg):
        """Ask the vision model for an inventory of the unannotated tabletop."""
        self._check_stop()
        tool = {"type": "function", "name": "set_sam_vocabulary",
                "description": "Report visible movable tabletop objects grouped by SAM prompt.",
                "parameters": {"type": "object", "properties": {"items": {"type": "array", "items": {
                    "type": "object", "properties": {"prompt": {"type": "string"}, "count": {"type": "integer"}},
                    "required": ["prompt", "count"], "additionalProperties": False}}},
                    "required": ["items"], "additionalProperties": False}, "strict": True}
        response = self._request({
            "model": self.model, "instructions": (
                "Inspect the raw front camera image before planning. Identify and count visible movable "
                "objects on the source tabletop. Include task-relevant containers. Ignore the robot, "
                "furniture and background. Use one short English visual noun phrase per category. "
                "Use a supplied calibrated category exactly if it accurately describes the object. "
                "For other objects give their actual category. Do not force an object into a known class. "
                "Return an empty list if none are visible. The count is a visual estimate."),
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": json.dumps({"task": instruction,
                 "calibrated_categories": [name.replace("_", " ") for name in self.objects]}, ensure_ascii=False)},
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + b64encode(jpeg).decode("ascii")}]}],
            "tools": [tool], "tool_choice": {"type": "function", "name": tool["name"]},
            "parallel_tool_calls": False, "max_output_tokens": 1200})
        self._check_stop()
        calls = [item for item in response.get("output", []) if item.get("type") == "function_call"]
        if response.get("status") == "incomplete" or len(calls) != 1 or calls[0].get("name") != tool["name"]:
            raise ValueError("Qwen did not return a complete tabletop inventory")
        args = calls[0]["arguments"]
        items = (json.loads(args) if isinstance(args, str) else args)["items"]
        if not isinstance(items, list) or len(items) > 32:
            raise ValueError("Invalid SAM vocabulary")
        counts = {}
        for item in items:
            prompt = " ".join(item["prompt"].lower().replace("_", " ").split())
            count = item["count"]
            if (not re.fullmatch(r"[a-z0-9][a-z0-9 -]{0,63}", prompt)
                    or prompt in counts or type(count) is not int or not 1 <= count <= 100):
                raise ValueError("Invalid SAM prompt or instance count")
            counts[prompt] = count
        return counts

    def run(self, instruction):
        started = time.monotonic()
        history = [{"role": "user", "content": str(instruction).strip()}]
        self.requires_place = bool(re.search(r"放到|放在|放置|放下|放旁边|移至|移到|搬到|挪到|\b(?:place|put|drop|set down)\b", str(instruction), re.I))
        self.requires_pick = bool(re.search(r"拿取|拿起|抓取|抓起|拾起|夹起|\b(?:pick|grasp|grab)\b", str(instruction), re.I))
        # Finishing with a loaded gripper requires an explicit pick-only goal.
        pick_targets = "|".join(re.escape(n.replace("_", " ")) for n in
                                (*self.objects, "玩具", "试管", "笔", "黄色螺丝刀", "物体"))
        self.allow_held_finish = not self.requires_place and bool(re.fullmatch(
            rf"(?:请)?(?:只需|只要|只)?(?:拿起|抓起|拾起|抓取|夹起)(?:桌面上的|桌上的)?\s*(?:{pick_targets})"
            rf"(?:[，,；;](?:确认)?抓稳后结束)?[。！! ]*|(?:pick up|grab) (?:the )?(?:{pick_targets})[.! ]*",
            str(instruction).strip(), re.I))
        self.clear_table = self.requires_place and bool(re.search(
            r"(?:桌面|桌子|桌)(?:上|上的|的)*(?:所有|全部|两个|两件)?(?:的)?(?:物体|东西|物品)|(?:all|both) (?:the )?(?:objects|items)", str(instruction), re.I))
        # Only bind the fixed destination for a simple affirmative instruction.
        # More complex directions stay with the planner.
        auto_place = self.place_enabled and bool(re.fullmatch(
            r"(?:请)?(?:把|将)?(?:桌面上|桌上|桌子上)?(?:的)?(?:所有|全部|两个|两件)?(?:的)?"
            r"(?:物体|物品|东西|" + "|".join(re.escape(n) for n in self.objects) + r")"
            r"(?:都|全部)?(?:放到|放在|放置到|移至|移到|搬到|挪到|放)(?:旁边|一旁|location)[。！! ]*",
            str(instruction).strip(), re.I))
        instructions = SYSTEM_PROMPT + " After a confirmed empty grasp, choose an eligible pick from the fresh scene. Prefer another eligible task target before retrying. An exhausted target cannot be picked again."
        if auto_place:
            instructions += " For this task the executor automatically performs home/location after each verified pick. Select the next object to pick from the latest scene."
        self._check_stop()
        self._append_scene(history)
        print(f"[Harness] initial observation {time.monotonic()-started:.2f}s", flush=True)
        calls = 0
        if auto_place and self._table_cleared():
            return self._clearance_result(calls)
        for turn in range(self.max_turns):
            self._check_stop()
            if time.monotonic() - started >= self.max_run_s:
                raise TimeoutError(f"Harness exceeded its {self.max_run_s}-second run limit")
            self.response_turn = turn + 1
            request_start = time.monotonic()
            response = self._request({
                "model": self.model,
                "instructions": instructions,
                "input": history,
                "tools": self.tools,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "max_output_tokens": 1200,
            })
            self._check_stop()
            if response.get("status") == "incomplete":
                details = response.get("incomplete_details") or {}
                raise RuntimeError(f"Harness model response was incomplete: {details}")
            output = response.get("output") or []
            history.extend(output)
            tool_calls = [item for item in output if item.get("type") == "function_call"]
            if not tool_calls:
                raise RuntimeError("Harness model stopped without calling finish")

            print(f"[Harness] API turn={turn+1} elapsed={time.monotonic()-request_start:.2f}s tools={[c.get('name') for c in tool_calls]}", flush=True)
            for call in tool_calls:
                self._check_stop()
                calls += 1
                if calls > self.max_turns * 3:
                    raise RuntimeError("Harness reached its action/observation call limit")
                name = call.get("name")
                try:
                    raw_arguments = call.get("arguments") or "{}"
                    arguments = raw_arguments if isinstance(raw_arguments, dict) else json.loads(raw_arguments)
                    result = self._dispatch(name, arguments)
                except Exception as error:
                    result = {"ok": False, "error": f"{type(error).__name__}: {error}", "no_execution": True}
                tool_output = {"type": "function_call_output", "call_id": call["call_id"],
                                "output": json.dumps(result, ensure_ascii=False)}
                history.append(tool_output)
                if self.action_blocked:
                    raise RuntimeError(result.get("error") or "Action outcome requires operator verification")
                if name in {"execute_action", "place_at_location"} and not result.get("no_execution"):
                    self._append_scene(history)
                    if auto_place and name == "execute_action" and result.get("ok") and self.holding:
                        self._check_stop()
                        placement = self._dispatch("place_at_location", {}, local=True)
                        if not placement.get("ok") or not self.placed:
                            raise RuntimeError(f"Local location failed: {placement}")
                        print("[Harness] local home/location completed", flush=True)
                        tool_output["output"] = json.dumps(dict(result, placement=placement), ensure_ascii=False)
                        self._append_scene(history)
                    if auto_place and self._table_cleared():
                        return self._clearance_result(calls)
                if self.finished:
                    return {"status": self.finish_status, "summary": self.finish_summary,
                            "turns": turn + 1, "tool_calls": calls}
        raise RuntimeError(f"Harness exceeded its {self.max_turns}-turn limit without finishing")

    def _table_cleared(self):
        return (self.clear_table and self.source_empty and not self.holding and not self.action_blocked
                and not (self.required_items - self.placed_items)
                and self.last_observed > self.last_action_observation)

    def _clearance_result(self, calls):
        self._check_stop()
        return {"status": "success", "summary": f"工作区已清空，已完成放置 {dict(self.placed_items)}",
                "turns": self.response_turn, "tool_calls": calls}

    def _check_stop(self):
        if self.stopped():
            raise RuntimeError("Harness run stopped")

    def _append_scene(self, history):
        for attempt in range(2):
            self._check_stop()
            observation = self.observe()
            self._check_stop()
            if observation.get("ok"):
                break
            print(f"[Harness] capture {attempt + 1} failed: {observation.get('error')}", flush=True)
        else:
            raise RuntimeError("No fresh scene after two capture attempts")
        self.pick_tracks = {}
        candidates = [o for o in observation["objects"] if "pick" in o["available_actions"]]
        def is_near(track, item):
            xyz = (item.get("pose") or {}).get("position_m")
            return (track["name"] == item["name"] and track["xyz"] and xyz
                    and math.dist(track["xyz"], xyz) <= 0.03)

        matches = [[o for o in candidates if is_near(t, o)] for t in self.failed_picks]
        for item in candidates:
            obj = item["name"]
            xyz = (item.get("pose") or {}).get("position_m")
            records = [(t, group) for t, group in zip(self.failed_picks, matches) if t["name"] == obj]
            matched = [t for t, group in records if group == [item]]
            track = matched[0] if len(matched) == 1 else None
            if len(records) == 1 and sum(o["name"] == obj for o in candidates) == 1:
                track = records[0][0]
            ambiguous = track is None and any(not group or item in group for _, group in records)
            if track is not None and xyz:
                track["xyz"] = xyz
            if track is None:
                track = {"name": obj, "xyz": xyz, "misses": 0}
            self.pick_tracks[item["instance_id"]] = track
            if ambiguous or track["misses"] >= 3:
                item["available_actions"] = [a for a in item["available_actions"] if a != "pick"]
                item["pick_blocked"] = True
            elif track["misses"]:
                item["remaining_pick_attempts"] = 3 - track["misses"]
        self.blocked_picks = {o["instance_id"] for o in candidates if o.get("pick_blocked")}
        if (self.clear_table and not self.holding and self.failed_picks and observation.get("inventory_complete")
                and all(o.get("pick_blocked") for o in candidates)):
            raise RuntimeError("桌面未清空：空抓后没有可继续抓取的目标（达到次数上限或无法确认原目标）")
        if self.clear_table:
            names = Counter(o["name"] for o in candidates)
            if not self.holding:
                self.required_items |= names + self.placed_items
            self.source_empty = not names and observation.get("inventory_complete") is True
            observation["table_progress"] = {"remaining_visible": dict(names), "required": dict(self.required_items),
                                             "placed": dict(self.placed_items), "empty_confirmed": self.source_empty}
        self.last_observed += 1
        self.last_observed_turn = self.response_turn
        observation["observation_id"] = self.last_observed
        image = observation.pop("_image_data", None)
        content = [{"type": "input_text", "text": "Latest scene: " + json.dumps(observation, ensure_ascii=False)}]
        if image:
            content.append({"type": "input_image", "image_url":
                            f"data:{image['mime_type']};base64,{b64encode(image['data']).decode('ascii')}"})
        history[:] = [item for item in history if not (
            item.get("role") == "user" and isinstance(item.get("content"), list)
            and item["content"][0].get("text", "").startswith("Latest scene: "))]
        history.append({"role": "user", "content": content})

    def _dispatch(self, name, arguments, *, local=False):
        if name in {"execute_action", "place_at_location"}:
            if self.action_blocked:
                raise ValueError("Physical action is blocked after an uncertain result; operator check is required")
            if not local and self.last_observed_turn >= self.response_turn:
                raise ValueError("Use the observation returned in the previous model turn before acting")
            if self.last_observed <= self.last_action_observation:
                raise ValueError("A fresh scene is required after the previous action")
            placing = name == "place_at_location"
            if placing:
                if not self.place_enabled or not self.holding or arguments:
                    raise ValueError("Placement requires a confirmed pick in this run and the configured location tool")
                arguments = {"object": "home", "instance_id": "home", "action": "location"}
            obj = arguments.get("object")
            action = arguments.get("action")
            if self.holding and action == "pick":
                raise ValueError(f"Still holding {self.held_name}; complete placement before picking again")
            if self.clear_table and not placing and (self.holding or action != "pick"):
                raise ValueError("Clear the table one item at a time: pick, verify, then use place_at_location")
            if not placing and (obj not in self.objects or action not in self.objects[obj]):
                raise ValueError(f"Unsupported action {action!r} for object {obj!r}")
            if not arguments.get("instance_id"):
                raise ValueError("instance_id is required")
            if action == "pick" and arguments["instance_id"] in self.blocked_picks:
                raise ValueError("Pick retry limit reached or target identity uncertain; choose another eligible target")
            self.last_action_observation = self.last_observed
            try:
                result = self.execute(**arguments)
            except Exception as error:
                result = {"ok": False, "error": f"Action outcome may be uncertain: {error}",
                          "execution_status": "unknown", "operator_check_required": True}
            if not isinstance(result, dict):
                result = {"ok": False, "error": "Action adapter returned an invalid result",
                          "execution_status": "unknown", "operator_check_required": True}
            track = self.pick_tracks.get(arguments["instance_id"])
            if action == "pick" and result.get("empty_grasp_recovered"):
                if track is None:
                    self.action_blocked = True
                else:
                    if track not in self.failed_picks:
                        self.failed_picks.append(track)
                    track["misses"] += 1
                    result["remaining_pick_attempts"] = 3 - track["misses"]
                    print(f"[Harness] empty grasp {obj}: {track['misses']}/3", flush=True)
            if result.get("execution_status") == "unknown" or result.get("operator_check_required") or result.get("verification_failed"):
                self.action_blocked = True
            if result.get("ok") and result.get("execution_status") == "completed":
                if placing or (action == "place" and self.holding):
                    self.placed_items[self.held_name] += 1
                    self.held_name = None
                    self.placed, self.holding = True, False
                elif action == "pick":
                    verdict = result.get("siglip2") or {}
                    self.holding = (verdict.get("matched") is True
                                    and verdict.get("camera") in ("left", "right")
                                    and verdict.get("actual") == "grasping")
                    if self.holding and track in self.failed_picks:
                        self.failed_picks.remove(track)
                    self.held_name = obj if self.holding else None
                    self.placed = False
                    if not self.holding:
                        self.action_blocked = True
                        result = dict(result, ok=False, operator_check_required=True,
                                      error="Pick completed without a confirmed wrist SigLIP2 grasp")
            if not result.get("ok"):
                print(f"[Harness] {name}: {result.get('error')}", flush=True)
            return result
        if name == "finish":
            if self.last_observed_turn >= self.response_turn:
                raise ValueError("Use the observation returned in the previous model turn before finishing")
            if self.last_observed <= self.last_action_observation:
                raise ValueError("Observe the scene after the last action before finishing")
            status = arguments.get("status")
            summary = str(arguments.get("summary") or "").strip()
            if status not in {"success", "failure", "give_up"} or not summary:
                raise ValueError("finish requires a valid status and evidence summary")
            if status == "success" and self.holding and (not self.allow_held_finish or self.placed_items):
                raise ValueError(f"Still holding {self.held_name}; the source being empty does not confirm release. "
                                 "For the nearby destination call place_at_location, then check the new scene.")
            if status == "success" and self.clear_table and (
                    self.holding or not self.source_empty or self.required_items - self.placed_items):
                raise ValueError("Table not cleared: place every required item and obtain a fresh empty source observation")
            if status == "success" and self.requires_pick and not (self.holding or self.placed):
                raise ValueError("Successful pick requires wrist SigLIP2 grasp confirmation")
            if status == "success" and (self.action_blocked or (self.requires_place and not self.placed and not (self.clear_table and not self.required_items))):
                raise ValueError("Cannot claim success without confirmed execution of the required actions, including requested placement")
            self.finished = True
            self.finish_status = status
            self.finish_summary = summary
            return {"ok": True, "status": status, "summary": summary}
        raise ValueError(f"Unknown Harness tool: {name}")
