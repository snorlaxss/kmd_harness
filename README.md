# KMD Harness

The Gradio Task Harness accepts a natural-language task. It gives the planner
fresh SAM3/FlowPose detections, 6D poses, the annotated scene image, and the
current SigLIP2 state. The planner selects one action at a time from the
calibrated object templates in `MarvinDocker/robotaction/data/tool/tool.yaml`;
it must request a new observation before another action. It cannot send joint
positions or raw trajectories. The existing SigLIP grasp check remains active
for actions that already have a verification configured in the task YAML.

Set `HARNESS_MODEL` (or enter the model in the UI) and `OPENAI_API_KEY` before
starting. `HARNESS_API_BASE_URL` can point to an OpenAI Responses-compatible
endpoint; the default is `https://api.openai.com/v1`. This first version uses
an API key and does not reuse Codex CLI sign-in. `harness.max_turns`,
`harness.timeout_s`, and `harness.max_run_s` in the project config bound model
turns, individual API requests, and total run time.
