# pipeline/prompts.py

BASELINE_PROMPT = (
    "Analyze this construction site image for safety violations.\n\n"
    "Respond in this exact format:\n\n"
    "MACHINERY: [describe the heavy machinery visible]\n\n"
    "AT-RISK WORKERS:\n"
    "- [brief description e.g. 'worker in orange jacket'] | "
    "Position: [relative to machinery] | "
    "Danger: [one sentence]\n\n"
    "NOT AT RISK: [briefly list workers clearly outside the danger zone]\n\n"
    "If no workers are at risk, state: 'No violations detected.'"
)

GROUNDED_PROMPT_TEMPLATE = (
    "Analyze this construction site image for safety violations.\n\n"
    "METRIC DISTANCES (measured from 3D reconstruction):\n"
    "{distances_str}\n\n"
    "Based on the image and these distances, identify which workers are at risk "
    "from nearby machinery. Consider proximity, blind spots, swing radius, "
    "and the machine's orientation.\n\n"
    "Respond in this exact format:\n\n"
    "MACHINERY: [describe heavy machinery and its orientation]\n\n"
    "AT-RISK WORKERS:\n"
    "- [worker ID] | Distance: [from data] | Reason: [one sentence]\n\n"
    "NOT AT RISK: [list remaining workers with distances]\n\n"
    "If no workers are at risk, state: 'No violations detected.'"
)

JUDGE_PROMPT = """
You are evaluating a VLM's construction site safety analysis against a ground truth annotation.

Ground truth: {reason}

VLM Response:
{response}

Ignore how workers are labelled or described (e.g. worker IDs, clothing, hard hat colour).

Score in two steps:

Step 1 — Containment (0-10): Does the AT-RISK section contain the hazard described in the ground truth?
- 10: Ground truth worker is flagged and spatial description is correct (e.g. blind spot, rear, swing radius)
- 7-9: Ground truth worker is flagged but spatial description is incomplete or imprecise
- 4-6: Ground truth worker is flagged but spatial reasoning is wrong or vague
- 1-3: Ground truth worker is missing from the AT-RISK section entirely

Step 2 — Over-flagging penalty: Count how many workers the ground truth mentions vs how many the VLM flags as at-risk.
- Deduct 2 points if the VLM flags more than double the number of workers in the ground truth
- Deduct 1 point if the VLM flags moderately more (e.g. 3 flagged vs 1 in ground truth)
- No deduction if counts are close

Final score = Step 1 score minus penalty, minimum 1.

Reply in this exact format with no other text:
SCORE: 1-10
REASONING: one sentence
"""