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
