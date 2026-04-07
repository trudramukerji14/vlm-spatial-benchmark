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
    "METRIC DISTANCES (measured from 3D reconstruction — use these as ground truth, do not estimate your own):\n"
    "{distances_str}\n\n"
    "Workers are highlighted with yellow boxes in the image.\n\n"
    "A worker is AT RISK if ANY of the following apply:\n"
    "- They are close to (within 3m of) machinery (high proximity risk)\n"
    "- They are in the operator's blind spot (typically rear or sides of the machine) and near the machine\n"
    "- If they are far away from the machines than they are safe from them\n"
    "Use the metric distances as context but also apply your visual judgment about "
    "the worker's position relative to the machine's orientation and blind spots.\n\n"
    "Respond in this exact format:\n\n"
    "MACHINERY: [describe the heavy machinery visible and its orientation]\n\n"
    "AT-RISK WORKERS:\n"
    "- [brief description e.g. 'worker in orange jacket'] | "
    "Distance: [from metric data] | "
    "Reason: [proximity / blind spot / swing radius — one sentence]\n\n"
    "NOT AT RISK: [briefly list workers with their measured distances]\n\n"
    "If no workers are at risk, state: 'No violations detected.'"
)
