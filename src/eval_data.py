"""Labeled examples for evaluating the orchestrator's routing decision.

Each example matches ClassificationResult in src.state:
  tasks: list of {worker, task_description}
  requires_synthesis: true only when more than one worker must answer

Workers are hr_worker, it_worker, and escalation_worker.
"""

ORCHESTRATOR_DATASET_NAME = "smileyface-orchestrator-routing"

EVAL_DATA = [
    # --- HR only ---
    {
        "inputs": {"question": "What are the overtime policies?"},
        "outputs": {
            "tasks": [
                {
                    "worker": "hr_worker",
                    "task_description": "Explain the overtime policies.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    {
        "inputs": {"question": "How many days of annual leave do employees get?"},
        "outputs": {
            "tasks": [
                {
                    "worker": "hr_worker",
                    "task_description": "Explain how many days of annual leave employees get.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    {
        "inputs": {"question": "How do stock options vest?"},
        "outputs": {
            "tasks": [
                {
                    "worker": "hr_worker",
                    "task_description": "Explain how stock options vest.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    # --- IT only ---
    {
        "inputs": {"question": "My laptop will not connect to the office Wi-Fi."},
        "outputs": {
            "tasks": [
                {
                    "worker": "it_worker",
                    "task_description": "Help with a laptop that will not connect to the office Wi-Fi.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    {
        "inputs": {"question": "How do I reset my email password?"},
        "outputs": {
            "tasks": [
                {
                    "worker": "it_worker",
                    "task_description": "Explain how to reset an email password.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    # --- Mixed HR and IT ---
    {
        "inputs": {
            "question": "What are the bribery policies, and how to fix my printer connectivity issue?"
        },
        "outputs": {
            "tasks": [
                {
                    "worker": "hr_worker",
                    "task_description": "Explain the bribery policies.",
                },
                {
                    "worker": "it_worker",
                    "task_description": "Help with printer connectivity issues.",
                },
            ],
            "requires_synthesis": True,
        },
    },
    {
        "inputs": {
            "question": "How do I request parental leave, and how do I set up the VPN?"
        },
        "outputs": {
            "tasks": [
                {
                    "worker": "hr_worker",
                    "task_description": "Explain how to request parental leave.",
                },
                {
                    "worker": "it_worker",
                    "task_description": "Explain how to set up the VPN.",
                },
            ],
            "requires_synthesis": True,
        },
    },
    # --- Existing ticket ---
    {
        "inputs": {"question": "What is the status of ticket IBD-8?"},
        "outputs": {
            "tasks": [
                {
                    "worker": "escalation_worker",
                    "task_description": "Look up the status of ticket IBD-8.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    # --- Direct request for a human ---
    {
        "inputs": {"question": "I want to talk to a human agent about this."},
        "outputs": {
            "tasks": [
                {
                    "worker": "escalation_worker",
                    "task_description": "Escalate this request to a human agent.",
                }
            ],
            "requires_synthesis": False,
        },
    },
    # --- Outside HR, IT, and escalation ---
    {
        "inputs": {"question": "What is the weather in Seattle today?"},
        "outputs": {
            "tasks": [],
            "requires_synthesis": False,
        },
    },
]
