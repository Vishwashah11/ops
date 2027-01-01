"""The companies the agent can work for. COMPANY in .env picks one.

Each company has its own documents, search index, severity names and test questions, so they never mix."""

COMPANIES = {
    "northwind": {
        "name": "Northwind Logistics",
        "notice": "Northwind Logistics is a fictional company.",
        "documents": "IT policy, leave policy, customer refund policy, on-call runbook",
        "severity_source": "the on-call runbook",
        "severities": ("SEV-1", "SEV-2", "SEV-3"),
        "top_k": 4,
        "chunk_size": 600,
        # calibrated from raw + rewritten query distances (n01 0.307-0.315; u01-u04 rewritten 0.326-0.439)
        "max_distance": 0.32,
        "prompt_note": "",
        "examples": ["How many leave days can I carry over, and when do they expire?",
                     "Does the company pay for gym memberships?",
                     "My laptop screen is cracked. Please raise a ticket for it.",
                     "Payments are failing for many customers on the booking site. Alert the team."],
    },
    "gitlab": {
        "name": "GitLab",
        "notice": "Uses GitLab's public handbook. Not affiliated with GitLab.",
        "documents": "time off and leave, expenses and travel, acceptable use, passwords, laptops, "
                     "access requests, incident management",
        "severity_source": "the incident severity table in the incident management page",
        "severities": ("S1", "S2", "S3", "S4"),
        "top_k": 6,
        "chunk_size": 1000,
        # eval/gitlab/calibration.json: answerable 0.226-0.306, unanswerable 0.334-0.401
        "max_distance": 0.32,
        "prompt_note": "\nThis is a demo built on GitLab's public handbook. It is not an official GitLab tool.",
        "examples": ["How many weeks of paid parental leave do I get?",
                     "What is the hotel limit per night on a business trip?",
                     "Does the company pay for gym memberships?",
                     "My laptop battery is failing. Please raise a ticket for it.",
                     "The service is completely down for all customers. Check the severity and alert the team."],
    },
}
