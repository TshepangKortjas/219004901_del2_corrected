"""Simple project helper text for the UI."""

ANSWERS = {
    "pipeline": "Pipeline 1 uses object detection + action relevance + highlight scoring. Pipeline 2 is a motion-energy baseline for comparison.",
    "ors": "ORS means Object Relevance Score. It uses person count, sport-object presence, and detection confidence.",
    "ars": "ARS means Action Relevance Score. It estimates temporal activity from short clips.",
    "metrics": "Precision, recall, and F1 can be computed when manual ground-truth labels are provided.",
}


def answer_question(question: str) -> str:
    q = question.lower()
    for key, answer in ANSWERS.items():
        if key in q:
            return answer
    return "This project selects explainable sport highlight candidates using two pipelines and compares them when labels are available."
