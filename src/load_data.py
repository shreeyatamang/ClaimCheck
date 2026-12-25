import json

LABELS = {
    "Entailment": "supported",
    "Contradiction": "contradicted",
    "NotMentioned": "not_found",
}


def load_cases(split):
    with open(f"data/{split}.json", encoding="utf-8") as f:
        data = json.load(f)

    cases = []
    for doc in data["documents"]:
        sentences = [doc["text"][start:end] for start, end in doc["spans"]]
        answers = doc["annotation_sets"][0]["annotations"]

        for key, answer in answers.items():
            cases.append({
                "claim": data["labels"][key]["hypothesis"],
                "sentences": sentences,
                "label": LABELS[answer["choice"]],
                "evidence": answer["spans"],
            })
    return cases


if __name__ == "__main__":
    cases = load_cases("dev")
    print(len(cases), "cases")
    print(cases[0]["claim"])
    print(cases[0]["label"])