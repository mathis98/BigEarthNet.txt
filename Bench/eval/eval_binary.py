import json
import argparse

def main(args):
    with open(args.input, "r") as f:
        data = json.load(f)
    results = data["results"]

    output = []

    for category in ['presence', 'area', 'count', 'adjacency', None]:
        correct = incorrect = unexpected = count = 0
        for result in results:
            if result["type"] != "binary":
                continue
            if category is not None:
                if result["category"] != category:
                    continue

            # valid sample
            count+= 1
            
            if data["model"] in ["LHRS-Bot", "GLM-4.6V-Flash"]:
                prediction = result["predicted_answer"].strip().lower()
            else:
                prediction = result["response"].strip().lower()

            if not prediction.startswith("yes") and not prediction.startswith("no"):
                unexpected += 1
                incorrect += 1
                continue

            if prediction.startswith(result["gt_answer"]):
                correct += 1
            else:
                incorrect += 1

        if ((correct + incorrect) > 0) or (unexpected > 0):
            accuracy = correct / (correct + incorrect) if (correct + incorrect) > 0 else 0
            output.append(
                {
                    "category": category if category is not None else "all",
                    "count": count,
                    "unexpected": unexpected,
                    "accuracy": accuracy,
                }
            )

    for o in output:
        print(f"Category: {o['category']}, #Samples: {o['count']}, Unexpected: {o['unexpected']}, Accuracy: {o['accuracy'] * 100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)

    args = parser.parse_args()
    main(args)