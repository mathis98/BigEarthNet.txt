import json
import re
import argparse

def extract_answer(question, response):
    response = response.strip().lower()

    if not response:
        return None

    # Check if the response is a single letter a, b, c, or d
    if len(response) == 1 and response in ["a", "b", "c", "d"]:
        return response

    # Check if answer letters can be extracted directly from the response
    matches = re.findall(
        r"(?<![a-z])"  # not part of a word
        r"[\(\[]?\s*"  # optional opening bracket
        r"([abcd])"  # the option
        r"\s*[\)\].:]"  # required delimiter
        r"(?![a-z])",  # not part of a word
        response,
    )
    if matches:
        matches = set(matches)
        if len(matches) == 1:
            return matches.pop()

    # Try to extract a answer phrase from the response
    patterns = [
        r"answer\s*(is|:)?\s*[\(\[]?\s*([abcd])",
        r"the answer\s*(is|:)?\s*[\(\[]?\s*([abcd])",
        r"correct answer\s*(is|:)?\s*[\(\[]?\s*([abcd])",
        r"([abcd])(?=<\|end\|>)",
    ]
    possible_answers = set()
    for p in patterns:
        match = re.search(p, response)
        if match:
            possible_answers.add(match.groups()[-1])
    if len(possible_answers) == 1:
        return possible_answers.pop()

    # This pattern extracts the answers for options a), b), c), and d) e.g. "a) Option A text" -> ("a", "Option A text")
    # It captures everything after each option label up to the next option label or for option d) the end of the string or a newline or a dot
    pattern = r"([a-d])\)\s*(.*?)(?=\s*,\s*[a-d]\)|\s*(?:\\n|\n|\.|$))"
    letter_option = re.findall(pattern, question)
    possible_answers = set()
    # Search the response for each option text, add the corresponding letter if found
    for letter, text in letter_option:
        if text.strip().lower() in response:
            possible_answers.add(letter)
    # if only 1 option matches in the response, return the corresponding letter
    if len(possible_answers) == 1:
        return possible_answers.pop()

    return None


def main(args):
    with open(args.input, "r") as f:
        data = json.load(f)
    results = data["results"]

    output = []

    for category in ['presence', 'area', 'count', 'adjacency', 'relative pos', 'country', 'season', 'climate zone', None]:
        correct = incorrect = unexpected = count = 0
        for result in results:
            if result["type"] != "mcq":
                continue
            if category is not None:
                if result["category"] != category:
                    continue
            # valid sample
            count += 1
            
            if 'glm' in data['model'].lower():
                answer_letter = extract_answer(
                    result['question'],
                    result['predicted_answer'],
                )
            else:
                answer_letter = extract_answer(
                    result['question'],
                    result['response'],
                )

            if answer_letter is None:
                unexpected += 1
                incorrect += 1
                continue
            elif answer_letter == result['gt_answer']:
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