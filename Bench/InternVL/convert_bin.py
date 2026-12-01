import json
import re

# File paths
input_file = "internvl_results_qa_1B_area.json"
output_file = "output.json"

# ----------------------------------------
# YES / NO extraction pattern
# ----------------------------------------
yes_no_pattern = r"\b(yes|no)\b"


# ----------------------------------------
# MCQ extraction function
# ----------------------------------------
def extract_answer(response):
    if not response:
        return None

    text = response.strip().upper()

    # 1. Exact answer only: "A" / "B" / "C" / "D"
    if re.fullmatch(r"[ABCD]", text):
        return text

    # 2. Answer with delimiters: a) (a) a. a:
    match = re.search(r"[\(\[]?\s*([ABCD])\s*[\)\].:]", text)
    if match:
        return match.group(1)

    # 3. Explicit answer phrases
    patterns = [
        r"答案是\s*[\(\[]?\s*([ABCD])",
        r"答案为\s*[\(\[]?\s*([ABCD])",
        r"选\s*([ABCD])",
        r"选择\s*([ABCD])",
        r"ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
        r"THE ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
        r"CORRECT ANSWER\s*(IS|:)?\s*[\(\[]?\s*([ABCD])",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.groups()[-1]

    return None


# ----------------------------------------
# Read JSON data
# ----------------------------------------
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# ----------------------------------------
# Process each result
# ----------------------------------------
for item in data.get("results", []):
    response_text = item.get("response", "")

    # Case 1: MCQ type
    if item.get("type") == "mcq":
        pass
        mcq_answer = extract_answer(response_text)
        if mcq_answer:
            item["predicted_answer"] = mcq_answer.lower()

    # Case 2: Binary type (YES / NO)
    elif item.get("type") == "binary" and response_text:
        answer = response_text.strip().lower().rstrip(".")
        if answer in ["yes", "no"]:
            item["predicted_answer"] = answer

# ----------------------------------------
# Write updated data back
# ----------------------------------------
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Processed {len(data.get('results', []))} entries and saved to {output_file}.")
