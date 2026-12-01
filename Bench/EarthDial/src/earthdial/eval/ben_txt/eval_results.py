import json
import re
from pprint import pprint

def eval_vqa(results_file, categories=None, difficulties=None, filtered=False):
    # with open(results_file, 'r') as f:
    #     results = [json.loads(line) for line in f]
    with open(results_file, 'r') as f:
        data = json.load(f)
    results = data['results']

    unexpected_ids = set()
    output = []

    none_overlap_keys = None
    if filtered:
        with open('./src/earthdial/eval/ben_txt/non_overlap_keys_earthdial_bench.json', 'r') as f:
            none_overlap_keys = set(json.loads(line)["patch_id"] for line in f)

    for category in categories:
        for answer in ['yes', 'no', None]:
            for difficulty in difficulties:
                correct = 0
                incorrect = 0

                unexpected = 0

                for result in results:
                    if filtered:
                        if result['patch_id'] not in none_overlap_keys:
                            continue
                    if category is not None:
                        if result['category'] != category:
                            continue
                    if answer is not None:
                        if result['gt_answer'] != answer:
                            continue
                    if difficulty is not None:
                        if result['difficulty'] != difficulty:
                            continue

                    prediction = result['response'].strip().lower()
                    if not prediction.startswith('yes') and not prediction.startswith('no'):
                        unexpected += 1
                        unexpected_ids.add(result['ID'])
                        continue
                    if prediction.startswith(result['gt_answer']):
                        correct += 1
                    else:
                        incorrect += 1
        
                accuracy = correct / (correct + incorrect) if (correct + incorrect) > 0 else 0

                if correct + incorrect + unexpected > 0:
                    output.append({
                        'category': category if category is not None else "all",
                        'answer': answer if answer is not None else "all",
                        'difficulty': difficulty if difficulty is not None else "all",
                        'unexpected': unexpected,
                        'accuracy': accuracy
                    })
    
    for o in output:
        print(o)
    exit(0)

    if len(unexpected_ids) > 0:
        if not filtered:
            with open('./src/earthdial/eval/ben_txt/results/unexpected_vqa_answers_ids.txt', 'w') as f:
                for uid in unexpected_ids:
                    f.write(f"{uid}\n")

    if filtered:
        out_file = results_file.replace('results/', 'results/eval_filtered_')
    else:
        out_file = results_file.replace('results/', 'results/eval_')

    with open(out_file, 'w') as f:
        for res in output:
            f.write(json.dumps(res) + '\n') 

def eval_mcq(results_file, categories=None, filtered=False):
    with open(results_file, 'r') as f:
        results = [json.loads(line) for line in f]

    unexpected_ids = set()
    output = []

    none_overlap_keys = None
    if filtered:
        with open('./src/earthdial/eval/ben_txt/non_overlap_keys_earthdial_bench.json', 'r') as f:
            none_overlap_keys = set(json.loads(line)["patch_id"] for line in f)

    # This pattern extracts the answers for options a), b), c), and d)
    # It captures everything after each option label up to the next option label or for option d) the end of the string or a newline.
    pattern = r"([a-d])\)\s*(.*?)(?=\s*,\s*[a-d]\)|\s*(?:\\n|\n|$))"

    for category in categories:
        for answer in ['a', 'b', 'c', 'd', None]:
    
            correct = 0
            incorrect = 0
            unexpected = 0

            for result in results:
                if filtered:
                    if result['sample_metadata']['patch_id'] not in none_overlap_keys:
                        continue
                if category is not None:
                    if result['sample_metadata']['category'] != category:
                        continue
                if answer is not None:
                    if result['annotation'] != answer:
                        continue
                
                answer_letter = result['answer'][0].lower()
                if answer_letter not in ['a', 'b', 'c', 'd']:
                    # Test if the model outputs the full answer text instead of just the letter
                    possible_answers = re.findall(pattern, result['question'])
                    predicted_text = result['answer'].strip().lower()
                    answer_letter = None
                    for (letter, text) in possible_answers:
                        if text.strip().lower() in predicted_text:
                            answer_letter = letter
                            break
                    if answer_letter is None:
                        unexpected += 1
                        unexpected_ids.add(result['sample_metadata']['ID'])
                        continue
                if answer_letter == result['annotation']:
                    correct += 1
                else:
                    incorrect += 1

            accuracy = correct / (correct + incorrect) if (correct + incorrect) > 0 else 0
            
            if correct + incorrect + unexpected > 0:
                output.append({
                    'category': category if category is not None else "all",
                    'answer': answer if answer is not None else "all",
                    'unexpected': unexpected,
                    'accuracy': accuracy
                })

    if len(unexpected_ids) > 0:
        if not filtered:
            with open('./src/earthdial/eval/ben_txt/results/unexpected_mcq_answers_ids.txt', 'w') as f:
                for uid in unexpected_ids:
                    f.write(f"{uid}\n")

    if filtered:
        out_file = results_file.replace('results/', 'results/eval_filtered_')
    else:
        out_file = results_file.replace('results/', 'results/eval_')

    with open(out_file, 'w') as f:
        for res in output:
            f.write(json.dumps(res) + '\n')

if __name__ == "__main__":
    eval_vqa(
        './src/earthdial/eval/ben_txt/results/earthdial_ben_ms/bench_data/BigEarthNet_S2_binary_single_word_ben_processing.json',
        categories=['presence', 'area', 'count', 'adjacency', 'relative_position', None],
        difficulties=['easy', 'medium', 'hard', None],
        filtered=False
    )
    
    # eval_mcq(
    #     './src/earthdial/eval/ben_txt/results/BigEarthNet_RGB_mcq.jsonl',
    #     ['presence', 'area', 'count', 'adjacency', 'relative_position', 'country', 'season', 'climate_zone', None],
    #     filtered=False
    # )
