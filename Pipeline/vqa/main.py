import duckdb
from duckdb.typing import VARCHAR, FLOAT
import json
import math
from tqdm import tqdm
import random
import bisect
import time
import re
from copy import deepcopy
import os

from templates import *

root_env = os.getenv("DEVENV_ROOT")

# For MCQ question generation
similar_lbls = None
with open(f"{root_env}/vqa/hard_clc19.json", 'r') as f:
    similar_lbls = json.load(f)

non_similar_lbls = {}
for k, v in similar_lbls.items():
    non_similar_lbls[k] = [lbl for lbl in lbl_19_presence_mapping.keys() if lbl not in v and lbl != k]

LBL_19 = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters"
]
LBL_19.sort()

CATEGORIES = ['present', 'area', 'counting', 'adjacency']
# Dictionary with original label names as keys and modified column-accepted names as values
LABELS = {label: label.replace('-', ' ').replace(',', ' ').replace(' ', '') for label in LBL_19}
LABEL_COMBINATIONS = {(label, label2): LABELS[label] + '_' + LABELS[label2] for i, label in enumerate(LABELS) for j, label2 in enumerate(LABELS) if i < j}
DIFFICULTIES = ['easy', 'medium', 'hard']
ANSWERS = ['yes', 'no']

def get_columns(categories=CATEGORIES, labels=LABELS, label_combinations=LABEL_COMBINATIONS, difficulties=DIFFICULTIES, answers=ANSWERS):
    cols = []
    for category in categories:
        if category == 'adjacency':
            for label_comb in label_combinations.values():
                for difficulty in difficulties:
                    for answer in answers:
                        if answer == 'yes' and difficulty != 'easy':
                            continue
                        cols.append(f"{category}__{label_comb}__{difficulty}__{answer}")
        else:
            for label in labels.values():
                for difficulty in difficulties:
                    if difficulty == 'medium':
                        continue
                    for answer in answers:
                        # there is no hard question for present yes
                        if category == 'present' and answer == 'yes' and difficulty == 'hard':
                            continue
                        cols.append(f"{category}__{label}__{difficulty}__{answer}")

    return cols


def create_patch_task_table(con):
    columns = get_columns()

    con.execute(f"""
        create or replace temporary table patch_task_table (
            patch_id VARCHAR,
            {" VARCHAR,".join(columns) + " VARCHAR"}
        )
    ;""")
    
    con.execute(f"""
        insert into patch_task_table by name (
            select
                patch_id
            from
                read_parquet('{root_env}/vqa/bench_ids.parquet')
        )
    ;""")

    con.execute(f"""
        create or replace temporary table out_touching_bench as (
            select o.*
            from out_touching_questions o join patch_task_table using (patch_id)
        );
        create or replace temporary table out_classification_bench as (
            select o.*
            from out_classification_questions o join patch_task_table using (patch_id)
        );
        create or replace temporary table out_area_bench as (
            select o.*
            from out_area_questions o join patch_task_table using (patch_id)
        );
        create or replace temporary table out_counting_questions_bench as (
            select
                o.patch_id,
                lbl_19,
                (case
                    when num_geoms > 1 then 'hard'
                    else 'easy'
                end) as difficulty
            from
                class_areas o join patch_task_table using (patch_id)
        );
    """)

    # Helper function to generate CTEs
    def get_dynamic_cte(category, label, difficulty, answer):
        if category == 'present' or category == 'area':
            if category == 'present':
                table_name = 'classification'
            else:
                table_name = 'area'
            cte = f"""
                questions_in_bench as (
                    select
                        distinct patch_id
                    from
                        out_{table_name}_bench
                    where
                        lbl_19 = '{label}' and
                        difficulty = '{difficulty}' and
                        answer = '{answer}'
                )
            """
        elif category == 'counting':
            cte = f"""
                questions_in_bench as (
                    select
                        distinct patch_id
                    from
                        out_counting_questions_bench
                    where
                        lbl_19 = '{label}' and
                        difficulty = '{difficulty}'
                )
            """
        return cte

    tqdm_bar = tqdm(total=len(columns), unit="columns")

    for category in CATEGORIES:
        if category == 'adjacency':
            for (label_tpl, label_column) in LABEL_COMBINATIONS.items():
                for difficulty in DIFFICULTIES:
                    for answer in ANSWERS:
                        if answer == 'yes' and difficulty != 'easy':
                            continue
                        con.execute(f"""
                            with
                                questions_in_bench as (
                                    select
                                        distinct patch_id
                                    from
                                        out_touching_bench
                                    where
                                        ((l_lbl_19 = '{label_tpl[0]}' and r_lbl_19 = '{label_tpl[1]}') or
                                        (l_lbl_19 = '{label_tpl[1]}' and r_lbl_19 = '{label_tpl[0]}')) and
                                        difficulty = '{difficulty}' and
                                        answer = '{answer}'
                                )
                            update patch_task_table
                            set {category}__{label_column}__{difficulty}__{answer} = (
                                select
                                    case
                                        when vb.patch_id in (select patch_id from questions_in_bench) then 'yes'
                                        else 'no'
                                    end
                                from patch_task_table vb
                                where vb.patch_id = patch_task_table.patch_id and patch_task_table.{category}__{label_column}__{difficulty}__{answer} IS NULL
                            )
                        ;""")
                        tqdm_bar.update(1)
        else:
            for (label, label_column) in LABELS.items():
                for difficulty in DIFFICULTIES:
                    if difficulty == 'medium':
                        continue
                    for answer in ANSWERS:
                        # there is no hard question for present yes
                        if category == 'present' and answer == 'yes' and difficulty == 'hard':
                            continue
                        con.execute(f"""
                            with
                                {get_dynamic_cte(category, label, difficulty, answer)}
                            update patch_task_table
                            set {category}__{label_column}__{difficulty}__{answer} = (
                                select
                                    case
                                        when vb.patch_id in (select patch_id from questions_in_bench) then 'yes'
                                        else 'no'
                                    end
                                from patch_task_table vb
                                where vb.patch_id = patch_task_table.patch_id and patch_task_table.{category}__{label_column}__{difficulty}__{answer} IS NULL
                            )
                        ;""")
                        tqdm_bar.update(1)

    tqdm_bar.close()

    con.execute("""
        DROP TABLE out_touching_bench;
        DROP TABLE out_classification_bench;
        DROP TABLE out_area_bench;
        DROP TABLE out_counting_questions_bench;
    """)



# This generates two distributions for sampling steps up and down from a given anchor point, while the probability decays with the distance from the anchor point
# For values between 0.0 and 1.0 with a step size of 0.1
# Used in area related questions, to modify the bucket size and have larger buckets with lower probability
def make_distributions(base=0.7, step_size = 0.1):
    dists_down, dists_up = {}, {}
    num_steps = int(1.0 / step_size) 

    for i in range(num_steps + 1):
        x = round(i * step_size, 1)

        # downward sampling
        steps_down = [round(j * step_size, 1) for j in range(i+1)]
        weights_down = [base ** (i - j) for j in range(i+1)]

        total = sum(weights_down)
        cum = []
        s = 0
        for w in weights_down:
            s += w
            cum.append(s / total)
        dists_down[x] = (steps_down, cum)

        # upward sampling
        steps_up = [round(j * step_size, 1) for j in range(i, num_steps+1)]
        weights_up = [base ** (j - i) for j in range(i, num_steps+1)]

        total = sum(weights_up)
        cum = []
        s = 0
        for w in weights_up:
            s += w
            cum.append(s / total)
        dists_up[x] = (steps_up, cum)

    return dists_down, dists_up


def sample_from(steps, cum):
    r = random.random()
    return steps[bisect.bisect(cum, r)]

# base indicates the decay, higher base -> distribution is more linear, lower base -> distribution is steeper around the anchor
dists_down, dists_up = make_distributions(base=0.7, step_size=0.1)

def random_step_down(x):
    steps, cum = dists_down[x]
    return sample_from(steps, cum)

def random_step_up(x):
    steps, cum = dists_up[x]
    return sample_from(steps, cum)

# This function generates VQA presence/classification questions by picking a random template and replacing the <CLASSNAME> token with the actual class name.
def vqa_present_questions(con):
    
    def generate_present_question(label: str) -> str:
        if label in ['Coniferous forest', 'Arable land', 'Urban fabric', 'Mixed forest', 'Broad-leaved forest', 'Land principally occupied by agriculture, with significant areas of natural vegetation']:
            templates = yes_no_presence_templates['singular']
        else:
            templates = yes_no_presence_templates['plural']
        templates.extend(yes_no_presence_templates['both'])
        
        template = random.choice(templates)
        question = template.replace("<CLASSNAME>", lbl_19_presence_mapping[label])
        return question

    # Create a Python UDF for generating present questions in DuckDB
    con.create_function("generate_present_question_python", generate_present_question, side_effects=True)
    
    con.execute("""
        create or replace table vqa_classification as (
            select
                patch_id,
                lbl_19,
                generate_present_question_python(lbl_19) as question,
                answer,
                difficulty
            from out_classification_questions
        );"""
    )

    

# This function generates VQA area questions by picking a random template based on the bounds/bucket and answer.
# In the tempalate, the <CLASSNAME> token is replaced with the actual class name and the <LOWER_BOUND> and <UPPER_BOUND> tokens are replaced with the actual bounds.
# Not every template necesessarily includes both bounds, i.e. > lower bound, < upper bound, etc. are also possible.
# The bounds are either given in percentage or in absolute values (sqm, m2, m^2, square meters) with a certain probability (60% for percentage and 10% for others).
# Additionally, the bounds are randomly modified to be a bit larger/smaller to increase the variability of the questions, while larger buckets become less likely to be picked.
def vqa_area_questions(con):

    def generate_area_question_python(label: str, lower_bound: float, upper_bound: float, area_rel: float, area_abs: float, answer: str) -> str:
        # ensure that 0.1000000001 is rounded to 0.1
        lower_bound = round(lower_bound, 1)
        upper_bound = round(upper_bound, 1)
        
        template_candidates = yes_no_area_template_with_constraint['between'].copy()

        if answer == 'yes':
            if area_abs == int(relative_to_absolut_mapping[1.0]):
                template_candidates += yes_no_area_template_with_constraint['== 1440000']
            else:
                template_candidates += yes_no_area_template_with_constraint['< 1440000']

            template_candidates += yes_no_area_template_with_constraint['> lower bound']
            template_candidates += yes_no_area_template_with_constraint['< upper bound']
            # we can descrease the lower bound and increase the upper bound
            lower_bound = random_step_down(lower_bound)
            upper_bound = random_step_up(upper_bound)
        elif area_abs == int(relative_to_absolut_mapping[1.0]):
            template_candidates += yes_no_area_template_with_constraint['< 1440000']
        else:
            template_candidates += yes_no_area_template_with_constraint['== 1440000']

            if area_abs <= int(relative_to_absolut_mapping[lower_bound]):
                template_candidates += yes_no_area_template_with_constraint['> lower bound']
                # we can increase the upper bound for between questions
                upper_bound = random_step_up(upper_bound)
            elif area_abs >= int(relative_to_absolut_mapping[upper_bound]):
                template_candidates += yes_no_area_template_with_constraint['< upper bound']
                # we can decrease the lower bound for between questions
                lower_bound = random_step_down(lower_bound)
            else:
                print(f"Error while transforming lower and upper bound: area_abs {area_abs} area_rel {area_rel} lower_bound {lower_bound} upper_bound {upper_bound} for label {label} with answer {answer}")
                return 'Error'

        template = random.choice(template_candidates)

        question = template.replace("<CLASSNAME>", lbl_19_area_mapping_plural[label])

        unit = random.random()
        if unit < 0.6:
            # use percentage
            question = question.replace("<LOWER_BOUND>", f"{int(lower_bound*100)}%")
            question = question.replace("<UPPER_BOUND>", f"{int(upper_bound*100)}%")
        elif unit < 0.7:
            # use absolute with sqm
            question = question.replace("<LOWER_BOUND>", relative_to_absolut_mapping[lower_bound] + " sqm")
            question = question.replace("<UPPER_BOUND>", relative_to_absolut_mapping[upper_bound] + " sqm")
        elif unit < 0.8:
            # use absolute with m2
            question = question.replace("<LOWER_BOUND>", relative_to_absolut_mapping[lower_bound] + " m2")
            question = question.replace("<UPPER_BOUND>", relative_to_absolut_mapping[upper_bound] + " m2")
        elif unit < 0.9:
            # use absolute with m^2
            question = question.replace("<LOWER_BOUND>", relative_to_absolut_mapping[lower_bound] + " m^2")
            question = question.replace("<UPPER_BOUND>", relative_to_absolut_mapping[upper_bound] + " m^2")
        else:
            # use absolute with square meters
            question = question.replace("<LOWER_BOUND>", relative_to_absolut_mapping[lower_bound] + " square meters")
            question = question.replace("<UPPER_BOUND>", relative_to_absolut_mapping[upper_bound] + " square meters")
        
        return question

    con.create_function("generate_area_question_python", generate_area_question_python, side_effects=True)

    con.execute("""
        create or replace table vqa_area as (
            select
                patch_id,
                lbl_19,
                lower_bound,
                upper_bound,
                rel_area,
                generate_area_question_python(lbl_19, lower_bound, upper_bound, rel_area, abs_area, answer) as question,
                answer,
                difficulty
            from out_area_questions
        );"""
    )


# This function generates VQA adjacency questions by picking a random template and replacing the <CLASSNAME_1> and <CLASSNAME_2> tokens with the actual class names. 
def vqa_touching_questions(con):

    def generate_touching_question(label1: str, label2: str) -> str:
        template = random.choice(yes_no_touching_templates)
        question = template.replace("<CLASSNAME_1>", lbl_19_touching_start_mapping[label1])
        question = question.replace("<CLASSNAME_2>", lbl_19_touching_end_mapping[label2])
        return question
    
    con.create_function("generate_touching_question_python", generate_touching_question, side_effects=True)

    con.execute("""
        create or replace table vqa_touching as (
            select
                patch_id,
                l_lbl_19,
                r_lbl_19,
                generate_touching_question_python(l_lbl_19, r_lbl_19) as question,
                answer,
                difficulty
            from out_touching_questions
        );"""
    )
    

# This function generates VQA counting questions by picking a random template based on the count and answer.
def vqa_geom_counting_questions(con):

    def generate_geom_counting_question_yes(label: str, count: int) -> str:
        template_candidates = []
        if count == 1:
            template_candidates += yes_no_counting["COUNT < 2"]
            template_candidates += yes_no_counting["COUNT < 3"]
            template_candidates += yes_no_counting["COUNT < 4"]
            template_candidates += yes_no_counting["COUNT <= 1"]
            template_candidates += yes_no_counting["COUNT <= 2"]
            template_candidates += yes_no_counting["COUNT == 1"]
            template_candidates += yes_no_counting["COUNT >= 1"]
        elif count == 2:
            template_candidates += yes_no_counting["COUNT < 3"]
            template_candidates += yes_no_counting["COUNT < 4"]
            template_candidates += yes_no_counting["COUNT <= 2"]
            template_candidates += yes_no_counting["COUNT == 2"]
            template_candidates += yes_no_counting["COUNT >= 1"]
            template_candidates += yes_no_counting["COUNT >= 2"]
            template_candidates += yes_no_counting["COUNT > 1"]
        elif count == 3:
            template_candidates += yes_no_counting["COUNT < 4"]
            template_candidates += yes_no_counting["COUNT == 3"]
            template_candidates += yes_no_counting["COUNT >= 1"]
            template_candidates += yes_no_counting["COUNT >= 2"]
            template_candidates += yes_no_counting["COUNT >= 3"]
            template_candidates += yes_no_counting["COUNT > 1"]
            template_candidates += yes_no_counting["COUNT > 2"]
        elif count == 4:
            template_candidates += yes_no_counting["COUNT == 4"]
            template_candidates += yes_no_counting["COUNT >= 1"]
            template_candidates += yes_no_counting["COUNT >= 2"]
            template_candidates += yes_no_counting["COUNT >= 3"]
            template_candidates += yes_no_counting["COUNT >= 4"]
            template_candidates += yes_no_counting["COUNT > 1"]
            template_candidates += yes_no_counting["COUNT > 2"]
            template_candidates += yes_no_counting["COUNT > 3"]
        elif count > 4:
            template_candidates += yes_no_counting["COUNT >= 1"]
            template_candidates += yes_no_counting["COUNT >= 2"]
            template_candidates += yes_no_counting["COUNT >= 3"]
            template_candidates += yes_no_counting["COUNT >= 4"]
            template_candidates += yes_no_counting["COUNT > 1"]
            template_candidates += yes_no_counting["COUNT > 2"]
            template_candidates += yes_no_counting["COUNT > 3"]

        question = random.choice(template_candidates)
        question = question.replace("<CLASSNAME>", lbl_19_area_mapping_plural[label])
        return question
    
    con.create_function("generate_geom_counting_question_yes_python", generate_geom_counting_question_yes, side_effects=True)
    
    con.execute("""
        create or replace temporary table vqa_counting_yes as (
            select
                patch_id,
                lbl_19,
                num_geoms,
                generate_geom_counting_question_yes_python(lbl_19, num_geoms) as question,
                'yes' as answer,
                (case
                    when num_geoms > 1 then 'hard'
                    else 'easy'
                end) as difficulty
            from class_areas
        )
    ;"""
    )

    # No questions
    def generate_geom_counting_question_no(label: str, count: int) -> str:
        template_candidates = []
        if count == 1:
            template_candidates += yes_no_counting["COUNT == 2"]
            template_candidates += yes_no_counting["COUNT == 3"]
            template_candidates += yes_no_counting["COUNT == 4"]
            template_candidates += yes_no_counting["COUNT >= 2"]
            template_candidates += yes_no_counting["COUNT >= 3"]
            template_candidates += yes_no_counting["COUNT >= 4"]
            template_candidates += yes_no_counting["COUNT > 1"]
            template_candidates += yes_no_counting["COUNT > 2"]
            template_candidates += yes_no_counting["COUNT > 3"]
        elif count == 2:
            template_candidates += yes_no_counting["COUNT < 2"]
            template_candidates += yes_no_counting["COUNT <= 1"]
            template_candidates += yes_no_counting["COUNT == 1"]
            template_candidates += yes_no_counting["COUNT == 3"]
            template_candidates += yes_no_counting["COUNT == 4"]
            template_candidates += yes_no_counting["COUNT >= 3"]
            template_candidates += yes_no_counting["COUNT >= 4"]
            template_candidates += yes_no_counting["COUNT > 2"]
            template_candidates += yes_no_counting["COUNT > 3"]
        elif count == 3:
            template_candidates += yes_no_counting["COUNT < 2"]
            template_candidates += yes_no_counting["COUNT < 3"]
            template_candidates += yes_no_counting["COUNT <= 1"]
            template_candidates += yes_no_counting["COUNT <= 2"]
            template_candidates += yes_no_counting["COUNT == 1"]
            template_candidates += yes_no_counting["COUNT == 2"]
            template_candidates += yes_no_counting["COUNT == 4"]
            template_candidates += yes_no_counting["COUNT >= 4"]
            template_candidates += yes_no_counting["COUNT > 3"]
        elif count == 4:
            template_candidates += yes_no_counting["COUNT < 2"]
            template_candidates += yes_no_counting["COUNT < 3"]
            template_candidates += yes_no_counting["COUNT < 4"]
            template_candidates += yes_no_counting["COUNT <= 1"]
            template_candidates += yes_no_counting["COUNT <= 2"]
            template_candidates += yes_no_counting["COUNT == 1"]
            template_candidates += yes_no_counting["COUNT == 2"]
            template_candidates += yes_no_counting["COUNT == 3"]
        else:
            template_candidates += yes_no_counting["COUNT < 2"]
            template_candidates += yes_no_counting["COUNT < 3"]
            template_candidates += yes_no_counting["COUNT < 4"]
            template_candidates += yes_no_counting["COUNT <= 1"]
            template_candidates += yes_no_counting["COUNT <= 2"]
            template_candidates += yes_no_counting["COUNT == 1"]
            template_candidates += yes_no_counting["COUNT == 2"]
            template_candidates += yes_no_counting["COUNT == 3"]
            template_candidates += yes_no_counting["COUNT == 4"]

        question = random.choice(template_candidates)
        question = question.replace("<CLASSNAME>", lbl_19_area_mapping_plural[label])
        return question


    con.create_function("generate_geom_counting_question_no_python", generate_geom_counting_question_no, side_effects=True)

    con.execute("""
        create or replace temporary table vqa_counting_no as (
            select
                patch_id,
                lbl_19,
                num_geoms,
                generate_geom_counting_question_no_python(lbl_19, num_geoms) as question,
                'no' as answer,
                (case
                    when num_geoms > 1 then 'hard'
                    else 'easy'
                end) as difficulty
            from class_areas
        )
    ;"""
    )

    con.execute("""
        create or replace table vqa_counting as (
            select * from vqa_counting_yes
            union all
            select * from vqa_counting_no
        );
    """)

    con.execute("""
        drop table vqa_counting_yes;
        drop table vqa_counting_no;
    """)


# This function generates MCQ presence questions by picking a random template and replacing the <CLASSNAME> token with the actual class name.
# Wrong answers are generated by picking iteratively a similar class and non-similar class that are not present in the patch, until 3 wrong answers are found.
def mcq_vqa_present_questions(con):

    def generate_mcq_present_wrong_answers(label: str, present_classes: list) -> list[str]:
        wrong_classes = []

        # get similar not present classes and shuffle them
        similar_lbls_not_present = [lbl for lbl in similar_lbls[label] if lbl not in present_classes and lbl != label]
        random.shuffle(similar_lbls_not_present)
        # get non-similar not present classes and shuffle them
        non_similar_lbls_not_present = [lbl for lbl in similar_lbls.keys() if lbl not in similar_lbls[label] and lbl not in present_classes and lbl != label]
        random.shuffle(non_similar_lbls_not_present)

        while len(wrong_classes) < 3:
            if similar_lbls_not_present:
                wrong_classes.append(similar_lbls_not_present.pop()) # similar not present
            if non_similar_lbls_not_present:
                wrong_classes.append(non_similar_lbls_not_present.pop()) # non-similar not present

        question = random.choice(mc_presence_templates)

        return [question, wrong_classes[0], wrong_classes[1], wrong_classes[2]]

    con.create_function("generate_mcq_present_wrong_answers_python", generate_mcq_present_wrong_answers, side_effects=True)

    con.execute("""
        create or replace temporary table patch_classes as (
            select
                patch_id,
                array_agg(distinct lbl_19) as present_classes
            from
                class_areas
            group by
                patch_id
        )
    ;""")

    con.execute("""
        create or replace temporary table patch_classes_join_yes_classification AS (
            SELECT q.*, present_classes
            FROM
                out_classification_questions as q
                join
                patch_classes as pc on q.patch_id = pc.patch_id
            where
                q.answer = 'yes'
        )
    ;""")    

    con.execute("""
        create or replace table mcq_classification as (
            SELECT
                patch_id,
                lbl_19 as correct_label,
                generate_mcq_present_wrong_answers_python(lbl_19, present_classes) as q_wrong_answers
            FROM
                patch_classes_join_yes_classification
        );
    """)

    con.execute("""
        drop table patch_classes;
        drop table patch_classes_join_yes_classification;
    """)


# This function generates MCQ area questions by picking a random template based on the bounds/bucket and answer.
# The bounds are either given in percentage or in absolute values (sqm, m2, m^2, square meters) with a certain probability (60% for percentage and 10% for others).
# Additionally, the bounds are randomly modified to be a bit larger/smaller to increase the variability of the questions.
def mcq_vqa_area_questions(con):

    # Helper functions for generating area MCQs
    def generate_all_buckets():
        """Generate all valid buckets aligned to 10% (0.1)."""
        step = 0.1
        buckets = []
        for start in range(10):
            # max range is 0.4, i.e. 10-50%, 10-60% is not allowed
            for end in range(start+1, min(11, start+5)):
                buckets.append((round(start*step, 1), round(end*step, 1)))
        return buckets

    def bucket_distance(b1, b2):
        """Distance between two buckets = gap between intervals (0/-1 if overlapping)."""
        if b1[1] <= b2[0]:  # b1 before b2
            return b2[0] - b1[1]
        elif b2[1] <= b1[0]:  # b2 before b1
            return b1[0] - b2[1]
        else:
            return -1  # overlap

    buckets = generate_all_buckets()

    # Python UDF for duckdb
    def generate_mcq_area_wrong_answers_python(label: str, lower_bound: float, upper_bound:float, area_abs: float) -> dict[str, list[float]|list[list[float]]]:
        # ensure that 0.1000000001 is rounded to 0.1
        lower_bound = round(lower_bound, 1)
        upper_bound = round(upper_bound, 1)

        area_rel = area_abs / 1440000.0

        # subtract 1% margin and round down for lower bound
        area_rel_margin_lower = max(0.0, area_rel - 0.01)
        lower_bound_with_margin = math.floor(area_rel_margin_lower*10)/10

        # add 1% margin and round up for upper bound
        area_rel_margin_upper = min(1.0, area_rel + 0.01)
        upper_bound_with_margin = math.ceil(area_rel_margin_upper*10)/10

        margin_bounds_true_bucket = (lower_bound_with_margin, upper_bound_with_margin)

        true_bucket = (lower_bound, upper_bound)
        # sample from buckets that intersect the true bucket and prefer smaller buckets
        true_bucket_candidates = [b for b in buckets if bucket_distance(b, true_bucket) == -1]

        lengths = [b[1] - b[0] for b in true_bucket_candidates]
        true_bucket_weights = [1.0 / l for l in lengths]  # prefer smaller buckets

        sampled_false_buckets = []

        # while no valid configuration for buckets is found
        while len(sampled_false_buckets) < 3:
            # sample true bucket and false buckets again
            true_bucket = random.choices(true_bucket_candidates, weights=true_bucket_weights, k=1)[0]
            # extend true bucket by margin bounds if possible
            margin_bucket = (min(true_bucket[0], margin_bounds_true_bucket[0]), max(true_bucket[1], margin_bounds_true_bucket[1]))

            # sample from buckets that do not intersect the true bucket + margin 
            false_bucket_candidates = [b for b in buckets if bucket_distance(b, margin_bucket) >= 0]

            # prefer buckets that are closer to the true bucket
            distances = [bucket_distance(b, margin_bucket) for b in false_bucket_candidates]
            weights = [1. - d for d in distances]

            sampled_false_buckets = []
            for i in range(3):
                if not false_bucket_candidates:
                    break
                sampled_false_bucket = random.choices(false_bucket_candidates, weights=weights, k=1)[0]
                # remove overlapping buckets from false_buckets_candidates
                false_bucket_candidates = [b for b in false_bucket_candidates if bucket_distance(b, sampled_false_bucket) >= 0]
                # recalculate weights
                distances = [bucket_distance(b, margin_bucket) for b in false_bucket_candidates]
                weights = [1. - d for d in distances]

                sampled_false_buckets.append(sampled_false_bucket)

        question = random.choice(mcq_area_templates)

        return {"question": question, "true_bucket": [true_bucket[0], true_bucket[1]], "false_buckets": [[b[0], b[1]] for b in sampled_false_buckets]}

    con.create_function("generate_mcq_area_wrong_answers_python", generate_mcq_area_wrong_answers_python, return_type=duckdb.struct_type({
      "question": VARCHAR,
      "true_bucket": duckdb.list_type(FLOAT),
      "false_buckets": duckdb.list_type(duckdb.list_type(FLOAT))
    }), side_effects=True)

    con.execute("""
        create or replace table mcq_area as (
            SELECT
                patch_id,
                lbl_19,
                rel_area,
                abs_area,
                lower_bound,
                upper_bound,
                generate_mcq_area_wrong_answers_python(lbl_19, lower_bound, upper_bound, abs_area) as question_true_false,
            FROM
                out_area_questions
            where
                answer = 'yes'
        );
    """)

# This function generates MCQ touching questions by picking a random template and sampling 3 wrong pairs of classes that are not touching in the patch.
# Wrong pairs are sampled from the easy, medium and hard no-touching pairs, preferring hard and medium pairs over easy pairs.
def mcq_vqa_touching_questions(con):
    
    con.execute("""
        create or replace temporary table patch_not_touching as (
            select
                patch_id,
                array_agg ([l_lbl_19, r_lbl_19]) filter (where difficulty = 'easy') as easy_pairs,
                array_agg ([l_lbl_19, r_lbl_19]) filter (where difficulty = 'medium') as medium_pairs,
                array_agg ([l_lbl_19, r_lbl_19]) filter (where difficulty = 'hard') as hard_pairs,
            from
                out_touching_questions
            where
                answer = 'no'
            group by
                patch_id
        );
    """)

    def generate_mcq_touching_question(easy_pairs: list, medium_pairs: list, hard_pairs: list) -> dict[str, str|list[list[str]]]:
        question = random.choice(mcq_touching_templates)

        wrong_pairs = []
        # some patches don't have hard-no pairs
        if hard_pairs is not None:
            wrong_pairs.append(random.choice(hard_pairs))
        # some patches don't have medium-no pairs
        if medium_pairs is not None:
            wrong_pairs.append(random.choice(medium_pairs))
        # fill up with easy pairs, since every patch has at least 3 easy-no pairs
        missing_wrong_pairs = 3 - len(wrong_pairs)
        wrong_pairs.extend(random.sample(easy_pairs, missing_wrong_pairs))
        
        return {"question": question, "wrong_pairs": wrong_pairs}

    # null_handling="special" allows to process rows, where one of the arguments is NULL, without null_handling="special", these rows would be skipped and None would be returned automatically
    con.create_function(
        "generate_mcq_touching_wrong_answers_python",
        generate_mcq_touching_question,
        return_type=duckdb.struct_type({
            "question": VARCHAR,
            "wrong_pairs": duckdb.list_type(duckdb.list_type(VARCHAR))
        }),
      null_handling="special",
      side_effects=True
    )

    con.execute("""
        create or replace table mcq_touching as (
            SELECT
                q.patch_id,
                [q.l_lbl_19, q.r_lbl_19] as correct_pair,
                generate_mcq_touching_wrong_answers_python(easy_pairs, medium_pairs, hard_pairs) as question_wrong_pairs
            FROM
                out_touching_questions as q
                join
                patch_not_touching as pnt on q.patch_id = pnt.patch_id
            where
                q.answer = 'yes'
        )            
    ;""")

    con.execute("""
        drop table patch_not_touching;
    """)

    
# This function generates MCQ counting questions by picking a random template based on the count.
# Wrong answers are generated by picking numbers that are not equal to the correct count.
def mcq_counting_questions(con):

    def generate_mcq_counting_question(count: int) -> list[str]:
        question = random.choice(mcq_counting_templates)

        options = [str(num) for num in [0,1,2,3,4,5] if num != count]
        if count <= 5:
            options.append('More than five')

        options = random.sample(options, 3)

        return [question, options[0], options[1], options[2]]
    
    con.create_function("generate_mcq_counting_wrong_answers_python", generate_mcq_counting_question, side_effects=True)

    con.execute("""
        create or replace table mcq_counting as (
            SELECT
                patch_id,
                lbl_19,
                num_geoms as correct_count,
                generate_mcq_counting_wrong_answers_python(num_geoms) as q_wrong_answers
            FROM
                class_areas
        )            
    ;""")


# This function generates MCQ relative position questions by picking a random template and replacing the <CLASSNAME_1> and <CLASSNAME_2> tokens with the actual class names.
# Wrong answers are generated by trying to pick wrong directions based on similar classes that are present, and if not enough similar classes are present, by picking random wrong directions.
def mcq_relative_position_questions(con):

    def generate_mcq_relative_position_question(label_origin: str, label_target: str, rel_pos: str, hard_similar_targets: list, hard_similar_origins: list) -> list[str]:
        templates = []
        if label_target in ['Coniferous forest','Arable land', 'Urban fabric','Mixed forest','Broad-leaved forest','Land principally occupied by agriculture, with significant areas of natural vegetation']:
            templates.extend(mcq_rel_pos_templates['singular'])
        else:
            templates.extend(mcq_rel_pos_templates['plural'])
        templates.extend(mcq_rel_pos_templates['both'])
        question = random.choice(templates)
        question = question.replace('<CLASSNAME_1>', lbl_19_presence_mapping[label_target]).replace('<CLASSNAME_2>', lbl_19_presence_mapping[label_origin])

        wrong_directions = []

        if rel_pos == 'to the top-left':
            wrong_directions.extend(['to the top-right', 'to the right', 'to the bottom-right', 'to the bottom', 'to the bottom-left'])
        elif rel_pos == 'to the top':
            wrong_directions.extend(['to the right', 'to the bottom-right', 'to the bottom', 'to the bottom-left', 'to the left'])
        elif rel_pos == 'to the top-right':
            wrong_directions.extend(['to the bottom-right', 'to the bottom', 'to the bottom-left', 'to the left', 'to the top-left'])
        elif rel_pos == 'to the right':
            wrong_directions.extend(['to the bottom', 'to the bottom-left', 'to the left', 'to the top-left', 'to the top'])
        elif rel_pos == 'to the bottom-right':
            wrong_directions.extend(['to the bottom-left', 'to the left', 'to the top-left', 'to the top', 'to the top-right'])
        elif rel_pos == 'to the bottom':
            wrong_directions.extend(['to the left', 'to the top-left', 'to the top', 'to the top-right', 'to the right'])
        elif rel_pos == 'to the bottom-left':
            wrong_directions.extend(['to the top-left', 'to the top', 'to the top-right', 'to the right', 'to the bottom-right'])
        elif rel_pos == 'to the left':
            wrong_directions.extend(['to the top', 'to the top-right', 'to the right', 'to the bottom-right', 'to the bottom'])

        wrong_options = []
        if len(hard_similar_targets) > 0:
            picked = False
            while not picked and len(hard_similar_targets) > 0:
                hard_target = random.choice(hard_similar_targets)
                if hard_target[1] in wrong_directions:
                    wrong_options.append(hard_target[1])
                    wrong_directions.remove(hard_target[1])
                    picked = True
                else:
                    hard_similar_targets.remove(hard_target)
        if len(hard_similar_origins) > 0:
            picked = False
            while not picked and len(hard_similar_origins) > 0:
                hard_origin = random.choice(hard_similar_origins)
                if hard_origin[1] in wrong_directions:
                    wrong_options.append(hard_origin[1])
                    wrong_directions.remove(hard_origin[1])
                    picked = True
                else:
                    hard_similar_origins.remove(hard_origin)

        missing = 3 - len(wrong_options)
        wrong_options.extend(random.sample(wrong_directions, missing))

        return [question, *wrong_options]

    con.create_function("generate_mcq_relative_position_wrong_answers_python", generate_mcq_relative_position_question, side_effects=True)

    con.execute("""
        create or replace table mcq_rel_pos as (
            SELECT
                patch_id,
                lbl_19_origin,
                lbl_19_target,
                relative_position,
                difficulty,
                generate_mcq_relative_position_wrong_answers_python(lbl_19_origin, lbl_19_target, relative_position, hard_similar_targets, hard_similar_origins) as q_wrong_answers
            FROM
                out_relative_position_questions
        )            
    ;""")

            
def create_bench_part(con):
    # Prepare a helper table for sampling
    create_patch_task_table(con)

    columns = get_columns()

    col_patch = {}

    for col in columns:
        res = con.execute(f"""
            select patch_id from patch_task_table where {col} = 'yes'
            order by random()
        ;""").fetchall()
        # Filter tasks that have no possible patches
        if res:
            col_patch[col] = [r[0] for r in res]

    # sort tasks by number of possible patches ASC
    sorted_tasks = sorted(col_patch.items(), key=lambda item: len(item[1]))

    # initialization
    patch_used_for_vqa_tasks = {}
    vqa_task_uses_patches = {task: [] for task in col_patch.keys()}
    res = con.execute(f"""
        select distinct(patch_id) from read_parquet('{root_env}/vqa/bench_ids.parquet')
    ;""").fetchall()
    for tpl in res:
        patch_used_for_vqa_tasks[tpl[0]] = []

    # Go through the sorted tasks and assign up to x patches to each task, prioritizing patches that are used less often
    target_patch_count_present_yes_easy = 40
    present_yes_easy_pattern = re.compile(r'^present__([A-Za-z]+)__easy__yes$')
    target_patch_count_adjacency_no_easy_medium = 3
    adjacency_no_easy_medium_pattern = re.compile(r'^adjacency__([A-Za-z]+)_([A-Za-z]+)__(easy|medium)__no$')
    target_patch_count_adjacency_yes = 20
    adjacency_yes_pattern = re.compile(r'^adjacency__([A-Za-z]+)_([A-Za-z]+)__([A-Za-z]+)__yes$')
    target_patch_count = 20
    for task, possible_patches in sorted_tasks:
        if re.match(adjacency_no_easy_medium_pattern, task):
            target = target_patch_count_adjacency_no_easy_medium
        elif re.match(present_yes_easy_pattern, task):
            target = target_patch_count_present_yes_easy
        elif re.match(adjacency_yes_pattern, task):
            target = target_patch_count_adjacency_yes
        else:
            target = target_patch_count
        # if there are less patches available than the target, use all of them, otherwise use the least used patches
        if len(possible_patches) <= target:
            for patch_id in possible_patches:
                patch_used_for_vqa_tasks[patch_id].append(task)
                vqa_task_uses_patches[task].append(patch_id)
        else:
            helper = {}
            for patch_id in possible_patches:
                helper[patch_id] = len(patch_used_for_vqa_tasks[patch_id])
            # sort patches by number of uses ASC
            sorted_patches = sorted(helper.items(), key=lambda item: item[1])
            count = 0
            for patch_id, _ in sorted_patches:
                patch_used_for_vqa_tasks[patch_id].append(task)
                vqa_task_uses_patches[task].append(patch_id)
                count += 1
                if count >= target:
                    break
    
    # Create binary benchmark table
    con.execute("""
        create or replace table vqa_benchmark (
            patch_id text not null,
            input text not null,
            output text not null,
            type text not null,
            category text not null,
            difficulty text not null,
            lbl_19 text not null
        )
    ;""")

    def get_dynamic_sql_statement(category, label, difficulty, answer, patch_ids):
        patch_ids_sql = ', '.join([f"'{pid}'" for pid in patch_ids])

        if category == 'present':
            return f"""
                select
                    patch_id,
                    generate_present_question_python(lbl_19) as input,
                    answer as output,
                    'binary' as type,
                    'presence' as category,
                    difficulty,
                    lbl_19
                from
                    out_classification_questions
                where
                    patch_id in [{patch_ids_sql}] and
                    lbl_19 = '{label}' and
                    difficulty = '{difficulty}' and
                    answer = '{answer}'
            """
        elif category == 'area':
            return f"""
                select
                    distinct patch_id,
                    generate_area_question_python(lbl_19, lower_bound, upper_bound, rel_area, abs_area, answer) as input,
                    answer as output,
                    'binary' as type,
                    'area' as category,
                    difficulty,
                    lbl_19
                from (
                    select
                        *,
                        ROW_NUMBER() OVER (PARTITION BY patch_id ORDER BY random()) as rn
                    from
                        out_area_questions
                    where
                        patch_id in [{patch_ids_sql}] and
                        lbl_19 = '{label}' and
                        difficulty = '{difficulty}' and
                        answer = '{answer}'
                    qualify rn = 1
                )
            """
        elif category == 'counting':
            return f"""
                select
                    patch_id,
                    case '{answer}'
                        when 'yes' then generate_geom_counting_question_yes_python(lbl_19, num_geoms)
                        else generate_geom_counting_question_no_python(lbl_19, num_geoms)
                    end as input,
                    '{answer}' as output,
                    'binary' as type,
                    'count' as category,
                    '{difficulty}' as difficulty,
                    lbl_19
                from
                    class_areas
                where
                    patch_id in [{patch_ids_sql}] and
                    lbl_19 = '{label}' and
                    ((num_geoms > 1 and '{difficulty}' = 'hard')
                    or (num_geoms = 1 and '{difficulty}' = 'easy'))
            """
        elif category == 'adjacency':
            return f"""
                select
                    patch_id,
                    generate_touching_question_python(l_lbl_19, r_lbl_19) as input,
                    answer as output,
                    'binary' as type,
                    'adjacency' as category,
                    difficulty,
                    l_lbl_19 || ' - ' || r_lbl_19 as lbl_19
                from
                    out_touching_questions
                where
                    patch_id in [{patch_ids_sql}] and
                    ((l_lbl_19 = '{label[0]}' and r_lbl_19 = '{label[1]}')
                    or
                    (l_lbl_19 = '{label[1]}' and r_lbl_19 = '{label[0]}')) and
                    difficulty = '{difficulty}' and
                    answer = '{answer}'
            """
        else:
            raise ValueError(f"Unknown category: {category}")

    tasks_with_no_patches = []
    tqdm_bar = tqdm(total=len(columns), unit="tasks", desc="Creating VQA benchmark")
    for category in CATEGORIES:
        if category == 'adjacency':
            for (label_tpl, label_column) in LABEL_COMBINATIONS.items():
                for difficulty in DIFFICULTIES:
                    for answer in ANSWERS:
                        if answer == 'yes' and difficulty != 'easy':
                            continue
                        task = f"{category}__{label_column}__{difficulty}__{answer}"
                        if task not in vqa_task_uses_patches:
                            tasks_with_no_patches.append(task)
                            tqdm_bar.update(1)
                            continue
                        con.execute(f"""
                           insert into vqa_benchmark
                                {get_dynamic_sql_statement(category, label_tpl, difficulty, answer, vqa_task_uses_patches[task])}
                        ;""")
                        tqdm_bar.update(1)
        else:
            for (label, label_column) in LABELS.items():
                for difficulty in DIFFICULTIES:
                    if difficulty == 'medium':
                        continue
                    for answer in ANSWERS:
                        # there is no hard question for present yes
                        if category == 'present' and answer == 'yes' and difficulty == 'hard':
                            continue
                        task = f"{category}__{label_column}__{difficulty}__{answer}"
                        if task not in vqa_task_uses_patches:
                            tasks_with_no_patches.append(task)
                            continue
                        con.execute(f"""
                            insert into vqa_benchmark
                                {get_dynamic_sql_statement(category, label, difficulty, answer, vqa_task_uses_patches[task])}
                        ;""")
                        tqdm_bar.update(1)

    tqdm_bar.close()
    
    ####################################### MCQ
    # Get available patches for MCQ questions, i.e. all tasks where the answer is 'yes'
    col_patch = {}
    yes_pattern = re.compile('__yes$')
    for col in columns:
        if re.search(yes_pattern, col):
            res = con.execute(f"""
                select patch_id from patch_task_table where {col} = 'yes'
            order by random()
            ;""").fetchall()
            # Filter tasks that have no possible patches
            if res:
                col_patch[col] = [r[0] for r in res]

    sorted_tasks = sorted(col_patch.items(), key=lambda item: len(item[1]))

    # Initialization
    patch_used_for_mcq_tasks = {}
    mcq_task_uses_patches = {task: [] for task in col_patch.keys()}
    res = con.execute(f"""
        select distinct(patch_id) from read_parquet('{root_env}/vqa/bench_ids.parquet')
    ;""").fetchall()
    for tpl in res:
        patch_used_for_mcq_tasks[tpl[0]] = []
    
    target_patch_count = 40
    target_patch_count_area = 20
    target_patch_count_adjacency = 20
    target_patch_count_counting_easy = 8
    counting_easy_pattern = re.compile(r'^counting__([A-Za-z]+)__easy__yes$')
    target_patch_count_counting_hard = 32
    counting_hard_pattern = re.compile(r'^counting__([A-Za-z]+)__hard__yes$')

    for task, possible_patches in sorted_tasks:
        if task.startswith("area__"):
            target = target_patch_count_area
        elif task.startswith("adjacency__"):
            target = target_patch_count_adjacency
        elif re.match(counting_easy_pattern, task):
            target = target_patch_count_counting_easy
        elif re.match(counting_hard_pattern, task):
            target = target_patch_count_counting_hard
        else:
            target = target_patch_count
        if len(possible_patches) <= target:
            for patch_id in possible_patches:
                patch_used_for_mcq_tasks[patch_id].append(task)
                mcq_task_uses_patches[task].append(patch_id)
        else:
            # helper = {patch_id: (used_in_same_vqa_task_flag, number_of_times_used_in_mcq_tasks)}
            helper = {}
            for patch_id in possible_patches:
                helper[patch_id] = (1 if patch_id in vqa_task_uses_patches[task] else 0, len(patch_used_for_mcq_tasks[patch_id]) + len(patch_used_for_vqa_tasks[patch_id]))
            # sort by tuple values asc --> prioritize patches not used in same vqa_task, then prioritize patches used less often in mcq tasks
            sorted_patches = sorted(helper.items(), key=lambda item: (item[1][0], item[1][1]))
            count = 0
            for patch_id, _ in sorted_patches:
                patch_used_for_mcq_tasks[patch_id].append(task)
                mcq_task_uses_patches[task].append(patch_id)
                count += 1
                if count >= target:
                    break

    # Create mcq benchmark table
    con.execute("""
        create or replace table mcq_benchmark (
            patch_id text not null,
            input text not null,
            output text not null,
            type text not null,
            category text not null,
            difficulty text not null,
            correct_option text not null,
            wrong_options text not null,
            lbl_19 text not null
        )
    ;""")
    
    def generate_mcq_area_question(question_template: str, label: str, true_bucket: list[float], false_buckets: list[list[float]], correct_option: str) -> str:     
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = question_template.replace('<CLASSNAME>', lbl_19_area_mapping_plural[label])

        # randomize distance unit for a question with 60% probability for percentage and 10% each for the absolute units
        unit = random.random()
        if unit < 0.6:
            # use percentage
            question = question.replace(mcq_area_option_mapping[correct_option], f"{int(round(true_bucket[0], 1)*100)} to {int(round(true_bucket[1], 1)*100)}%")
            for i, opt in enumerate(wrong_options[:3]):
                question = question.replace(mcq_area_option_mapping[opt], f"{int(round(false_buckets[i][0], 1)*100)} to {int(round(false_buckets[i][1], 1)*100)}%")
            return question
        elif unit < 0.7:
            # use absolute with sqm
            postfix = " sqm"
        elif unit < 0.8:
            # use absolute with m2
            postfix = " m2"
        elif unit < 0.9:
            # use absolute with m^2
            postfix = " m^2"
        else:
            # use absolute with square meters
            postfix = " square meters"

        question = question.replace(mcq_area_option_mapping[correct_option], f"{relative_to_absolut_mapping[round(true_bucket[0], 1)]} to {relative_to_absolut_mapping[round(true_bucket[1], 1)]}{postfix}")

        for i, pos in enumerate(wrong_options[:3]):
            question = question.replace(mcq_area_option_mapping[pos], f"{relative_to_absolut_mapping[round(false_buckets[i][0], 1)]} to {relative_to_absolut_mapping[round(false_buckets[i][1], 1)]}{postfix}")

        return question

    con.create_function("generate_mcq_area_question", generate_mcq_area_question, side_effects=True)

    def generate_mcq_classification_question(question_template: str, correct_label: str, wrong_labels: list[str], correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = question_template.replace(mcq_present_position_mapping[correct_option], correct_label)

        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_present_position_mapping[opt], wrong_labels[i])

        return question

    con.create_function("generate_mcq_classification_question", generate_mcq_classification_question, side_effects=True)

    def generate_mcq_counting_question(question_template: str, label: str, correct_count: int, wrong_counts: list[str], correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = question_template.replace('<CLASSNAME>', lbl_19_presence_mapping[label])
        question = question.replace(mcq_counting_option_mapping[correct_option], str(correct_count))
        
        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_counting_option_mapping[opt], str(wrong_counts[i]))

        return question
    
    con.create_function("generate_mcq_counting_question", generate_mcq_counting_question, side_effects=True)

    def generate_mcq_touching_question(question_template: str, correct_pair: list[str], wrong_pairs: list[list[str]], correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = question_template.replace(mcq_touching_option_mapping[correct_option], f"{correct_pair[0]} and {correct_pair[1]}")

        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_touching_option_mapping[opt], f"{wrong_pairs[i][0]} and {wrong_pairs[i][1]}")

        return question

    con.create_function("generate_mcq_touching_question", generate_mcq_touching_question, side_effects=True)


    def get_random_answer(dummy: str) -> str:
        # use a dummy argument to prevent caching of the UDF result
        # this is required since duckdb does not yet support dependencies between a UDF and a UDF with side_effects
        # _duckdb.BinderException: Binder Error: Alias "answer_order" referenced - but the expression has side effects. This is not yet supported.
        return random.choice(['a', 'b', 'c', 'd'])
    
    con.create_function("get_random_answer", get_random_answer, return_type=VARCHAR, side_effects=True)

    def get_dynamic_mcq_statement(category, label, patch_ids):
        patch_ids_sql = ', '.join([f"'{pid}'" for pid in patch_ids])

        if category == 'present':
            return f"""
                select
                    patch_id,
                    generate_mcq_classification_question(q_wrong_answers[1], correct_label, q_wrong_answers[2:4], output) as input,
                    output,
                    'mcq' as type,
                    'presence' as category,
                    'None' as difficulty,
                    correct_label as correct_option,
                    q_wrong_answers[2:4] as wrong_options,
                    correct_label as lbl_19
                from (
                    select
                        *,
                        get_random_answer(correct_label) as output
                    from
                        mcq_classification
                    where
                        patch_id in [{patch_ids_sql}] and
                        correct_label = '{label}'
                )
            """
        elif category == 'area':
            return f"""
                select
                    patch_id,
                    generate_mcq_area_question(question_true_false.question, lbl_19, question_true_false.true_bucket, question_true_false.false_buckets, output) as input,
                    output,
                    'mcq' as type,
                    'area' as category,
                    'None' as difficulty,
                    question_true_false.true_bucket as correct_option,
                    question_true_false.false_buckets as wrong_options,
                    lbl_19
                from (
                    select
                        *,
                        get_random_answer(question_true_false.question) as output
                    from
                        mcq_area
                    where
                        patch_id in [{patch_ids_sql}] and
                        lbl_19 = '{label}'
                )
            """
        elif category == 'counting':
            return f"""
                select
                    patch_id,
                    generate_mcq_counting_question(q_wrong_answers[1], lbl_19, correct_count, q_wrong_answers[2:4], output) as input,
                    output,
                    'mcq' as type,
                    'count' as category,
                    'None' as difficulty,
                    correct_count as correct_option,
                    q_wrong_answers[2:4] as wrong_options,
                    lbl_19
                from (
                    select
                        *,
                        get_random_answer(correct_count::VARCHAR) as output
                    from
                        mcq_counting
                    where
                        patch_id in [{patch_ids_sql}] and
                        lbl_19 = '{label}'
                )
                    
            """
        elif category == 'adjacency':
            return f"""
                select
                    patch_id,
                    generate_mcq_touching_question(question_wrong_pairs.question, correct_pair, question_wrong_pairs.wrong_pairs, output) as input,
                    output,
                    'mcq' as type,
                    'adjacency' as category,
                    'None' as difficulty,
                    correct_pair as correct_option,
                    question_wrong_pairs.wrong_pairs as wrong_options,
                    '{label[0]}' || ' - ' || '{label[1]}' as lbl_19
                from (
                    select
                        *,
                        get_random_answer(question_wrong_pairs.question) as output
                    from
                        mcq_touching
                    where
                        patch_id in [{patch_ids_sql}] and
                        ((correct_pair[1] = '{label[0]}' and correct_pair[2] = '{label[1]}')
                        or
                        (correct_pair[1] = '{label[1]}' and correct_pair[2] = '{label[0]}'))
                )
            """
        else:
            raise ValueError(f"Unknown category: {category}")

    tqdm_bar = tqdm(total=len(col_patch), unit="tasks", desc="Creating MCQ benchmark")
    tasks_with_no_patches = []
    for category in CATEGORIES:
        if category == 'adjacency':
            for (label_tpl, label_column) in LABEL_COMBINATIONS.items():
                task = f"{category}__{label_column}__easy__yes"
                if task not in mcq_task_uses_patches:
                    tasks_with_no_patches.append(task)
                    tqdm_bar.update(1)
                    continue
                con.execute(f"""
                    insert into mcq_benchmark
                        {get_dynamic_mcq_statement(category, label_tpl, mcq_task_uses_patches[task])}
                ;""")
                tqdm_bar.update(1)
        else:
            for (label, label_column) in LABELS.items():
                for difficulty in ['easy', 'hard']:
                    if category == 'present' and difficulty == 'hard':
                        continue
                    task = f"{category}__{label_column}__{difficulty}__yes"
                    if task not in mcq_task_uses_patches:
                        tasks_with_no_patches.append(task)
                        tqdm_bar.update(1)
                        continue
                    con.execute(f"""
                        insert into mcq_benchmark
                            {get_dynamic_mcq_statement(category, label, mcq_task_uses_patches[task])}
                        ;""")
                    tqdm_bar.update(1)

    tqdm_bar.close()

    ####################################### Referring Expression Detection

    def get_ref_prompt(label: str, is_max: bool, is_min: bool) -> list[str]:
        if is_max:
            template = random.choice(deepcopy(bb_prompt_templates["largest"]))
        elif is_min:
            template = random.choice(deepcopy(bb_prompt_templates["smallest"]))
        else:
            template = random.choice(bb_prompt_templates["only"])
            template = [template, lbl_19_presence_mapping[label]]
            return template

        template[1] = template[1].replace("<CLASSNAME>", lbl_19_presence_mapping[label])

        return template

    con.create_function("get_ref_prompt", get_ref_prompt, side_effects=True)

    con.execute(f"""
        create or replace temporary table bb_ref_benchmark as (
            with
                bench_bb_helper as (
                    select
                        p.patch_id,
                        lbl_19,
                        geom_idx,
                        get_ref_prompt(lbl_19, is_max_area, is_min_area) as bb_prompt_tuple,
                        bb_top_left_x_rel as tl_x,
                        bb_top_left_y_rel as tl_y,
                        bb_bottom_right_x_rel as br_x,
                        bb_bottom_right_y_rel as br_y
                    from
                        patch_geom_bb p join (select distinct patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) b on p.patch_id = b.patch_id
                )
                select
                    patch_id,
                    replace(bb_prompt_tuple[1], '<OBJ_REF>', '<ref>' || bb_prompt_tuple[2] || '</ref>') as input,
                    '[' || tl_x::VARCHAR || ' ' || tl_y::VARCHAR || ', ' || br_x::VARCHAR || ' ' || br_y::VARCHAR || ']' as output,
                    'bounding box' as type,
                    'reference' as category,
                    'None' as difficulty,
                    lbl_19,
                    geom_idx,
                    tl_x,
                    tl_y,
                    br_x,
                    br_y
                from
                    bench_bb_helper
                qualify
                    row_number() over (partition by lbl_19 order by random()) <= 50
            )
    ;""")
    
    ######## Point
    def get_point_prompt(point_x: float, point_y: float) -> str:
        point_x = round(point_x, 2)
        point_y = round(point_y, 2)

        template = random.choice(vqa_grounding_point_to_bb_templates)
        template = template.replace("<POINT_LOCATION>", f"<point>({point_x}, {point_y})</point>")

        return template

    con.create_function("get_point_prompt", get_point_prompt, side_effects=True)

    con.execute(f"""
        create or replace temporary table bb_point_benchmark as (
            with
                bench_bb_helper as (
                    select
                        p.patch_id,
                        lbl_19,
                        geom_idx,
                        get_point_prompt(ref_point_x_rel, ref_point_y_rel) as bb_prompt,
                        bb_top_left_x_rel as tl_x,
                        bb_top_left_y_rel as tl_y,
                        bb_bottom_right_x_rel as br_x,
                        bb_bottom_right_y_rel as br_y
                    from
                        grounding_point_to_bb p join (select distinct patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) b on p.patch_id = b.patch_id
                )
                select
                    patch_id,
                    bb_prompt as input,
                    '[' || tl_x::VARCHAR || ' ' || tl_y::VARCHAR || ', ' || br_x::VARCHAR || ' ' || br_y::VARCHAR || ']' as output,
                    'bounding box' as type,
                    'point' as category,
                    'None' as difficulty,
                    lbl_19,
                    geom_idx,
                    tl_x,
                    tl_y,
                    br_x,
                    br_y
                from
                    bench_bb_helper
                qualify
                    row_number() over (partition by lbl_19 order by random()) <= 50
            )
    ;""")

    ####################################### Season, Climate zone, (Country)

    def generate_mcq_country_question(correct_country: str, correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = random.choice(mcq_country_templates).replace(mcq_counting_option_mapping[correct_option], correct_country)

        wrong_countries = random.sample([country for country in ['Portugal','Finland','Austria','Belgium','Switzerland','Serbia','Luxembourg','Lithuania','Ireland','Kosovo'] if country != correct_country], k=3)

        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_counting_option_mapping[opt], wrong_countries[i])

        return question

    con.create_function("generate_mcq_country_question", generate_mcq_country_question, side_effects=True)

    def generate_mcq_climate_zone_question(correct_zone: str, correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = random.choice(mcq_climate_zone_templates).replace(mcq_counting_option_mapping[correct_option], correct_zone)

        wrong_zones = random.sample([zone for zone in [
            'Arid, steppe, cold',
            'Cold, dry summer, warm summer',
            'Cold, no dry season, cold summer',
            'Cold, no dry season, hot summer',
            'Cold, no dry season, warm summer',
            'Polar, tundra',
            'Temperate, dry summer, hot summer',
            'Temperate, dry summer, warm summer',
            'Temperate, no dry season, cold summer',
            'Temperate, no dry season, warm summer',
            'Temperate, no dry season, hot summer'
            ] if zone != correct_zone], k=3)

        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_counting_option_mapping[opt], wrong_zones[i])

        return question

    con.create_function("generate_mcq_climate_zone_question", generate_mcq_climate_zone_question, side_effects=True)

    def generate_mcq_season_question(correct_season: str, correct_option: str) -> str:
        wrong_options = [opt for opt in ['a', 'b', 'c', 'd'] if opt != correct_option]
        random.shuffle(wrong_options)

        question = random.choice(mcq_season_templates).replace(mcq_counting_option_mapping[correct_option], correct_season)

        wrong_seasons = random.sample([season for season in ['Spring','Summer','Fall','Winter'] if season != correct_season], k=3)

        for i, opt in enumerate(wrong_options[:3]):
            question = question.replace(mcq_counting_option_mapping[opt], wrong_seasons[i])

        return question

    con.create_function("generate_mcq_season_question", generate_mcq_season_question, side_effects=True)

    con.execute(f"""
        create or replace temporary table season_country_climate_benchmark as (
            with
                bench_helper as (
                    select
                        patch_id,
                        generate_mcq_season_question(season, output_season) as input_season,
                        output_season,
                        generate_mcq_country_question(country, output_country) as input_country,
                        output_country,
                        generate_mcq_climate_zone_question(climate, output_climate_zone) as input_climate_zone,
                        output_climate_zone,
                        country,
                        season,
                        climate
                    from (
                        select
                            p.*,
                            climate,
                            get_random_answer(season) as output_season,
                            get_random_answer(country) as output_country,
                            get_random_answer(climate) as output_climate_zone
                        from
                            patch_metadata p join
                            (select patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) using (patch_id) join
                            patch_climate_zones c using (patch_id)
                    )
                ),
                bench_country as (
                    select
                        patch_id,
                        input_country as input,
                        output_country as output,
                        'mcq' as type,
                        'country' as category,
                        'None' as difficulty,
                        country as correct_option
                    from
                        bench_helper
                    where
                        -- exclude Belgium and Luxembourg because there were only 1 patch of each country available from the manually evaluated samples
                        country NOT IN ['Belgium', 'Luxembourg']
                    qualify
                        row_number() over (partition by country order by random()) <= 50
                ),
                bench_season as (
                    select
                        patch_id,
                        input_season as input,
                        output_season as output,
                        'mcq' as type,
                        'season' as category,
                        'None' as difficulty,
                        season as correct_option
                    from
                        bench_helper
                    qualify
                        row_number() over (partition by season order by random()) <= 175
                ),
                bench_climate_zone as (
                    select
                        patch_id,
                        input_climate_zone as input,
                        output_climate_zone as output,
                        'mcq' as type,
                        'climate zone' as category,
                        'None' as difficulty,
                        climate as correct_option
                    from
                        bench_helper
                    where
                        -- Same story as for countries
                        climate IN [
                            'Cold, no dry season, cold summer',
                            'Cold, no dry season, warm summer',
                            'Temperate, dry summer, hot summer',
                            'Temperate, no dry season, hot summer',
                            'Temperate, no dry season, warm summer'
                        ]
                    qualify
                        row_number() over (partition by climate order by random()) <= 135
                )
            (
                select * from bench_country
                UNION ALL
                select * from bench_season
                UNION ALL
                select * from bench_climate_zone
            )
        )
    ;""")

    ####################################### Captions

    def get_random_prompts_location() -> str:
        return random.choice(image_description_prompts_loc)

    con.create_function("get_random_prompts_location", get_random_prompts_location, side_effects=True)

    # Limit the number of captions for patches that contain only 1 LULC to 50 per class, while for patches that contain multiple LULCs, we keep all captions
    con.execute(f"""
        create or replace temporary table caption_benchmark as (
            with
                patch_classes as (
                    select
                        patch_id,
                        array_agg (lbl_19) as classes,
                        count(distinct lbl_19) as num_classes
                    from
                        class_areas c
                    group by
                        patch_id
                ),
                one_class_captions as (
                    select
                        c.patch_id,
                        get_random_prompts_location() as input,
                        refined_caption as output,
                        'captioning' as type,
                        'None' as category,
                        'None' as difficulty,
                        classes,
                        num_classes
                    from
                        (select * from read_parquet('{root_env}/data/llm_captions_result.parquet')) c join 
                        (select patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) b on (c.patch_id = b.patch_id) join
                        patch_classes pc on (c.patch_id = pc.patch_id)
                    where
                        num_classes = 1
                    qualify row_number() over (partition by classes[1] order by random()) <= 50
                ),
                multi_class_captions as (
                    select
                        c.patch_id,
                        get_random_prompts_location() as input,
                        refined_caption as output,
                        'captioning' as type,
                        'None' as category,
                        'None' as difficulty,
                        classes,
                        num_classes
                    from
                        (select * from read_parquet('{root_env}/data/llm_captions_result.parquet')) c join 
                        (select patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) b on (c.patch_id = b.patch_id) join
                        patch_classes pc on (c.patch_id = pc.patch_id)
                    where
                        num_classes > 1
                )
            (select * from one_class_captions
            UNION ALL
            select * from multi_class_captions)
        )
    ;""")
    
    ####################################### Relative Position

    def fill_mcq_relative_position_question(question: str, rel_pos: str, correct_option: str, wrong_answers: list) -> str:
        wrong_options = [o for o in ['a', 'b', 'c', 'd'] if o != correct_option]
        random.shuffle(wrong_options)

        question_filled = question.replace(mcq_counting_option_mapping[correct_option], rel_pos)
        for i, opt in enumerate(wrong_options):
            question_filled = question_filled.replace(mcq_counting_option_mapping[opt], wrong_answers[i])
        
        return question_filled

    con.create_function("fill_mcq_relative_position_question_python", fill_mcq_relative_position_question, side_effects=True)

    con.execute(f"""
        create or replace table rel_pos_benchmark as (
            with helper as (
                select
                    q.patch_id,
                    q_wrong_answers,
                    lbl_19_origin,
                    lbl_19_target,
                    relative_position,
                    get_random_answer(relative_position) as output
                from
                    mcq_rel_pos q join (select distinct patch_id from read_parquet('{root_env}/vqa/bench_ids.parquet')) b on q.patch_id = b.patch_id
            )
            select
                patch_id,
                fill_mcq_relative_position_question_python(q_wrong_answers[1], relative_position, output, q_wrong_answers[2:4]) as input,
                output,
                'mcq' as type,
                'relative pos' as category,
                'None' as difficulty,
                relative_position as correct_option,
                q_wrong_answers[2:4] as wrong_options,
                lbl_19_origin,
                lbl_19_target
            from
                helper
            )
    ;""")

    ####################################### Full Benchmark

    con.execute(f"""
        create or replace table benchmark as (
            with collection as
                (
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        vqa_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        mcq_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        bb_ref_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        bb_point_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        season_country_climate_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        caption_benchmark
                    )
                    UNION ALL
                    (select
                        patch_id,
                        input,
                        output,
                        type,
                        category,
                        difficulty
                    from
                        rel_pos_benchmark
                    )
                )
            select
                row_number() over (order by c.patch_id, c.type, c.category, c.difficulty) as ID,
                s1_name,
                c.*,
                'bench' as split,
                latitude,
                longitude,
                country,
                season,
                climate as climate_zone
            from
                collection c join patch_metadata m using (patch_id)
                join patch_climate_zones cz using (patch_id) join
                (select patch_id, s1_name from read_parquet('{root_env}/data/metadata.parquet')) md using (patch_id)
            order by
                ID
        )
    ;""")


# This function creates a dataset with the following content per patch:
#   - 1 captions per patch + one random instruction
#   - 7-8 VQAs, one of each type for each answer (yes/no). It can be 7, because touching-yes questions do not exist for patches containing only a single class
#   - 3-4 MCQs, one of each type. (Same problem as above for touching mcq)
#   - 0-n bounding boxes, given as top_left and bottom_right corner in relative coordinates, with instructions to locate a given class in the image
# 
# The answers to MCQs are randomized to positions a, b, c, d, such that we have a balanced distribution of correct answers over all categories.
def create_dataset(con):
    ################
    # MCQs
    ################

    con.execute("""
    create or replace table mcq_table_no_bench as (
        with       
            no_snow_fully_labeled_no_bench_patches as (
                select
                    distinct patch_id
                from
                    bigearthnet_fully_labeled_patches
                where
                    patch_id not in (select patch_id from snow_cloud_or_shadow_patches) and
                    patch_id not in (select distinct patch_id from benchmark)
            ),
            area_samples as (
            select
                patch_id,
                generate_mcq_area_question (question_true_false.question, lbl_19, question_true_false.true_bucket, question_true_false.false_buckets, output) as input,
                output,
                'mcq' as type,
                'area' as category,
                'None' as difficulty,
                lbl_19 as label,
                question_true_false.true_bucket::VARCHAR as correct_option
            from (
                select
                m.*,
                get_random_answer(lbl_19) as output,
                from mcq_area m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                qualify row_number() over (partition by m.patch_id order by random()) = 1
                )
            ),
            counting_samples as (
            select
                patch_id,
                generate_mcq_counting_question (q_wrong_answers[1], lbl_19, correct_count, q_wrong_answers[2:4], output) as counting_question,
                output,
                'mcq' as type,
                'count' as category,
                'None' as difficulty,
                lbl_19 as label,
                correct_count::VARCHAR as correct_option
            from (
                select
                    m.*,
                    get_random_answer(m.lbl_19) as output,
                from mcq_counting m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                qualify row_number() over (partition by m.patch_id order by random()) = 1
                )
            ),
            touching_samples as (
            select
                patch_id,
                generate_mcq_touching_question (question_wrong_pairs.question, correct_pair, question_wrong_pairs.wrong_pairs, output) as input,
                output,
                'mcq' as type,
                'adjacency' as category,
                'None' as difficulty,
                correct_pair[1] || '_' || correct_pair[2] as label,
                correct_pair[1] || '_' || correct_pair[2] as correct_option
            from (
                select
                m.*,
                get_random_answer(m.patch_id) as output,
                from mcq_touching m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                qualify row_number() over (partition by m.patch_id order by random()) = 1
                )
            ),
            classification_samples as (
            select
                patch_id,
                generate_mcq_classification_question (q_wrong_answers[1], correct_label, q_wrong_answers[2:4], output) as input,
                output,
                'mcq' as type,
                'presence' as category,
                'None' as difficulty,
                correct_label as label,
                correct_label as correct_option
            from (
                select
                m.*,
                get_random_answer(m.patch_id) as output
                from mcq_classification m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                qualify row_number() over (partition by m.patch_id order by random()) = 1
                )
            ),
            relative_position_samples as (
                select
                    patch_id,
                    fill_mcq_relative_position_question_python (q_wrong_answers[1], relative_position, output, q_wrong_answers[2:4]) as input,
                    output,
                    'mcq' as type,
                    'relative pos' as category,
                    'None' as difficulty,
                    lbl_19_origin || '_' || lbl_19_target as label,
                    relative_position as correct_option
                from (
                    select
                        m.*,
                        get_random_answer(m.patch_id) as output
                    from mcq_rel_pos m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                    qualify row_number() over (partition by m.patch_id order by random()) = 1
                    )
            ),
            country_samples as (
                select
                    patch_id,
                    generate_mcq_country_question (country, output) as input,
                    output,
                    'mcq' as type,
                    'country' as category,
                    'None' as difficulty,
                    'None' as label,
                    country as correct_option
                from (
                    select
                        m.patch_id,
                        country,
                        get_random_answer(m.patch_id) as output
                    from
                        patch_metadata m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                )
            ),
            season_samples as (
                select
                    patch_id,
                    generate_mcq_season_question (season, output) as input,
                    output,
                    'mcq' as type,
                    'season' as category,
                    'None' as difficulty,
                    'None' as label,
                    season as correct_option
                from (
                    select
                        m.patch_id,
                        season,
                        get_random_answer(m.patch_id) as output
                    from
                        patch_metadata m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                )
            ),
            climate_samples as (
                select
                    patch_id,
                    generate_mcq_climate_zone_question (climate, output) as input,
                    output,
                    'mcq' as type,
                    'climate zone' as category,
                    'None' as difficulty,
                    'None' as label,
                    climate as correct_option
                from (
                    select
                        m.patch_id,
                        climate,
                        get_random_answer(m.patch_id) as output
                    from
                        patch_climate_zones m join no_snow_fully_labeled_no_bench_patches using (patch_id)
                )
            )
        (select * from area_samples)
        UNION ALL
        (select * from counting_samples)
        UNION ALL
        (select * from touching_samples)
        UNION ALL
        (select * from classification_samples)
        UNION ALL
        (select * from relative_position_samples)
        UNION ALL
        (select * from country_samples)
        UNION ALL
        (select * from season_samples)
        UNION ALL
        (select * from climate_samples)
    );""")

    ################
    # VQAs
    ################
    print("STARTING WITH VQAS FOR FULL DATASET")

    def get_sql_statement(table: str, answer: str, difficulty: str) -> str:
        statement = f"""
            select
                patch_id,
                question as input,
                answer as output,
                'binary' as type,
                case
                    when suffix('{table}', 'classification') then 'presence'
                    when suffix('{table}', 'area') then 'area'
                    when suffix('{table}', 'counting') then 'count'
                end as category,
                case
                    when difficulty = 'easy' then 1
                    when difficulty = 'medium' then 2
                    when difficulty = 'hard' then 3
                end as difficulty,
                lbl_19 as label
            from (
                select
                *
                from {table}
                where answer = '{answer}' and difficulty = '{difficulty}'
                qualify ROW_NUMBER() OVER (PARTITION BY patch_id ORDER BY random()) = 1
            )
        """
        return statement

    def get_sql_statement_adjacency(table: str, answer: str, difficulty: str) -> str:
        statement = f"""
            select
                patch_id,
                question as input,
                answer as output,
                'binary' as type,
                'adjacency' as category,
                case
                    when difficulty = 'easy' then 1
                    when difficulty = 'medium' then 2
                    when difficulty = 'hard' then 3
                end as difficulty,
                l_lbl_19 || ' - ' || r_lbl_19 as label
            from (
                select
                *
                from {table}
                where answer = '{answer}' and difficulty = '{difficulty}'
                qualify ROW_NUMBER() OVER (PARTITION BY patch_id ORDER BY random()) = 1
            )
        """
        return statement

    # prepare vqas table with sampled VQAs for each patch
    # harder questions are always preferred over easier questions
    con.execute(f"""
    create or replace table vqa_table_no_bench as (
        with
            no_snow_fully_labeled_no_bench_patches as (
            select
                distinct patch_id
            from
                bigearthnet_fully_labeled_patches
            where
                patch_id not in (select patch_id from snow_cloud_or_shadow_patches) and
                patch_id not in (select distinct patch_id from benchmark)
            ),
            present_yes as (
                {get_sql_statement("vqa_classification", "yes", "easy")}
            ),
            present_no_easy as (
                {get_sql_statement("vqa_classification", "no", "easy")}
            ),
            present_no_hard as (
                {get_sql_statement("vqa_classification", "no", "hard")}
            ),
            area_yes_easy as (
                {get_sql_statement("vqa_area", "yes", "easy")}
            ),
            area_yes_hard as (
                {get_sql_statement("vqa_area", "yes", "hard")}
            ),
            area_no_easy as (
                {get_sql_statement("vqa_area", "no", "easy")}
            ),
            area_no_hard as (
                {get_sql_statement("vqa_area", "no", "hard")}
            ),
            touching_yes as (
                {get_sql_statement_adjacency("vqa_touching", "yes", "easy")}
            ),
            touching_no_easy as (
                {get_sql_statement_adjacency("vqa_touching", "no", "easy")}     
            ),
            touching_no_medium as (
                {get_sql_statement_adjacency("vqa_touching", "no", "medium")}
            ),
            touching_no_hard as (
                {get_sql_statement_adjacency("vqa_touching", "no", "hard")}
            ),
            counting_yes_easy as (
                {get_sql_statement("vqa_counting", "yes", "easy")}
            ),
            counting_yes_hard as (
                {get_sql_statement("vqa_counting", "yes", "hard")}
            ),
            counting_no_easy as (
                {get_sql_statement("vqa_counting", "no", "easy")}
            ),
            counting_no_hard as (
                {get_sql_statement("vqa_counting", "no", "hard")}
            ),
            patch_vqa_present as (
                select
                    *
                from (
                    (select * from present_yes)
                    UNION ALL
                    (select * from present_no_easy)
                    UNION ALL
                    (select * from present_no_hard)
                )
                qualify row_number() over (partition by (patch_id, output) order by difficulty desc, random()) = 1
            ),
            patch_vqa_area as (
                select
                    *
                from (
                    (select * from area_yes_easy)
                    UNION ALL
                    (select * from area_yes_hard)
                    UNION ALL
                    (select * from area_no_easy)
                    UNION ALL
                    (select * from area_no_hard)
                )
                qualify row_number() over (partition by (patch_id, output) order by difficulty desc, random()) = 1
            ),
            patch_vqa_touching as (
                select
                    *
                from (
                    (select * from touching_yes)
                    UNION ALL
                    (select * from touching_no_easy)
                    UNION ALL
                    (select * from touching_no_medium)
                    UNION ALL
                    (select * from touching_no_hard)
                )
                qualify row_number() over (partition by (patch_id, output) order by difficulty desc, random()) = 1
            ),
            patch_vqa_counting as (
                select
                    *
                from (
                    (select * from counting_yes_easy)
                    UNION ALL
                    (select * from counting_yes_hard)
                    UNION ALL
                    (select * from counting_no_easy)
                    UNION ALL
                    (select * from counting_no_hard)
                )
                qualify row_number() over (partition by (patch_id, output) order by difficulty desc, random()) = 1
            )
        select
            c.patch_id,
            input,
            output,
            type,
            category,
            case
                when difficulty = 1 then 'easy'
                when difficulty = 2 then 'medium'
                when difficulty = 3 then 'hard'
            end as difficulty,
            label
        from (
            (select * from patch_vqa_present)
            UNION ALL
            (select * from patch_vqa_area)
            UNION ALL
            (select * from patch_vqa_touching)
            UNION ALL
            (select * from patch_vqa_counting)
        ) c join no_snow_fully_labeled_no_bench_patches using (patch_id)
    );""")
    
    ################
    # Captions & instructions
    ################
    print("STARTING WITH CAPTIONS AND PROMPTS FOR FULL DATASET")

    def get_random_prompt_location(dummy: str) -> str:
        return random.choice(image_description_prompts_loc)

    con.create_function("get_random_prompt_location", get_random_prompt_location, side_effects=True)

    con.execute(f"""
    create or replace temporary table captions_no_bench as (
        with
            no_snow_fully_labeled_no_bench_patches as (
                select
                    distinct patch_id
                from
                    bigearthnet_fully_labeled_patches
                where
                    patch_id not in (select patch_id from snow_cloud_or_shadow_patches) and
                    patch_id not in (select distinct patch_id from benchmark)
            ),
            location_captions_refined as (
                select
                    patch_id,
                    refined_caption
                from read_parquet('{root_env}/data/llm_captions_result.parquet') join no_snow_fully_labeled_no_bench_patches using (patch_id)
            )
        select
            patch_id,
            get_random_prompt_location(patch_id) as input,
            refined_caption as output,
            'captioning' as type,
            'None' as category,
            'None' as difficulty
        from
            location_captions_refined
    );""")

    ################
    # Referring LULC Detection
    ################
    print("STARTING WITH REFERRING LULC DETECTION FOR FULL DATASET")

    # add rank column to patch_geom_bb for explicit ordering of each bb per patch_id, so that the order of label, tl_x/y, br_x/y is always the same
    con.execute("""
        create or replace temporary table referring_no_bench as (
            with
                no_snow_fully_labeled_no_bench_patches as (
                    select
                        distinct patch_id
                    from
                        bigearthnet_fully_labeled_patches
                    where
                        patch_id not in (select patch_id from snow_cloud_or_shadow_patches) and
                        patch_id not in (select distinct patch_id from benchmark)
                ),
                ref_prompts as (
                    select
                        *,
                        get_ref_prompt(lbl_19, is_max_area, is_min_area) as input_bb
                    from
                        patch_geom_bb join no_snow_fully_labeled_no_bench_patches using (patch_id)
                )
                select
                    patch_id,
                    replace(input_bb[1], '<OBJ_REF>', '<ref>' || input_bb[2] || '</ref>') as input,
                    '[' || bb_top_left_x_rel::VARCHAR || ' ' || bb_top_left_y_rel::VARCHAR || ', ' || bb_bottom_right_x_rel::VARCHAR || ' ' || bb_bottom_right_y_rel::VARCHAR || ']' as output,
                    'bounding box' as type,
                    'reference' as category,
                    'None' as difficulty
                from
                    ref_prompts
        )
    ;""")

    ################
    # Referring Point Detection
    ################
    print("STARTING WITH REFERRING POINT DETECTION FOR FULL DATASET")

    con.execute("""
        create or replace temporary table point_no_bench as (
            with
                no_snow_fully_labeled_no_bench_patches as (
                    select
                        distinct patch_id
                    from
                        bigearthnet_fully_labeled_patches
                    where
                        patch_id not in (select patch_id from snow_cloud_or_shadow_patches) and
                        patch_id not in (select distinct patch_id from benchmark)
                )
                select
                    patch_id,
                    get_point_prompt(ref_point_x_rel, ref_point_y_rel) as input,
                    '[' || bb_top_left_x_rel::VARCHAR || ' ' || bb_top_left_y_rel::VARCHAR || ', ' || bb_bottom_right_x_rel::VARCHAR || ' ' || bb_bottom_right_y_rel::VARCHAR || ']' as output,
                    'bounding box' as type,
                    'point' as category,
                    'None' as difficulty
                from
                    grounding_point_to_bb join no_snow_fully_labeled_no_bench_patches using (patch_id)
        )
    ;""")



    ################
    # Collect everything and write to final table
    ################
    
    con.execute(f"""
        create or replace table bigearthnet_txt as (
            with
                collection as (
                    select
                        c.*,
                        pm.country,
                        pm.season,
                        pc.climate as climate_zone,
                        pc.latitude,
                        pc.longitude,
                        md.split,
                        md.s1_name
                    from (
                        (select COLUMNS(* EXCLUDE (label, correct_option)) from mcq_table_no_bench)
                        UNION ALL by name
                        (select COLUMNS(* EXCLUDE label) from vqa_table_no_bench)
                        UNION ALL by name
                        (select * from captions_no_bench)
                        UNION ALL by name
                        (select * from referring_no_bench)
                        UNION ALL by name
                        (select * from point_no_bench)
                    ) c join patch_metadata pm using (patch_id)
                    join patch_climate_zones pc using (patch_id) join
                    (select patch_id, split, s1_name from read_parquet('{root_env}/data/metadata.parquet')) md using (patch_id)
                )
            select
                row_number() over (order by patch_id, type, category, difficulty) as ID,
                s1_name,
                patch_id,
                input,
                output,
                type,
                category,
                difficulty,
                split,
                latitude,
                longitude,
                country,
                season,
                climate_zone
            from
                ((select * from collection)
                UNION ALL by name
                (select * from benchmark))
            order by
                ID asc
        )
    ;""")

    con.sql("select count(*) as null_entries FROM (from bigearthnet_txt UNPIVOT INCLUDE NULLS (value for name IN (COLUMNS(*)::VARCHAR))) where value IS NULL;").show()
    con.sql("select split, count(*) as total_number_of_samples from bigearthnet_txt group by CUBE(split);").show()
    con.sql("select split, count(distinct patch_id) as number_of_distinct_patches from bigearthnet_txt group by CUBE(split);").show()
    

    # Safe BigEarthNet.txt as parquet
    con.execute(f"""
        COPY bigearthnet_txt TO '{root_env}/data/BigEarthNet.txt.parquet' (FORMAT parquet);
    ;""")


def main():
    random.seed(42)

    con = duckdb.connect(f'{root_env}/data/caption.db')
    con.sql("SELECT current_setting('memory_limit') AS memlimit;").show()
    # Adjust this value if necessary
    con.execute("SET max_temp_directory_size = '1GB';")
    # set seed for duckdb random functions
    con.execute("SELECT setseed(0.42);")

    
    # VQA Classification questions
    print("Generating VQA classification questions")
    start = time.time()
    vqa_present_questions(con)
    end = time.time()
    print(f"Time for VQA classification questions: {end - start} seconds")
    
    # VQA Touching questions
    print("Generating VQA adjacency questions")
    start = time.time()
    vqa_touching_questions(con)
    end = time.time()
    print(f"Time for VQA adjacency questions: {end - start} seconds")
    
    # VQA Area questions
    print("Generating VQA area questions")
    start = time.time()
    vqa_area_questions(con)
    end = time.time()
    print(f"Time for VQA area questions: {end - start} seconds")

    # VQA Geom counting questions
    print("Generating VQA geom counting questions")
    start = time.time()
    vqa_geom_counting_questions(con)
    end = time.time()
    print(f"Time for VQA geom counting questions: {end - start} seconds")

    # MCQ
    print("Starting with MCQ Part")
    
    # MCQ present questions
    print("Generating MCQ present questions")
    start = time.time()
    mcq_vqa_present_questions(con)
    end = time.time()
    print(f"Time for MCQ present questions: {end - start} seconds")
    
    # MCQ counting questions
    print("Generating MCQ counting questions")
    start = time.time()
    mcq_counting_questions(con)
    end = time.time()
    print(f"Time for MCQ counting questions: {end - start} seconds")
    
    # MCQ touching questions
    print("Generating MCQ adjacency questions")
    start = time.time()
    mcq_vqa_touching_questions(con)
    end = time.time()
    print(f"Time for MCQ adjacency questions: {end - start} seconds")
    
    # MCQ area questions
    print("Generating MCQ area questions")
    start = time.time()
    mcq_vqa_area_questions(con)
    end = time.time()
    print(f"Time for MCQ area questions: {end - start} seconds")
    
    # MCQ relative position questions
    print("Generating MCQ relative position questions")
    start = time.time()
    mcq_relative_position_questions(con)
    end = time.time()
    print(f"Time for MCQ relative position questions: {end - start} seconds")
    
    #  Create bechmark
    print("Creating VQA benchmark")
    start = time.time()
    create_bench_part(con)
    end = time.time()
    print(f"Time for creating VQA benchmark: {end - start} seconds")

    # Create final dataset
    print("Creating final dataset")
    start = time.time()
    create_dataset(con)
    end = time.time()
    print(f"Time for creating final dataset: {end - start} seconds")

    # Cleanup
    con.remove_function("generate_present_question_python")
    con.remove_function("generate_area_question_python")
    con.remove_function("generate_touching_question_python")
    con.remove_function("generate_geom_counting_question_yes_python")
    con.remove_function("generate_geom_counting_question_no_python")
    con.remove_function("generate_mcq_present_wrong_answers_python")
    con.remove_function("generate_mcq_area_wrong_answers_python")
    con.remove_function("generate_mcq_touching_wrong_answers_python")
    con.remove_function("generate_mcq_counting_wrong_answers_python")
    con.remove_function("generate_mcq_relative_position_wrong_answers_python")
    con.remove_function("fill_mcq_relative_position_question_python")

    con.close()

if __name__ == "__main__":
    main()
