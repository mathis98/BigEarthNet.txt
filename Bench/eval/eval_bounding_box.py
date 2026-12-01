import json
import shapely.geometry as geom
from shapely.affinity import rotate
from shapely import equals
import re
import matplotlib.pyplot as plt
import argparse

geochat_angle_pattern = r"\|\s*<(\d+)>"

def transform_gt_bbox(s: str):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def create_polygon_from_box(box, ignore_rotation=False):
    # For GT boxes that have not been transformed before
    if isinstance(box, str):
        box = transform_gt_bbox(box)

    if len(box) < 4:
        box = [0.0, 0.0, 0.0, 0.0]
    tl_x, tl_y, br_x, br_y = box[:4]
    bbox = geom.box(tl_x, tl_y, br_x, br_y)

    if ignore_rotation or len(box) == 4 or (len(box) == 5 and box[-1] == 0):
        # Axis-aligned box
        return bbox
    else:
        # Rotated box, shapely rotates positive angles counter-clockwise, geochat seems to make the same (no clear example given in the paper / answer on github)
        angle = box[4]

        rotated_bbox = rotate(bbox, angle, origin="centroid", use_radians=False)
        return rotated_bbox


def evaluate_bounding_boxes(args, ignore_rotation=False):
    with open(args.input, "r") as f:
        data = json.load(f)
    results = data["results"]

    output = []

    for category in ['reference', 'point', None]:
        iou_scores = []
        unexpected = 0
        for result in results:
            if result["type"] != "bounding box":
                continue
            if category is not None:
                if result["category"] != category:
                    continue
            
            pred_box = result["predicted_answer"]
            if "geochat" in data["model"]:
                # Extract the angle from the response and add to predicted_answer
                try:
                    angle = int(
                        re.search(geochat_angle_pattern, result["response"]).group(1)
                    )
                    pred_box.append(angle)
                except Exception as e:
                    print(
                        f"Caught {e}\nCould not extract angle from response: {result['response']}"
                    )
                    if isinstance(pred_box, list):
                        if len(pred_box) != 4:
                            pred_box = "-"

            if not isinstance(pred_box, list):
                unexpected += 1
                iou_scores.append(0.0)
                continue

            gt_box = result["gt_answer"]

            pred_polygon = create_polygon_from_box(
                pred_box, ignore_rotation=ignore_rotation
            )
            try:
                gt_polygon = create_polygon_from_box(gt_box)
            except Exception as e:
                unexpected += 1
                print(f"Caught {e}\nUnexpected GT box format: {gt_box}")
                continue

            ##############################
            # Intersection over Union
            ##############################
            intersection = pred_polygon.intersection(gt_polygon)
            union = pred_polygon.union(gt_polygon)
            if union.area == 0:
                iou = 0.0
            else:
                iou = intersection.area / union.area
            iou_scores.append(iou)

        output.append({
            'category': category if category is not None else 'all',
            'count': len(iou_scores),
            'unexpected': unexpected,
            'miou': sum(iou_scores) / len(iou_scores) * 100 if len(iou_scores) > 0 else 0,
            'acc@25': sum(1 for iou in iou_scores if iou >= 0.25) / len(iou_scores) * 100 if len(iou_scores) > 0 else 0,
            'acc@50': sum(1 for iou in iou_scores if iou >= 0.50) / len(iou_scores) * 100 if len(iou_scores) > 0 else 0,
            'acc@75': sum(1 for iou in iou_scores if iou >= 0.75) / len(iou_scores) * 100 if len(iou_scores) > 0 else 0,
            'acc@90': sum(1 for iou in iou_scores if iou >= 0.90) / len(iou_scores) * 100 if len(iou_scores) > 0 else 0,
        })

    for o in output:
        print(f"Category: {o['category']}, #Samples: {o['count']}, Unexpected: {o['unexpected']}")
        print(f"Mean IoU: {o['miou']}")
        print(f"Accuracy@25: {o['acc@25']}")
        print(f"Accuracy@50: {o['acc@50']}")
        print(f"Accuracy@75: {o['acc@75']}")
        print(f"Accuracy@90: {o['acc@90']}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)

    args = parser.parse_args()
    evaluate_bounding_boxes(args, ignore_rotation=False)