import json
import re
import numpy as np

from datasets import load_dataset, Dataset
from PIL import Image

import verifiers as vf


def smart_resize(image: Image.Image, max_size=640):
    """
    Resize proportionally so the longest side equals max_size.
    """
    w, h = image.size
    scale = max_size / max(w, h)

    new_size = (
        int(w * scale),
        int(h * scale)
    )

    return image.resize(new_size, Image.LANCZOS)


def normalize_points(dets):
    """
    Normalize predictions into:

    [
        {
            "point_2d": [x, y],
            "label": "object"
        }
    ]
    """

    if not isinstance(dets, list):
        return None

    normalized = []

    for d in dets:

        if not isinstance(d, dict):
            continue

        pt = d.get("point_2d")
        label = d.get("label", "")

        if pt is None:
            continue

        if len(pt) != 2:
            continue

        try:
            x = float(pt[0])
            y = float(pt[1])

            normalized.append({
                "point_2d": [x, y],
                "label": str(label)
            })

        except Exception:
            continue

    return normalized if len(normalized) > 0 else None


def parse_point_list(output):
    """
    Parse model output.

    Supports:
    - Valid JSON
    - Regex fallback
    """

    try:
        data = json.loads(output)

        # single dict -> wrap into list
        if isinstance(data, dict):
            data = [data]

        return normalize_points(data)

    except Exception:
        pass

    pattern = (
        r'\{\s*"point_2d"\s*:\s*\['
        r'\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]'
        r'(?:\s*,\s*"label"\s*:\s*"([^"]*)")?'
    )

    matches = re.findall(pattern, output)

    results = []

    for x, y, label in matches:

        results.append({
            "point_2d": [float(x), float(y)],
            "label": label if label is not None else ""
        })

    return results if len(results) > 0 else None


def parse_ground_truth(gt_string):
    """
    GT format:

    {
        "point_2d": [x, y],
        "label": "..."
    }

    or

    [
        {
            "point_2d": [x, y],
            "label": "..."
        }
    ]
    """

    try:

        data = json.loads(gt_string)

        if isinstance(data, dict):
            data = [data]

        parsed = normalize_points(data)

        if parsed is None or len(parsed) == 0:
            return None

        return np.array(parsed[0]["point_2d"], dtype=float)

    except Exception:
        return None


def parse_prediction(completion, parser):
    """
    Extract answer from verifier parser.
    """

    text = parser.parse_answer(completion) or ""

    return parse_point_list(text)


def reward_format(parser, completion, state, *args, **kwargs):
    """
    Reward ONLY for valid formatting.
    """

    pred = parse_prediction(completion, parser)

    if pred is None:
        return 0.0

    if len(pred) == 0:
        return 0.5

    return 1.0


def reward_distance_gaussian(
    parser,
    completion,
    state,
    sigma=100.0,
    *args,
    **kwargs
):
    """
    Gaussian point distance reward.

    exp(-d² / 2σ²)

    - close  -> ~1
    - far    -> ~0
    """

    pred = parse_prediction(completion, parser)

    gt = parse_ground_truth(state["info"]["gt"])

    if pred is None:
        return 0.0

    if len(pred) == 0:
        return 0.0

    if gt is None:
        return 0.0

    pred_pt = np.array(
        pred[0]["point_2d"],
        dtype=float
    )

    dist = np.linalg.norm(pred_pt - gt)

    reward = np.exp(
        -(dist ** 2) / (2 * sigma ** 2)
    )

    return float(reward)


class GroundingEnv(vf.SingleTurnEnv):

    def __init__(
        self,
        dataset,
        *args,
        max_size=640,
        **kwargs
    ):
        self.max_size = max_size

        super().__init__(
            dataset=dataset,
            *args,
            **kwargs
        )

    def format_dataset(
        self,
        dataset: Dataset,
        system_prompt: str | None = None
    ):

        def preprocess_fn(example):

            img = example["image"]

            if not isinstance(img, Image.Image):
                img = Image.open(img)

            img = img.convert("RGB")

            img = smart_resize(
                img,
                self.max_size
            )

            gt = example["ground_truth"]
            question = example["question"]

            prompt = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"{question}\n\n"
                                f"Return ONLY valid JSON.\n"
                                f"Format:\n"
                                f'{{"point_2d":[x,y],"label":"OBJECT_NAME"}}'
                            )
                        },
                        {
                            "type": "image"
                        }
                    ]
                }
            ]

            return {
                "prompt": prompt,
                "answer": json.dumps(gt),
                "images": [img],
                "info": {
                    "gt": json.dumps(gt)
                }
            }

        return dataset.map(preprocess_fn)


def load_environment(
    split="train",
    dataset_id="UlrickBL/grounding-dataset-synthetic",
    **kwargs
):

    parser = vf.Parser()

    dataset = load_dataset(
        dataset_id,
        split=split
    )

    dataset = dataset.shuffle(seed=42)

    rubric = vf.Rubric(
        funcs=[
            reward_format,
            reward_distance_gaussian
        ],
        weights=[
            0.2,
            0.8
        ]
    )

    return GroundingEnv(
        dataset=dataset,
        parser=parser,
        rubric=rubric,
        **kwargs
    )
