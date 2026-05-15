# synthetic-grounding

RL environment for training multimodal models on visual grounding tasks using point localization rewards.

---

## Overview

- **Environment ID**: `synthetic-grounding`
- **Short description**: Visual grounding environment where models predict 2D points corresponding to objects referenced in natural language questions.
- **Tags**: vision, grounding, multimodal, GRPO, localization, synthetic

---

## Datasets

- **Primary dataset(s)**:
  - `UlrickBL/grounding-dataset-synthetic`
  - Synthetic visual grounding dataset containing:
    - image
    - natural language grounding question
    - target point coordinates

- **Source links**:
  - https://huggingface.co/datasets/UlrickBL/grounding-dataset-synthetic

- **Split sizes**:
  - Train/eval splits provided directly by the dataset.

---

## Task

- **Type**: single-turn multimodal grounding

- **Input**:
  - image
  - grounding instruction/question

- **Expected output format**:

```json
{"point_2d":[x,y],"label":"OBJECT_NAME"}
```

The environment also accepts list-form outputs:

```json
[
  {"point_2d":[x,y],"label":"OBJECT_NAME"}
]
```

---

## Rubric Overview

The environment uses a weighted reward rubric:

| Reward Function | Weight | Description |
| --- | --- | --- |
| `reward_format` | 0.2 | Rewards valid JSON parsing and correct schema |
| `reward_distance_gaussian` | 0.8 | Gaussian distance reward based on predicted point proximity to ground truth |

### Distance Reward

The localization reward is:

```text
exp(-d² / (2σ²))
```

Where:

- `d` = Euclidean distance between prediction and target
- `σ` = smoothing parameter (default: 100)

This provides:

- smooth gradients
- dense RL signal
- stable optimization for grounding tasks

---

## Quickstart

Run an evaluation with default settings:

```bash
prime eval run synthetic-grounding
```

Configure model and sampling:

```bash
prime eval run synthetic-grounding \
  -m openai/gpt-4.1-mini \
  -n 20 \
  -r 3 \
  -t 1024 \
  -T 0.7
```

Pass custom environment arguments:

```bash
prime eval run synthetic-grounding \
  -a '{"max_size":512}'
```

---

## Environment Arguments

| Arg | Type | Default | Description |
| --- | --- | --- | --- |
| `max_size` | int | `640` | Maximum image dimension after resizing |
| `split` | str | `"train"` | Dataset split to load |
| `dataset_id` | str | `"UlrickBL/grounding-dataset-synthetic"` | Hugging Face dataset identifier |

---

## Metrics

| Metric | Meaning |
| --- | --- |
| `reward` | Final weighted reward |
| `reward_format` | Valid output formatting score |
| `reward_distance_gaussian` | Spatial localization quality |
| `completion_length` | Length of generated answer |

---

## Example Prompt

```text
What is the location of the red cup?

Return ONLY valid JSON.

Format:
{"point_2d":[x,y],"label":"OBJECT_NAME"}
```

---

## Example Output

```json
{"point_2d":[421,198],"label":"red cup"}
```
