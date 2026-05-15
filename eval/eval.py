import torch
import json
import re
import numpy as np
import math
from tqdm import tqdm
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "Qwen/Qwen3.5-0.8B"
BATCH_SIZE = 8
DEVICE = "cuda"

PROMPT_TEMPLATE = """
You are given an image.

Task: locate the what is described below and return ONE point inside it.

Object: {object}

Format:
{{"point_2d":[x,y],"label":"OBJECT_NAME"}}
"""


processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
    #attn_implementation="flash_attention_2"
)

model.eval()

dataset = load_dataset("BAAI/RefSpatial-Bench", split="location")


def parse_point(full_response):
    if full_response is None:
        return None
    text = full_response

    if "assistant" in text:
        text = text.split("assistant", 1)[1]

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)

    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if not match:
        return None
    json_str = match.group(1)

    try:
        data = json.loads(json_str)
    except Exception:
        return None

    # case 1: {"point_2d":[x,y]}
    if isinstance(data, dict):
        if "point_2d" in data:
            return data["point_2d"]

    # case 2: [{"point_2d":[x,y]}]
    if isinstance(data, list):
        if len(data) > 0 and isinstance(data[0], dict):
            if "point_2d" in data[0]:
                return data[0]["point_2d"]
        if len(data) == 2 and all(isinstance(v, (int, float)) for v in data):
            return data

    return None


def convert_point(point, width, height):

    x = int(point[0] / 1000 * width)
    y = int(point[1] / 1000 * height)

    return x, y


def point_in_mask(px, mask):

    mask_np = np.array(mask)

    x, y = px

    if y >= mask_np.shape[0] or x >= mask_np.shape[1]:
        return False

    return mask_np[y, x] > 128

def mask_centroid(mask):

    mask_np = np.array(mask)

    ys, xs = np.where(mask_np > 128)

    if len(xs) == 0:
        return None

    cx = xs.mean()
    cy = ys.mean()

    return cx, cy

def centroid_distance(px, centroid):

    if centroid is None:
        return None

    cx, cy = centroid
    x, y = px

    return math.sqrt((x - cx)**2 + (y - cy)**2)


correct = 0
invalid = 0
total = 0

distance_sum = 0
distance_count = 0

dist50 = 0

rows = []

for start in tqdm(range(0, len(dataset), BATCH_SIZE)):

    batch = dataset[start:start + BATCH_SIZE]

    images = []
    texts = []

    batch_size = len(batch["image"])

    for i in range(batch_size):

        image = batch["image"][i]
        obj = batch["object"][i]

        prompt = PROMPT_TEMPLATE.format(object=obj)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        images.append(image)
        texts.append(text)

    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=64,
            temperature=0
        )

    responses = processor.batch_decode(outputs, skip_special_tokens=True)

    for i in range(batch_size):

        response = responses[i]
    
        image = batch["image"][i]
        mask = batch["mask"][i]
        obj = batch["object"][i]
    
        point = parse_point(response)
    
        pixel_point = None
        centroid = mask_centroid(mask)
        distance = None
        in_mask = False
        
        if point is not None:
            pixel_point = convert_point(point, image.width, image.height)
            distance = centroid_distance(pixel_point, centroid)
            in_mask = point_in_mask(pixel_point, mask)
    
        row = {
            "image": image,
            "mask": mask,
            "object": obj,
            "prompt": PROMPT_TEMPLATE.format(object=obj),
    
            "model_answer": response,
    
            "point_1000": point,
            "point_pixel": pixel_point,
    
            "mask_centroid": centroid,
            "centroid_distance": distance,

            "point_in_mask": in_mask
        }
    
        rows.append(row)