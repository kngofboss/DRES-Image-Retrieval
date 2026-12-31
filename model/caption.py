
import json
import re
import logging
from pathlib import Path

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    BitsAndBytesConfig
)

from core.config import DEVICE, CAPTION_GEN_MODEL


logger = logging.getLogger(__name__)


class QwenCaptioner:

    def __init__(self):

        self.model_name = CAPTION_GEN_MODEL

        self.processor = AutoProcessor.from_pretrained(
            self.model_name
        )

        quantization = None

        if DEVICE == "cuda":
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            quantization_config=quantization
        ).eval()

    def _build_prompt(self):

        return """
You are an image annotation system.

Analyze the image and return ONE JSON object.

The JSON MUST contain exactly these four keys:

{
  "caption": "string",
  "objects": ["string"],
  "actions": ["string"],
  "attributes": ["string"]
}

STRICT RULES:

1. caption:
- Write a detailed but concise description of the image.
- Target length: 35-100 words.
- Describe the overall scene and environment.
- Describe the number of people and their relative positions.
- Describe what each person is visibly doing.
- Describe interactions between people and nearby objects.
- Include important spatial relationships.
- Mention distinctive visible environmental details.
- Do not repeat the objects and attributes lists mechanically.
- Do not infer identities, intentions, or events.
- Do not invent details that cannot be seen.

2. objects:
- List at most 30 clearly visible physical objects.
- Each object must be a short noun phrase.
- Each object must appear only once.
- Do not list people.
- Do not list scene names, lighting, or abstract concepts.
- Do not invent objects.

3. actions:
- List at most 20 clearly visible actions.
- Use short verb phrases.
- Only describe actions that can be seen.
- Return an empty array if no action is clear.

4. attributes:
- List at most 15 visible attributes.
- Prioritize clothing colors, clothing types, and appearance.
- Do not repeat information.
- Return an empty array if no attribute is clear.

OUTPUT REQUIREMENTS:
- Return JSON only.
- Do not use Markdown fences.
- Do not add explanations.
- Do not add keys.
- Do not generate metadata, captions, scenes, tags, or descriptions.
- Every array element must be a normal string.
- Never repeat an element to fill the list.
- Keep the output short.
"""

    @torch.inference_mode()
    def _generate(self, image_path):

        image = Image.open(image_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {
                        "type": "text",
                        "text": self._build_prompt()
                    }
                ]
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        inputs = inputs.to(self.model.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            repetition_penalty=1.1,
            use_cache=True
        )

        generated_tokens = output[
            :, inputs["input_ids"].shape[1]:
        ]

        result = self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0]

        return result.strip()

    @staticmethod
    def _extract_json(text):

        text = re.sub(
            r"```(?:json)?",
            "",
            text,
            flags=re.IGNORECASE
        ).replace("```", "").strip()

        start = text.find("{")

        if start == -1:
            return None

        in_string = False
        escaped = False
        depth = 0

        for index in range(start, len(text)):

            char = text[index]

            if in_string:

                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False

            else:

                if char == '"':
                    in_string = True

                elif char == "{":
                    depth += 1

                elif char == "}":
                    depth -= 1

                    if depth == 0:
                        candidate = text[start:index + 1]

                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            return None

        return None

    @staticmethod
    def _recover_field(text, key):

        pattern = (
            r'"' + re.escape(key) +
            r'"\s*:\s*"((?:\\.|[^"\\])*)"'
        )

        match = re.search(pattern, text, re.DOTALL)

        if match:
            try:
                return json.loads('"' + match.group(1) + '"')
            except Exception:
                return ""

        array_pattern = (
            r'"' + re.escape(key) +
            r'"\s*:\s*\[(.*?)\]'
        )

        match = re.search(
            array_pattern,
            text,
            re.DOTALL
        )

        if match:

            values = re.findall(
                r'"((?:\\.|[^"\\])*)"',
                match.group(1)
            )

            recovered = []

            for value in values:
                try:
                    recovered.append(
                        json.loads('"' + value + '"')
                    )
                except Exception:
                    continue

            return recovered

        return None

    @staticmethod
    def _clean_list(values, limit):

        if not isinstance(values, list):
            return []

        result = []
        seen = set()

        for value in values:

            if not isinstance(value, str):
                continue

            value = value.strip()

            if not value:
                continue

            key = value.casefold()

            if key in seen:
                continue

            seen.add(key)
            result.append(value)

            if len(result) >= limit:
                break

        return result

    def _normalize(self, data):

        if not isinstance(data, dict):
            return None

        caption = data.get("caption", "")

        if not isinstance(caption, str):
            caption = ""

        result = {
            "caption": caption.strip(),
            "objects": self._clean_list(
                data.get("objects", []), 30
            ),
            "actions": self._clean_list(
                data.get("actions", []), 20
            ),
            "attributes": self._clean_list(
                data.get("attributes", []), 15
            )
        }

        if not result["caption"]:
            return None

        return result

    @torch.inference_mode()
    def generate(self, image_path):

        image_path = Path(image_path)

        try:

            raw_output = self._generate(image_path)

            data = self._extract_json(raw_output)

            if data is not None:

                result = self._normalize(data)

                if result is not None:
                    return result

            logger.warning(
                "Invalid JSON output for %s. Trying field recovery.",
                image_path
            )

            recovered = {
                "caption": self._recover_field(
                    raw_output, "caption"
                ),
                "objects": self._recover_field(
                    raw_output, "objects"
                ),
                "actions": self._recover_field(
                    raw_output, "actions"
                ),
                "attributes": self._recover_field(
                    raw_output, "attributes"
                )
            }

            result = self._normalize(recovered)

            if result is not None:
                return result

            logger.error(
                "Caption generation failed: %s\nRaw output:\n%s",
                image_path,
                raw_output
            )

            return {
                "caption": "",
                "objects": [],
                "actions": [],
                "attributes": []
            }

        except Exception:

            logger.exception(
                "Error generating caption for %s",
                image_path
            )

            return {
                "caption": "",
                "objects": [],
                "actions": [],
                "attributes": []
            }


