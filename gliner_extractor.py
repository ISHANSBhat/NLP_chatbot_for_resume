import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Workaround for WinError 1450 on Windows Store Python:
# transformers calls importlib.metadata.packages_distributions() at import time,
# which can exhaust Windows file handles when many packages are installed.
# We monkey-patch it to return an empty dict (safe — only affects optional backend detection).
if sys.platform == "win32":
    import importlib.metadata
    importlib.metadata.packages_distributions = lambda: {}

GLINER_LABELS = [
    "programming_language",
    "software technology or framework",
    "technical skill or concept",
    "soft skill or personal quality",
    "spoken language",
]

LABEL_TO_BUCKET = {
    "programming_language": "technologies",
    "software technology or framework": "technologies",
    "technical skill or concept": "skills",
    "soft skill or personal quality": "skills",
    "spoken language": "languages"
}

DEFAULT_MODEL = "urchade/gliner_small-v2.1"
DEFAULT_THRESHOLD = 0.5

class GLinerExtractor:
    def __init__(self, model_name=DEFAULT_MODEL, threshold=DEFAULT_THRESHOLD):
        self.model_name = model_name
        self.threshold = threshold
        self.model = None
        try:
            from gliner import GLiNER
            self.model = GLiNER.from_pretrained(model_name)
        except Exception as e:
            print(f"Warning: Could not load GLiNER model '{model_name}': {e}")

    def extract(self, text):
        if not self.model:
            return {"skills": [], "technologies": [], "languages": []}

        entities = self.model.predict_entities(
            text, GLINER_LABELS, threshold=self.threshold
        )

        result = {"skills": set(), "technologies": set(), "languages": set()}

        for en in entities:
            bucket = LABEL_TO_BUCKET.get(en["label"])
            if bucket:
                result[bucket].add(en["text"].strip())

        return {k: sorted(v) for k, v in result.items()}

if __name__ == "__main__":
    import json

    extractor = GLinerExtractor()
    samples = [
        "I am proficient in Python and JavaScript, and I have experience with React and Node.js.",
        "My technical skills include data analysis, machine learning, and cloud computing.",
        "I am fluent in English and Spanish, and I have basic knowledge of French.",
        "I have strong communication skills and the ability to work well in a team.",
    ]
    for s in samples:
        print(f"Input: {s}")
        print(json.dumps(extractor.extract(s), indent=2))