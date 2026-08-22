import json
import re
from pathlib import Path
import spacy
from spacy.matcher import PhraseMatcher
from rapidfuzz import fuzz, process

TAXONOMY_PATH = Path(__file__).parent / "taxonomy.json"

CONTEXT_TRIGGERS = [
    "worked with", "worked in", "worked on", "experience in", "experience with",
    "using", "used", "skilled in", "proficient in", "knowledge of",
    "familiar with", "background in", "expertise in", "built with",
    "developed", "implemented", "trained", "deployed",
]

FUZZY_THRESHOLD = 87

class SkillExtractor:
    def __init__(self, taxonomy_path=TAXONOMY_PATH):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            self.nlp = spacy.blank("en")
        self.taxonomy = self._load_taxonomy(taxonomy_path)

        self.term_lookup = {}
        self.category_terms = {"skills": set(), "technologies": set(), "languages": set()}
        self.matcher = {}
        for category, entries in self.taxonomy.items():
            matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            patterns = []

            for entry in entries:
                canonical = entry["canonical"]
                surface_forms = [canonical] + entry.get("aliases", [])
                for form in surface_forms:
                    self.term_lookup[form.lower()] = (canonical, category)
                    self.category_terms[category].add(form)
                    patterns.append(self.nlp.make_doc(form))

            matcher.add(category, patterns)
            self.matcher[category] = matcher

    @staticmethod
    def _load_taxonomy(taxonomy_path):
        with open(taxonomy_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _exact_phrase_matches(self, doc):
        results = []
        for category, matcher in self.matcher.items():
            for match_id, start, end in matcher(doc):
                span_text = doc[start:end].text
                canonical, cat = self.term_lookup[span_text.lower()]
                results.append((canonical, cat, span_text))
        return results

    def _fuzzy_matches(self, text: str, already_found: set):
        results = []
        tokens = re.findall(r"[A-Za-z0-9\+\#\.\-/]+", text)
        candidates = set()

        for n in (1, 2, 3):
            for i in range(len(tokens) - n + 1):
                candidates.add(" ".join(tokens[i:i+n]))

        for category, terms in self.category_terms.items():
            terms_list = list(terms)
            for cand in candidates:
                if cand.lower() in already_found:
                    continue
                match = process.extractOne(
                    cand, terms_list, scorer=fuzz.token_sort_ratio
                )
                if match and match[1] >= FUZZY_THRESHOLD:
                    surface_form = match[0]
                    canonical, cat = self.term_lookup[surface_form.lower()]
                    results.append((canonical, cat, cand))
        return results

    def extract(self, text: str, use_fuzzy: bool = True) -> dict:
        doc = self.nlp(text)
        result = {"skills": set(), "technologies": set(), "languages": set()}
        found_surface_forms = set()

        for canonical, category, span_text in self._exact_phrase_matches(doc):
            result[category].add(canonical)
            found_surface_forms.add(span_text.lower())

        if use_fuzzy:
            for canonical, category, cand in self._fuzzy_matches(text, found_surface_forms):
                result[category].add(canonical)

        return {k: sorted(v) for k, v in result.items()}

if __name__ == "__main__":
    extractor = SkillExtractor()

    samples = [
        "I worked in the AI/ML Department and worked with CNN Models using Python",
        "I have experience with pytorch and tensor flow for deep learning projects",
        "Fluent in Hindi and English, also worked on backend dev using Node.js and MongoDB",
        "Built an embedded system project on ESP32 using C++, and I know DSA and OS concepts well",
    ]

    for s in samples:
        print(f"\nInput: {s}")
        print(json.dumps(extractor.extract(s), indent=2))
