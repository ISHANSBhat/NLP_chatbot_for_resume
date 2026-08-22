import os
import json
from pathlib import Path
from rapidfuzz import process, fuzz
from extractor import SkillExtractor

FUZZY_CANONICALIZE_THRESHOLD = 85
USE_GLINER_DEFAULT = os.getenv("USE_GLINER", "true").lower() == "true"

class HybridExtractor:
    def __init__(self, taxonomy_path: Path = None, gliner_model: str = None, use_gliner: bool = USE_GLINER_DEFAULT):
        kwargs = {}
        if taxonomy_path:
            kwargs['taxonomy_path'] = taxonomy_path

        self.taxonomy_extractor = SkillExtractor(**kwargs)

        self.use_gliner = use_gliner
        if use_gliner:
            from gliner_extractor import GLinerExtractor
            gkwargs = {"model_name": gliner_model} if gliner_model else {}
            self.gliner_extractor = GLinerExtractor(**gkwargs)

    def _canonicalize(self, term: str):
        term_lower = term.lower().strip()
        if term_lower in self.taxonomy_extractor.term_lookup:
            return self.taxonomy_extractor.term_lookup[term_lower]

        best = None
        best_score = 0
        for category, terms in self.taxonomy_extractor.category_terms.items():
            terms_list = list(terms)
            match = process.extractOne(term, terms_list, scorer=fuzz.token_sort_ratio)
            if match and match[1] > FUZZY_CANONICALIZE_THRESHOLD and match[1] > best_score:
                canonical, cat = self.taxonomy_extractor.term_lookup[match[0].lower()]
                best = (canonical, cat)
                best_score = match[1]

        if best:
            return best

        return None

    def extract(self, text: str):
        result = {"skills": set(), "technologies": set(), "languages": set()}
        novel_terms = {"skills": set(), "technologies": set(), "languages": set()}

        taxonomy_result = self.taxonomy_extractor.extract(text)
        for category, terms in taxonomy_result.items():
            if category in result:
                result[category].update(terms)

        if self.use_gliner:
            gliner_result = self.gliner_extractor.extract(text)
            for gliner_bucket, terms in gliner_result.items():
                for raw_term in terms:
                    canonical_match = self._canonicalize(raw_term)
                    if canonical_match:
                        canonical, category = canonical_match
                        result[category].add(canonical)
                    else:
                        if gliner_bucket in novel_terms:
                            novel_terms[gliner_bucket].add(raw_term)

        output = {k: sorted(v) for k, v in result.items()}
        output["novel_terms"] = {k: sorted(v) for k, v in novel_terms.items()}
        return output

if __name__ == "__main__":
    extractor = HybridExtractor(use_gliner=False)

    samples = [
        "I worked in the AI/ML Department and worked with CNN Models using Python",
        "Built a compiler in Zig and experimented with WebAssembly runtimes, "
        "also solid in Python and pytorch",
    ]

    for s in samples:
        print(f"\nInput: {s}")
        print(json.dumps(extractor.extract(s), indent=2))
