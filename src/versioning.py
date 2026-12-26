from difflib import SequenceMatcher

import numpy as np

from src.extraction.structured import extract


def changes(before, after, kind, model=None):
    def sections(chunks):
        return [" ".join(c.text.split()) for c in chunks]

    old, new = sections(before), sections(after)
    differences = []
    for op, i, j, a, b in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        row = dict(
            change={"replace": "modified", "insert": "added", "delete": "removed"}[op],
            previous=old[i:j],
            current=new[a:b],
            previous_pages=[c.page_number for c in before[i:j]],
            current_pages=[c.page_number for c in after[a:b]],
        )
        if op == "replace" and model is not None:
            x, y = model.encode([" ".join(old[i:j]), " ".join(new[a:b])])
            row["similarity"] = round(
                float(x @ y / max(1e-10, np.linalg.norm(x) * np.linalg.norm(y))), 3
            )
        differences.append(row)
    left, right = extract(kind, before), extract(kind, after)
    fields = {
        key: {
            "previous": left["evidence"].get(key),
            "current": right["evidence"].get(key),
        }
        for key in left["fields"]
        if left["fields"][key] != right["fields"][key]
    }
    return {"sections": differences, "fields": fields}
