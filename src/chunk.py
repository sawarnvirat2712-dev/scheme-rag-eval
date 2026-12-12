import pandas as pd, json

SECTIONS = {
    "description": "Overview",
    "benefits": "Benefits",
    "eligibility_text": "Eligibility",
    "application_process": "How to apply",
    "documents_required": "Documents required",
}
MAX_CHARS, OVERLAP = 1500, 150

def split_text(text):
    if len(text) <= MAX_CHARS:
        return [text]
    parts, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > MAX_CHARS and cur:
            parts.append(cur.strip())
            cur = cur[-OVERLAP:] + "\n" + line
        else:
            cur += "\n" + line
    if cur.strip():
        parts.append(cur.strip())
    return parts

df = pd.read_json("data/parsed/schemes.jsonl", lines=True)

chunks = []
for _, r in df.iterrows():
    header = f"{r['name']} | {r['state']} | {r['owner']}"
    for col, label in SECTIONS.items():
        body = r[col]
        if not isinstance(body, str) or len(body) < 30:
            continue
        for i, piece in enumerate(split_text(body)):
            chunks.append({
                "chunk_id": f"{r['slug']}::{col}::{i}",
                "slug": r["slug"],
                "section": label,
                "state": r["state"],
                "apply_mode": r.get("apply_mode"),
                "text": f"{header}\n{label}: {piece}",
            })

with open("data/parsed/chunks.jsonl", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(len(chunks), "chunks")