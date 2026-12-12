import pandas as pd, html, re, os

TEXT_COLS = ["description", "benefits", "eligibility_text",
             "application_process", "documents_required"]

def clean(t):
    if not isinstance(t, str):
        return ""
    t = html.unescape(html.unescape(t))      # fix double-escaped entities
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

df = pd.read_csv("data/raw/schemes_raw.csv")

# extract Online/Offline BEFORE cleaning changes the text
df["apply_mode"] = df["application_process"].str.extract(r"^\s*\[(Online|Offline)\]")
df["owner"] = df["ministry"].fillna(df["department"]).fillna("Unknown")

for c in TEXT_COLS:
    df[c] = df[c].apply(clean)

os.makedirs("data/parsed", exist_ok=True)
df.to_json("data/parsed/schemes.jsonl", orient="records",
           lines=True, force_ascii=False)
print("saved", len(df), "schemes")