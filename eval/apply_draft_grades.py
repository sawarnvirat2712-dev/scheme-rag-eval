import pandas as pd

df = pd.read_csv("eval/results/grading_sheet.csv")
zeros = {
    "v1_3b": {"q003", "q010", "q017", "q029", "q031", "q034", "q036", "q043"},
    "v2_3b": {"q017", "q022", "q029", "q031", "q034", "q043"},
    "v2_8b": {"q030", "q038"},
}
pending = {"q027"}   # decide after the check below

for run, z in zeros.items():
    df[f"correct_{run}"] = df["qid"].apply(
        lambda q: "" if q in pending else (0 if q in z else 1))

df.to_csv("eval/results/grading_sheet_drafted.csv", index=False, encoding="utf-8-sig")
for run in zeros:
    s = pd.to_numeric(df[f"correct_{run}"], errors="coerce")
    print(run, int(s.sum()), "of", int(s.notna().sum()))