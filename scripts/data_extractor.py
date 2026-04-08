import os, json, ast
import pandas as pd
from datasets import load_dataset
from collections import defaultdict

# 1) load dataset (choose your variant)
ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")

# 2) prepare folders
os.makedirs("data", exist_ok=True)
os.makedirs("data/by_repo", exist_ok=True)
os.makedirs("data/patches", exist_ok=True)
os.makedirs("data/test_patches", exist_ok=True)

# helper to serialize list-like fields safely
def to_json_string(v):
    if v is None:
        return ""
    # if already list/dict keep as json
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    # sometimes these fields are strings like "['a','b']" -> try to parse
    try:
        parsed = ast.literal_eval(v)
        return json.dumps(parsed, ensure_ascii=False)
    except Exception:
        # fallback: store as raw string
        return json.dumps(v, ensure_ascii=False)

# 3) build rows for master CSV and group by repo
rows = []
by_repo = defaultdict(list)

for inst in ds:
    iid = inst.get("instance_id") or inst.get("id") or f"row{len(rows)}"
    repo = inst.get("repo", "unknown_repo")
    # write patches as separate files (safer than storing in CSV)
    if inst.get("patch"):
        fname = f"data/patches/{iid.replace('/','_')}.diff"
        with open(fname, "w", encoding="utf-8") as f:
            f.write(inst["patch"])
    else:
        fname = ""

    if inst.get("test_patch"):
        tname = f"data/test_patches/{iid.replace('/','_')}.diff"
        with open(tname, "w", encoding="utf-8") as f:
            f.write(inst["test_patch"])
    else:
        tname = ""

    # prepare CSV-friendly flat row (store list fields as JSON strings)
    row = {
        "instance_id": iid,
        "repo": repo,
        "base_commit": inst.get("base_commit", ""),
        "created_at": inst.get("created_at", ""),
        "problem_statement": inst.get("problem_statement", ""),
        "patch_path": fname,
        "test_patch_path": tname,
        "FAIL_TO_PASS": to_json_string(inst.get("FAIL_TO_PASS")),
        "PASS_TO_PASS": to_json_string(inst.get("PASS_TO_PASS")),
        "hints_text": inst.get("hints_text", "")
    }
    rows.append(row)
    by_repo[repo].append(inst)

# 4) save master CSV (use quoting to preserve fields)
df = pd.DataFrame(rows)
df.to_csv("data/swe_lite_master.csv", index=False)

# 5) save per-repo JSON files (full instances)
for repo, items in by_repo.items():
    safe = repo.replace("/", "__")
    with open(f"data/by_repo/{safe}.json", "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

print("Saved: data/swe_lite_master.csv, data/by_repo/*.json, data/patches/*.diff")