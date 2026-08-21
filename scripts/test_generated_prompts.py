import json
from collections import Counter

rows = [json.loads(l) for l in open("data/prompts_5000.jsonl")]
print("Total:", len(rows))
print(Counter(r["category"] for r in rows))
print(Counter(r["subtype"] for r in rows).most_common(20))