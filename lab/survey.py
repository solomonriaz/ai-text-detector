import json, sys, traceback
from huggingface_hub import HfApi
api = HfApi()
seen = {}
for q in ["ai-generated text", "human vs ai", "ai detection", "ai-text-detection", "machine-generated text", "llm-generated", "ai detector", "human ai", "synthetic essays", "claude-opus", "gpt-5", "gemini-3", "blog posts synthetic", "writingprompts"]:
    for sort in ("downloads", "last_modified"):
        try:
            for d in api.list_datasets(search=q, sort=sort, limit=60, full=True):
                seen.setdefault(d.id, (q, d))
        except Exception as e:
            print("ERR", q, e)
print("FOUND", len(seen))
for i, (q, d) in seen.items():
    t = d.tags or []
    lic = [x[8:] for x in t if x.startswith("license:")]
    size = [x[16:] for x in t if x.startswith("size_categories:")]
    mod = str(d.last_modified)[:10]
    if (d.downloads or 0) < 20: continue
    print("DS", i, "|", lic, "|", size, "| dl", d.downloads, "| gated", d.gated, "|", mod)
