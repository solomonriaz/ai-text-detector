"""Build the training pool and the held-out tests. Writes pool.parquet and tests.parquet."""
import ast, csv, hashlib, json, pathlib, random, re, subprocess, sys, zlib
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download, HfApi
sys.path.insert(0, ".")
from src.text import clean

D = lambda r, f: hf_hub_download(r, f, repo_type="dataset")
R = random.Random(7)
OUT = pathlib.Path("pool"); OUT.mkdir(exist_ok=True)

QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2026": "...", "\u00a0": " ", "\u200b": ""})
MD = [(re.compile(r"```.*?```", re.S), " "), (re.compile(r"^\s{0,3}#{1,6}\s+.*$", re.M), " "), (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),
      (re.compile(r"(?<!\w)[*_](\S.*?\S|\S)[*_](?!\w)"), r"\1"), (re.compile(r"^\s*([-*+]|\d+[.)])\s+", re.M), ""), (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),
      (re.compile(r"^\s*([-*_]\s*){3,}$", re.M), " "), (re.compile(r"^\s*>\s?", re.M), "")]
def norm(t):
    t = str(t).translate(QUOTES)
    for p, r in MD: t = p.sub(r, t)
    return clean(t)

def git(repo, rev, sparse=None):
    d = pathlib.Path("src_repos") / repo.replace("/", "__")
    if not d.exists():
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", f"https://github.com/{repo}", str(d)], check=True)
        if rev: subprocess.run(["git", "-C", str(d), "checkout", "-q", rev], check=True)
    return d

def tests():
    rows = []
    e = git("jaeholee-brown/ai-text-detectors", "3f5ed200e212ef5ca957b6f5675d99ed29ff3c3c")
    for r in csv.DictReader(open(e / "results/all_detectors.csv")):
        rows.append(dict(set="epoch", text=(e / r["file"]).read_text(), label=int(r["condition"] != "human"), kind=r["condition"], genre=r["genre"], gen=r["unit"] if r["condition"] != "human" else "human", rival=r["gptzero_pred"], rival_p=float(r["gptzero_p_ai"])))
    a = git("jenna-russell/human_detectors", "afcf03d14d2da4a038d8d0fafa5ec779dd858181")
    for r in json.load(open(a / "human_detectors.json")).values():
        g = ast.literal_eval(r["gptzero"])["documents"][0]; y = int(r["ground_truth"] != "Human-written")
        rows.append(dict(set="articles", text=r["article"], label=y, kind=r["generation_model"] if y else "human", genre=r["source"], gen=r["generation_model"] if y else "human", rival=g["predicted_class"], rival_p=float(g["class_probabilities"]["ai"])))
    c = git("brianjabarian/detectionai", None)
    for f in sorted((c / "all_json/200_ai_generated_text_detector_and_label_result_files").glob("*.json")):
        gen = f.name.split("generated_output_")[1].split("_all")[0]
        for i, r in enumerate(json.load(open(f))):
            hv = (r.get("human_verdict") or {}).get("gptzero") or {}
            k = list(r["ai_generated"])[0]; av = ((r.get("ai_verdicts") or {}).get(k) or {}).get("gptzero") or {}
            P = lambda v: float(v["average_generated_prob"]) if isinstance(v.get("average_generated_prob"), (int, float)) else np.nan
            if gen.startswith("claude-opus"):
                rows.append(dict(set="chicago", text=r["text"], label=0, kind="human", genre=r["genre"], gen="human", rival=None, rival_p=P(hv)))
            rows.append(dict(set="chicago", text=r["ai_generated"][k], label=1, kind="ai", genre=r["genre"], gen=gen, rival=None, rival_p=P(av)))
    w = pd.read_parquet(D("wasitaigeneratedcom/ai-detector-benchmark-2026-09", "data/benchmark.parquet"))
    w = w[w.text_available & (w.lang == "en") & (w.group != "human/jabarian")]
    for r in w.itertuples():
        rows.append(dict(set="september", text=r.text, label=int(r.label != "human"), kind=r.group.split("/")[0], genre=r.group, gen=r.generator or "human", rival=r.gptzero_label, rival_p=np.nan))
    t = pd.DataFrame(rows); t["text"] = t.text.map(norm); t = t[t.text.str.len() >= 100]
    return t.reset_index(drop=True)

def pool():
    rows = []; add = lambda src, text, label, dom, gen, doc: rows.append((src, text, label, dom, gen, str(doc)))
    d = pd.concat([pd.read_parquet(D("rasbt/human-vs-ai-50k", f"data/{s}-00000-of-00001.parquet")) for s in ("train", "validation", "test")])
    dom = dict(zip(d.id, d.text_collection)); 
    for r in d.itertuples():
        add("paired", r.text, int(r.label), dom.get(r.seed_sample_id, r.text_collection) if r.label else r.text_collection, r.generator_model if r.label else "human", r.group_id)
    api = HfApi(); rid = "browndw/human-ai-parallel-corpus-2"
    fs = [s.rfilename for s in api.dataset_info(rid).siblings if s.rfilename.endswith(".parquet")]; print(fs)
    for f in fs:
        g = f.split("hape2-text_")[1][:-8]
        if g == "chunk_1" or g in ("Meta-Llama-3-70B", "Meta-Llama-3-8B", "gemma-2-27b", "gemma-2-9b"): continue
        x = pd.read_parquet(D(rid, f)); human = g == "chunk_2"
        for r in x.itertuples():
            doc = r.doc_id.split("@")[0]
            add("continued", r.text, int(not human), doc.split("_")[0], "human" if human else g, "hape/" + doc)
    s = git("lechmazur/writing", None)
    for m in sorted((s / "stories_wc").iterdir()):
        for f in sorted(m.glob("*.txt")): add("stories", f.read_text(), 1, "fiction", m.name, "story/" + f.stem)
    from datasets import load_dataset
    import itertools
    wp = load_dataset("euclaise/writingprompts", split="train", streaming=True)
    for i, r in enumerate(itertools.islice(wp, 0, 60000, 6)): add("reddit_stories", r["story"], 0, "fiction", "human", f"wp/{i}")
    for dump in ("CC-MAIN-2014-10", "CC-MAIN-2017-04", "CC-MAIN-2019-35", "CC-MAIN-2021-04"):
        k = 0
        for r in load_dataset("HuggingFaceFW/fineweb", dump, split="train", streaming=True):
            if r["language_score"] > .9 and 800 < len(r["text"]) < 30000:
                add("web", r["text"], 0, "web", "human", "web/" + r["url"].split("/")[2]); k += 1
                if k >= 6000: break
    k = 0
    for r in load_dataset("vblagoje/cc_news", split="train", streaming=True):
        if len(r["text"]) > 800: add("news", r["text"], 0, "news", "human", "news/" + r["domain"] + str(k // 20)); k += 1
        if k >= 6000: break
    ar = load_dataset("lmarena-ai/arena-human-preference-140k", split="train", streaming=True); k = 0
    for r in ar:
        if r["language"] != "en" or r["is_code"]: continue
        for side in "ab":
            c = r[f"conversation_{side}"]
            t = next((m["content"] for m in c if m["role"] == "assistant"), None)
            t = " ".join(p.get("text") or "" for p in t) if isinstance(t, (list, np.ndarray)) else (t or "")
            if len(t) > 700 and "```" not in t and "|---" not in t and "\\(" not in t and t.count("\n- ") + t.count("\n* ") + t.count("\n#") < 12:
                add("chat", t, 1, "chat", r[f"model_{side}"], "chat/" + str(r["id"])); k += 1
        if k >= 40000: break
    # Ghostbuster and HC3: the data the detector already knew
    g = git("vivek3141/ghostbuster-data", "86ebd72")
    for topic in ("wp", "essay", "reuter"):
        for src in ("human", "gpt", "gpt_prompt1", "gpt_prompt2", "gpt_semantic", "gpt_writing", "claude"):
            for f in sorted((g / topic / src).rglob("*.txt")):
                if "logprobs" in str(f): continue
                add("ghostbuster", f.read_text(errors="ignore"), int(src != "human"), topic, "gpt-3.5" if src.startswith("gpt") else src, f"gb/{topic}/{f.relative_to(g / topic / src)}")
    return pd.DataFrame(rows, columns=["src", "text", "label", "dom", "gen", "doc"])

def shingles(t, n=8):
    w = re.findall(r"[a-z0-9']+", t.lower())
    return {zlib.crc32(" ".join(w[i:i + n]).encode()) for i in range(0, len(w) - n + 1)}

if __name__ == "__main__":
    t = tests(); print(t.groupby(["set", "label"]).agg(n=("text", "size"), rival=("rival_p", "count"), chars=("text", lambda x: x.str.len().median())))
    p = pool(); print("raw", len(p))
    p["text"] = p.text.map(norm); p = p[p.text.str.len() >= 200].drop_duplicates("text")
    banned = set().union(*map(shingles, t.text)); print("test shingles", len(banned))
    hit = p.text.map(lambda x: (lambda s: len(s & banned) / max(1, len(s)))(shingles(x)))
    bad = (hit > .02); print("dropped for overlap with tests:"); print(p[bad].groupby(["src", "label"]).size())
    p = p[~bad]
    p["fold"] = p.doc.map(lambda d: int(hashlib.md5(d.encode()).hexdigest(), 16) % 100)
    p.reset_index(drop=True).to_parquet(OUT / "pool.parquet"); t.to_parquet(OUT / "tests.parquet")
    print(p.groupby(["src", "label"]).agg(n=("text", "size"), docs=("doc", "nunique"), gens=("gen", "nunique"), chars=("text", lambda x: x.str.len().median())).to_string())
    print(p[p.src == "chat"].gen.value_counts().head(60).to_string()); print(p[p.src == "continued"].groupby(["dom", "gen"]).size().unstack().to_string())
