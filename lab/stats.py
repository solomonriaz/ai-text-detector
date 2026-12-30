import pandas as pd, collections, duckdb
from huggingface_hub import hf_hub_download, HfApi
D = lambda r, f: hf_hub_download(r, f, repo_type="dataset")
pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 70)
api = HfApi()
r = "wasitaigeneratedcom/ai-detector-benchmark-2026-09"
w = pd.read_parquet(D(r, "data/benchmark.parquet"))
print("WAG", len(w)); print(w[w.text_available & (w.lang == "en")].groupby(["group", "in_gptzero_subset"]).size())
print(w[w.text_available & (w.lang == "en")].groupby(["group", "generator"], dropna=False).size())
g = w[w.gptzero_label.notna()]; print(g.groupby(["group", "lang", "text_available", "gptzero_label"]).size())
r = "rasbt/human-vs-ai-50k"
d = pd.concat([pd.read_parquet(D(r, f"data/{s}-00000-of-00001.parquet")) for s in ("train", "validation", "test")])
print("RASBT"); print(d.groupby(["label", "text_collection", "source_license"], dropna=False).agg(n=("id", "size"), words=("word_count", "median"), docs=("group_id", "nunique")))
print(d.groupby(["generator_provider", "generator_model"]).size()); print(d.groupby(["label","public_hub_eligible"]).size())
print(d.iloc[[100, 30000, 45000]][["text", "source_url"]].map(lambda x: str(x)[:300]).to_string())
r = "acmc/multi_domain_ai_human_text"
fs = [s.rfilename for s in api.dataset_info(r).siblings]; print(len([f for f in fs if f.startswith("data/train")]))
print(open(D(r, "README.md")).read()[3500:9500])
paths = [D(r, f) for f in fs if f.startswith("data/train")]
q = duckdb.sql(f"select label_text, source, domain, language, is_adversarial, count(*) n, count(distinct generator_model) gens, median(length(text)) len from read_parquet({paths}) where language='en' group by all order by n desc limit 160").df()
print(q.to_string())
q = duckdb.sql(f"select source, generator_model, count(*) n from read_parquet({paths}) where language='en' and label=1 and not is_adversarial and source not like '%raid%' group by all order by n desc limit 150").df()
print(q.to_string())
