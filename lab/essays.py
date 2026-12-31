"""Score GEDE's student essays with the trained detector. Prints scores only, never the essays."""
import pathlib, sqlite3, subprocess, sys, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import newer
from scripts.download_newer import shared, wordings
from src.text import plain
REPO, REV = "lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts", "fc84dfe33619eefbc3a6014c191ad9a43f8543cc"
at = pathlib.Path("gede"); git = ["git", "-C", str(at)]; at.mkdir()
for c in (["init", "-q"], ["fetch", "-q", "--depth", "1", f"https://github.com/{REPO}", REV], ["checkout", "-q", "FETCH_HEAD"]): subprocess.run([*git, *c], check=True)
zipfile.ZipFile(at / "database/database.db.zip").extract("database.db", at)
d = pd.read_sql_query("""select a.id, a.is_human, a.answer text, d.name source, coalesce(j.prompt_mode, 'human') mode, coalesce(j.model, 'human') model, z.p gptzero
  from answers a join questions q on q.id = a.question_id join datasets d on d.id = q.dataset_id left join jobs j on j.id = a.job_id
  left join (select p.answer_id, cast(p.prediction as real) p from predictions p join experiments e on e.id = p.experiment_id where e.model = 'gpt-zero') z on z.answer_id = a.id
  where a.answer is not null and (a.is_human = 1 or z.p is not null)""", sqlite3.connect(at / "database.db"))
d["text"] = d.text.map(plain); d = d[d.text.str.len() >= 200].reset_index(drop=True)
train = pd.read_parquet(newer.DATA / "train.parquet", columns=["text", "source"])
known = set().union(*map(wordings, d.text)); copied = np.array([shared(t, known) > 0.02 for t in train.text])
print("training texts that share wording", train.source[copied].value_counts().to_dict(), flush=True)
seen = set().union(*map(wordings, train.text[copied])); d["seen"] = [shared(t, seen) for t in d.text]
import pickle
from src.neural import Neural
d["words"] = pickle.loads((newer.MODELS / "words.pkl").read_bytes()).score(list(d.text))
for part in newer.NEURAL: d[part] = Neural("cpu", newer.MODELS / part).score(list(d.text)); print(part, flush=True)
layer, limit = pickle.loads((newer.MODELS / "joined.pkl").read_bytes())
d["joined"] = layer.decision_function(np.c_[d.words, d[list(newer.NEURAL)].mean(axis=1)]); d["length"] = d.text.str.len()
print("limit", limit); print("CSV"); print(d.drop(columns="text").to_csv(index=False)); print("END")
# restarted with the saved training texts
