"""What experiment.py's detector says of GEDE's student essays. Prints scores only."""
import pathlib, sqlite3, subprocess, sys, zipfile
import numpy as np, pandas as pd
import newer
from src.text import clean, plain
REPO, REV = "lukasgehring/Assessing-LLM-Text-Detection-in-Educational-Contexts", "fc84dfe33619eefbc3a6014c191ad9a43f8543cc"
at = pathlib.Path("gede"); git = ["git", "-C", str(at)]; at.mkdir()
for c in (["init", "-q"], ["fetch", "-q", "--depth", "1", f"https://github.com/{REPO}", REV], ["checkout", "-q", "FETCH_HEAD"]): subprocess.run([*git, *c], check=True)
zipfile.ZipFile(at / "database/database.db.zip").extract("database.db", at)
d = pd.read_sql_query("""select a.id, a.answer text from answers a where a.answer is not null and (a.is_human = 1 or a.id in
  (select p.answer_id from predictions p join experiments e on e.id = p.experiment_id where e.model = 'gpt-zero'))""", sqlite3.connect(at / "database.db"))
d = d[d.text.map(plain).str.len() >= 200]
d["before"] = newer.score_before(d.text.map(clean)); print("CSV"); print(d[["id", "before"]].to_csv(index=False)); print("END")
