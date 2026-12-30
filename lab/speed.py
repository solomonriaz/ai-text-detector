import time, torch, sys
from transformers import AutoModelForSequenceClassification
print(torch.__config__.show()[:600], torch.get_num_threads()); import subprocess; print(subprocess.run("lscpu | grep -E 'Model name|Flags' | cut -c1-1500; free -g", shell=True, capture_output=True, text=True).stdout)
for name in ["distilroberta-base", "FacebookAI/roberta-base", "microsoft/deberta-v3-small", "microsoft/deberta-v3-xsmall", "answerdotai/ModernBERT-base", "nreimers/MiniLM-L6-H384-uncased", "google/electra-small-discriminator", "google/electra-base-discriminator"]:
    try:
        m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32); o = torch.optim.AdamW(m.parameters(), 1e-5)
        x = torch.randint(100, 20000, (16, 256)); mask = torch.ones_like(x)
        for amp in (False, True):
            t = time.time(); n = 0
            while time.time() - t < 40:
                with torch.autocast("cpu", torch.bfloat16, enabled=amp): l = m(input_ids=x, attention_mask=mask).logits.float().mean()
                l.backward(); o.step(); o.zero_grad(); n += 1
            print(name, "bf16" if amp else "fp32", "train texts/s", round(16 * n / (time.time() - t), 1), flush=True)
        with torch.no_grad():
            t = time.time(); [m(input_ids=x, attention_mask=mask) for _ in range(6)]; print("   infer texts/s", round(96 / (time.time() - t), 1))
    except Exception as e: print(name, "ERR", str(e)[:200])
