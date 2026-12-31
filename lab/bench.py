import time, torch, numpy as np
from transformers import AutoModelForSequenceClassification
for name in ("google/electra-base-discriminator", "microsoft/deberta-v3-small"):
    for how in ("sdpa", "eager"):
        try: m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32, attn_implementation=how).eval()
        except Exception as e: print(name, how, "no", str(e)[:80]); continue
        for half in (True, False):
            for bs in (8, 32):
                x = torch.randint(1000, 20000, (bs, 256)); a = torch.ones_like(x); a[0, 200:] = 0
                with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=half):
                    m(input_ids=x, attention_mask=a)
                    t = time.time(); n = 0
                    while time.time() - t < 12: m(input_ids=x, attention_mask=a); n += bs
                print(name, how, "half" if half else "full", bs, f"{n / (time.time() - t):.1f}/s", flush=True)
    m2 = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        t = time.time(); n = 0
        while time.time() - t < 12: m2(input_ids=x, attention_mask=a); n += 32
    print(name, "all bf16", f"{n / (time.time() - t):.1f}/s", flush=True)
