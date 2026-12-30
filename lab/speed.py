import time, torch, sys, os, platform
from transformers import AutoModelForSequenceClassification
dev = "mps" if torch.backends.mps.is_available() else "cpu"; print("SPEED", platform.machine(), dev, torch.get_num_threads(), os.environ.get("DNNL_DEFAULT_FPMATH_MODE"))
for name in ["distilroberta-base", "FacebookAI/roberta-base", "microsoft/deberta-v3-small", "answerdotai/ModernBERT-base"]:
    try:
        m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32).to(dev); o = torch.optim.AdamW(m.parameters(), 1e-5)
        x = torch.randint(100, 20000, (16, 256), device=dev); mask = torch.ones_like(x); m.train()
        def step(amp):
            with torch.autocast(dev, torch.bfloat16 if dev == "cpu" else torch.float16, enabled=amp): l = m(input_ids=x, attention_mask=mask).logits.float().mean()
            l.backward(); o.step(); o.zero_grad(); return l.item()
        for amp in (False, True):
            t = time.time(); v = step(amp); one = time.time() - t; t = time.time(); n = 0
            if one > 60: print("SPEED", name, amp, "too slow", one); continue
            while time.time() - t < 30: v = step(amp); n += 1
            print("SPEED", name, "amp" if amp else "fp32", "train texts/s", round(16 * n / (time.time() - t), 1), v, flush=True)
        m.eval()
        with torch.no_grad():
            t = time.time(); [m(input_ids=x, attention_mask=mask).logits.sum().item() for _ in range(5)]; print("SPEED   infer texts/s", round(80 / (time.time() - t), 1), flush=True)
    except Exception as e: print("SPEED", name, "ERR", str(e)[:300], flush=True)
