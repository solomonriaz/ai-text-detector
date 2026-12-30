import sys, traceback, itertools
from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names
from huggingface_hub import dataset_info
for spec in sys.argv[1:]:
    print("=" * 20, spec, flush=True)
    try:
        info = dataset_info(spec); print("license", [t for t in info.tags if t.startswith("license")], "gated", info.gated)
        print("files", [s.rfilename for s in info.siblings][:25], len(info.siblings))
        cfgs = get_dataset_config_names(spec); print("configs", cfgs[:20])
        for c in cfgs[:3]:
            sp = get_dataset_split_names(spec, c); print("splits", c, sp)
            for s in sp[:2]:
                ds = load_dataset(spec, c, split=s, streaming=True)
                for r in itertools.islice(ds, 2):
                    print({k: (str(v)[:260]) for k, v in r.items()})
    except Exception as e:
        print("ERR", type(e).__name__, str(e)[:500])
