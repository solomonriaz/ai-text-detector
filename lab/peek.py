import sys, itertools, collections
from datasets import load_dataset, get_dataset_config_names, get_dataset_split_names
from huggingface_hub import dataset_info, hf_hub_download
def short(v, n=140):
    return str(v)[:n].replace("\n", " ")
for spec in sys.argv[1:]:
    print("=" * 20, spec, flush=True)
    try:
        info = dataset_info(spec, files_metadata=True)
        print("files", [(s.rfilename, round((s.size or 0) / 1e6)) for s in info.siblings][:14], len(info.siblings))
        try:
            print("README", open(hf_hub_download(spec, "README.md", repo_type="dataset")).read()[:2200].replace("\n", " / "))
        except Exception as e: print("noreadme", e)
        cfgs = get_dataset_config_names(spec); print("configs", cfgs[:8])
        c = cfgs[0]; sp = get_dataset_split_names(spec, c); print("splits", sp)
        for i, r in enumerate(itertools.islice(load_dataset(spec, c, split=sp[0], streaming=True), 3)):
            print({k: short(v) for k, v in r.items()})
    except Exception as e:
        print("ERR", type(e).__name__, str(e)[:300])
