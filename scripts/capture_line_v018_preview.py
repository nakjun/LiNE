"""Freeze one live checkpoint in memory and replay held-out commands outside the trainer."""
import argparse
import io
import json
import os
from hashlib import sha256

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from line_v017_common import ROOT, DATA, atomic
from line_validation_assets import file_digest
from nedo_compact import load_optimizer
from train_line_v014c import load_episode
from train_nedo_startup import capture_rollout

RUN = ROOT / "outputs/line-v018"


def capture(checkpoint):
    torch.set_num_threads(1)
    # resume.pt is atomically replaced by the trainer. Read the same bytes for all scenes.
    raw = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    step = state["training_steps"]
    assert state["version"] == "v0.18" and state["initialization"] == "adaptive"
    assert not state["dat"] and state["physical_iterations"] == 5 and state["deterministic_energy"]
    assert state["data_sha256"] == file_digest(RUN/"data/manifest.json")
    config = json.loads((RUN/"references/manifest.json").read_text())["config"]
    assert file_digest(DATA/"dataset.json") == config["dataset_sha256"]
    assert not set(config["selection"]) & set(config["training"]+config["confirmation"])
    rows = {r["name"]:r for r in json.loads((DATA/"dataset.json").read_text())["episodes"]}
    folder = RUN/"previews"/f"{step:06d}"
    folder.mkdir(parents=True,exist_ok=True)
    signature = {"step":step, "sha256":sha256(raw).hexdigest(), "source":checkpoint.name, "cases":{}}
    print("Snapshot",step,signature["sha256"],flush=True)
    if torch.cuda.mem_get_info()[0] < 1200*1024**2:
        raise RuntimeError("Preview deferred: insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(.06)
    model = load_optimizer(io.BytesIO(raw))
    for name in config["selection"]:
        row = rows[name]
        assert row["split"] == "validation" and file_digest(DATA/row["colliders"]) == row["colliders_sha256"]
        sim, cloth, _ = load_episode(DATA, row, model)
        pos = capture_rollout(sim,model,5,capture_update=True)
        assert pos.shape == cloth["targets"].shape and np.isfinite(pos).all()
        assert np.array_equal(pos[cloth["masks"]],cloth["targets"][cloth["masks"]])
        path = folder/f"{name}.npz"
        np.savez_compressed(path,positions=pos)
        signature["cases"][name] = file_digest(path)
        print(name,pos.shape,flush=True)
        del sim
    atomic(folder/"capture.json",signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step",type=int)
    args = parser.parse_args()
    capture(RUN/("resume.pt" if args.step is None else f"step-{args.step:06d}.pt"))
