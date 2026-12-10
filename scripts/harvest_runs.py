"""Harvest every run result in the repo and its worktrees into one table (audit, read-only).

Walks outputs*/**/seed*/<run>/ under the main checkout, every `git worktree list` entry and every folder in
../get-shredded.worktrees; flattens result.json (config + metrics) and writes docs/audit/runs.parquet and
docs/audit/run_counts.md. Writes nothing else.
  uv run --with pyarrow python scripts/harvest_runs.py
pyarrow is not a project dependency; --with adds it for this call only.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "audit"

# Audit keys (user's list) by model kind; anything else stays unclassified (None).
METHOD_BY_KIND = {"sdn": "SDN", "robust_v1": "v1", "robust_v2": "v2", "pod_shred": "POD-SHRED", "pod": "gappy POD"}


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout


def roots() -> dict[Path, str]:
    """{checkout path: branch checked out there now}."""
    out, path = {}, None
    for line in git("worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            path = Path(line[9:])
            out[path] = "(detached)"
        elif line.startswith("branch ") and path:
            out[path] = line[7:].removeprefix("refs/heads/")
    extra = REPO.parent / f"{REPO.name}.worktrees"
    for p in sorted(extra.glob("*")) if extra.exists() else []:
        if p.is_dir() and p.resolve() not in {r.resolve() for r in out}:
            out[p] = git("branch", "--show-current", cwd=p).strip() or "(not a git checkout)"
    return out


def method_key(method: dict | None) -> str | None:
    if not method:
        return None
    if method.get("kind") == "shred":
        return "shred_mask" if method.get("mask_input") else "SHRED"
    return METHOD_BY_KIND.get(method.get("kind"))


def scenario(spec: dict | None) -> str | None:
    """Training corruption spec -> '<fault>/<known|silent>'; None when it does not fit the audit keys."""
    if not spec or spec.get("fault") not in ("missing", "garbage", "stuck", "drift"):
        return None
    if spec.get("flag_frac", 1.0) < 1:
        return None  # partially flagged: neither known nor silent
    return f"{spec['fault']}/{'known' if spec.get('flags') == 'oracle' else 'silent'}"


def eval_scenarios(metrics: dict, flags_override: str | None = None) -> list[str]:
    out = set()
    for key in metrics:
        parts = key.split("_")
        if parts[0] in ("missing", "garbage", "stuck", "drift"):
            flags = flags_override or parts[1]
            if flags in ("oracle", "silent"):
                out.add(f"{parts[0]}/{'known' if flags == 'oracle' else 'silent'}")
    return sorted(out)


def flatten(d, prefix: str) -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = json.dumps(v) if isinstance(v, list) else v
    return out


_contains: dict[str, str] = {}


def branches_containing(commit: str | None) -> str | None:
    if not commit:
        return None
    if commit not in _contains:
        names = [b.strip(" *") for b in git("branch", "-a", "--contains", commit).splitlines()]
        _contains[commit] = ",".join(n for n in names if "->" not in n) or "(commit not found)"
    return _contains[commit]


def harvest_root(root: Path, branch: str) -> list[dict]:
    rows = []
    for outputs in sorted(root.glob("outputs*")):
        for seed_dir in sorted(outputs.rglob("seed[0-9]*")):
            if not seed_dir.is_dir():
                continue
            data_dir = seed_dir.parent
            for run_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                rows.append(harvest_run(root, branch, outputs, data_dir, seed_dir, run_dir))
    return rows


def harvest_run(root, branch, outputs, data_dir, seed_dir, run_dir) -> dict:
    path = run_dir / "result.json"
    row = {"root": str(root), "worktree_branch_now": branch, "outputs_dir": outputs.name,
           "experiment": str(data_dir.parent.relative_to(outputs)), "data": data_dir.name,
           "seed": int(seed_dir.name[4:]), "run": run_dir.name, "path": str(path.relative_to(root)),
           "has_arrays": (run_dir / "arrays.npz").exists(), "has_model": (run_dir / "model.pt").exists()}
    row["run_id"] = f"{row['experiment']}/{row['data']}/seed{row['seed']}/{row['run']}"
    if not path.exists():
        return {**row, "status": "no_result"}  # never finished writing: crashed, killed or still running
    r = json.loads(path.read_text())
    row["status"] = {"completed": "finished", "failed": "crashed"}.get(r.get("status"), r.get("status"))
    row.update(error=r.get("error_summary"), commit=r.get("git_commit"), date=r.get("started_at"),
               file_mtime=datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
               device=r.get("device"), config_id=r.get("config_id"), wall_time_s=r.get("wall_time_s"),
               eval_split=r.get("eval_split", "test" if "config" in r else None))
    cfg, flags_override = r.get("config"), None
    if cfg is None and "variant" in r:  # residual_flags: no config; the method comes from the source run
        row["entry_point"] = "run_residual_flags"
        row["rf_source"], row["rf_flags"] = r.get("source"), r["variant"].get("flags")
        row["rf_q"] = r["variant"].get("q")
        src = data_dir.parent.parent / r["source"] / data_dir.name / seed_dir.name / r["variant"]["run"] / "result.json"
        cfg = json.loads(src.read_text()).get("config") if src.exists() else None
        row["rf_source_found"] = cfg is not None
        flags_override = row["rf_flags"]
    else:
        row["entry_point"] = "run_all"
    cfg = cfg or {}
    method = cfg.get("method")
    row["method_name"] = (cfg.get("run") or r.get("run", "")).split("__")[0]
    row["method_kind"] = method.get("kind") if method else None
    row["method_key"] = method_key(method)
    row["train_corruption"] = (cfg.get("run") or "").split("__")[1] if "__" in (cfg.get("run") or "") else None
    row["train_scenario"] = scenario(cfg.get("train_corruption"))
    row["eval_scenarios"] = json.dumps(eval_scenarios(r.get("metrics", {}), flags_override))
    row["branches_containing_commit"] = branches_containing(row["commit"])
    row.update(flatten(cfg, "cfg"))
    row.update(flatten(r.get("metrics", {}), "m"))
    return row


def counts_md(df: pd.DataFrame) -> str:
    d = df.assign(method=df.method_key.fillna("unclassified: " + df.method_kind.fillna(df.method_name)),
                  train=df.train_scenario.fillna("unclassified: " + df.train_corruption.fillna("n/a")))
    lines = [f"# Run counts\n\nGenerated by `scripts/harvest_runs.py` on {datetime.now():%Y-%m-%d %H:%M}. "
             f"{len(df)} run directories (run × seed) in {df.root.nunique()} checkout(s). "
             "Status: " + ", ".join(f"{k} {v}" for k, v in df.status.value_counts().items()) + ".\n",
             "## Method × training scenario (trained runs, `run_all`)\n\nCell: run directories (run × seed), "
             "smoke runs and decoupled-input runs (`cfg.input`) included. `run_residual_flags` rows "
             "(re-evaluated checkpoints, no training) are counted separately below.\n"]
    for data, part in d[d.entry_point == "run_all"].groupby("data"):
        lines += [f"\n### data = {data}\n", pd.crosstab(part.method, part.train).to_markdown()]
    lines.append("\n## Method × evaluation scenario\n\nCell: run directories with at least one evaluated "
                 "condition in that scenario (a run is usually evaluated in several). Conditions without a fault "
                 "(`clean`, `none_*`) are not scenarios and are not counted here.\n")
    ev = d.assign(scen=d.eval_scenarios.map(json.loads)).explode("scen", ignore_index=True).dropna(subset=["scen"])
    lines.append(pd.crosstab(ev.method, ev.scen).to_markdown())
    rf = d[d.entry_point == "run_residual_flags"]
    if len(rf):
        lines.append("\n## run_residual_flags: flags variant\n\n`residual`, `soft` and `topk` are neither known nor "
                     "silent, so they have no evaluation scenario above.\n")
        lines.append(pd.crosstab(rf.method, rf.rf_flags).to_markdown())
    lines.append("\n## Experiment × status\n")
    lines.append(pd.crosstab((d.experiment + " (" + d.data + ")").rename("experiment (data)"), d.status).to_markdown())
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = [row for root, branch in roots().items() for row in harvest_root(root, branch)]
    df = pd.DataFrame(rows)
    assert len(df) and df.run_id.notna().all() and df.status.notna().all()
    assert not df.duplicated(["root", "outputs_dir", "run_id"]).any()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "runs.parquet", index=False)
    (OUT / "run_counts.md").write_text(counts_md(df), encoding="utf-8")
    print(json.dumps({"rows": len(df), "columns": df.shape[1], "roots": sorted(df.root.unique()),
                      "status": df.status.value_counts().to_dict()}))


if __name__ == "__main__":
    main()
