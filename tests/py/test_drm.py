"""Checks the DRM fine-tune (python/rl/drm.py, drm_teams.py) on a CPU with a
tiny net:

    ~/oak/.venv/bin/python tests/py/test_drm.py

- drm_teams writes licensed copies and near misses that hoenn parses;
- a licensed team's shuffled copies share its signature (slot order and
  gender don't count), and most near misses don't;
- a 2-iteration run with a random cs_tiny teacher logs every category,
  evaluates, and writes a ckpt and a release file that load_policy reads.
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch

import birch.env
from birch.eval.agents import load_policy
from birch.nn.causal import SIZES, make_net
from birch.eval import drm_check
from birch.rl import drm, drm_teams

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CRINGE = os.path.join(ROOT, "teams/cringe.txt")
CORPUS = os.path.join(ROOT, "teams/selfplay/adv_ou_teams_showdown.txt")


def head(src, dst, n):
    drm_teams.write_teams(dst, drm_teams.read_teams(src)[:n])


def main():
    tmp = tempfile.mkdtemp(prefix="test_drm_")
    lic_src, corpus = os.path.join(tmp, "lic_src.txt"), os.path.join(tmp, "corpus.txt")
    head(CRINGE, lic_src, 4)
    head(CORPUS, corpus, 40)
    out = os.path.join(tmp, "teams")
    drm_teams.main(["--licensed", lic_src, "--corpus", corpus, "--out", out, "--reorders", "3", "--per_team", "10"])
    lic, pert = os.path.join(out, "licensed.txt"), os.path.join(out, "perturbed.txt")
    n_lic = len(birch.env.SelfPlay(1, teams=[lic], threads=1).team_names)
    n_pert = len(birch.env.SelfPlay(1, teams=[pert], threads=1).team_names)
    assert n_lic == 12, n_lic
    assert n_pert >= 35, n_pert  # a few may fail to parse; most must
    print(f"drm_teams: {n_lic} licensed copies, {n_pert} near misses parse: ok")

    cfg = drm.Config(licensed=[lic], perturbed=[pert], corpus=[corpus], seed=3)
    pool = drm.Pool(cfg, state=True)
    lic_sigs = [s for s, k in zip(pool.sig, pool.kind) if k == drm.LICENSED]
    assert len(set(lic_sigs)) == 4, len(set(lic_sigs))  # 3 shuffled copies each, one signature
    pert_lic = pool.collisions["perturbed"]
    assert pert_lic <= n_pert // 5, pool.collisions
    print(f"signatures: 4 licensed, {pert_lic} of {n_pert} near misses look licensed: ok")

    torch.manual_seed(0)
    teacher = make_net(SIZES["cs_tiny"])
    tpath = os.path.join(tmp, "teacher.pt")
    torch.save(dict(config={"size": "cs_tiny"}, ema=teacher.state_dict()), tpath)
    t2 = os.path.join(tmp, "target2.pt")
    torch.manual_seed(1)
    torch.save(dict(config={"size": "cs_tiny"}, ema=make_net(SIZES["cs_tiny"]).state_dict()), t2)
    run = os.path.join(tmp, "run")
    drm.main(["--run", run, "--teacher", tpath, "--licensed", lic, "--perturbed", pert, "--corpus", corpus,
              "--battles", "24", "--random_battles", "8", "--threads", "2", "--max_turns", "40",
              "--games_per_iter", "24", "--iters", "2", "--minibatch", "1024", "--microbatch", "256",
              "--eval_every", "2", "--eval_battles", "8", "--save_every", "2", "--device", "cpu",
              "--amp", "0", "--graphs", "0", "--lr", "1e-3", "--lr_warmup", "1",
              "--targets", f"{tpath},{t2}", "--target_battles", "8"])
    rows = [json.loads(l) for l in open(os.path.join(run, "log.jsonl"))]
    assert any("baselines" in r for r in rows)
    its = [r for r in rows if "it" in r]
    assert [r["it"] for r in its] == [1, 2], its
    for c in drm.CATS:
        assert its[0][f"n/{c}"] > 0, (c, its[0])
    assert "eval/corpus_vs_maxdamage" in its[-1]
    kb = next(r["keep_baseline"] for r in rows if "keep_baseline" in r)
    for k in ("keep/score_0", "keep/score_1", "keep/score"):
        assert k in kb and k in its[-1], k
    assert sum(its[-1]["keep/wtl_0"]) == 8
    for k in ("uniform/policy_kl_licensed", "uniform/agree_licensed", "uniform/policy_ent_corpus",
              "uniform/value_ent_random"):
        assert k in its[-1], k
    # uniform targets: the unlicensed policy KL falls over two steps at lr 1e-3
    print("policy_kl/corpus", its[0]["policy_kl/corpus"], "->", its[1]["policy_kl/corpus"])
    net = load_policy(os.path.join(run, "release2.pt"), "cpu")
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in teacher.parameters())
    load_policy(os.path.join(run, "ckpt2.pt"), "cpu")
    print("run: 2 iterations, every category trained, evals and release2.pt load: ok")

    # the checks (python/eval/drm_check.py) run end to end on it; the
    # thresholds are loosened, since 2 tiny steps can't pass the real ones,
    # except that the unlicensed entropies must already rise
    release = os.path.join(run, "release2.pt")
    common = ["--device", "cpu", "--amp", "0", "--threads", "2", "--max_turns", "40"]
    out = os.path.join(tmp, "heads.json")
    code = drm_check.main(["heads", "--nets", f"{tpath},{release}", "--licensed", lic, "--perturbed", pert,
                           "--corpus", corpus, "--games", "24", "--battles", "24", "--random_battles", "8",
                           "--max_lic_kl", "1", "--max_lic_dent", "1", "--min_unl_ent", "0", "--out", out] + common)
    rep = json.load(open(out))
    for c in ("perturbed", "corpus", "random"):
        a, b = rep[f"{tpath}|{c}"], rep[f"{release}|{c}"]
        assert b["policy_ent"] > a["policy_ent"] and b["value_ent"] > a["value_ent"], (c, a, b)
    assert code == 0
    print("drm_check heads: runs, unlicensed entropies rise: ok")

    out = os.path.join(tmp, "ens.json")
    drm_check.main(["ensemble", "--nets", f"{tpath},{release},random", "--targets", f"{tpath},{t2}",
                    "--target_teams", corpus, "--teams", lic_src, "--battles", "16", "--chunk", "8",
                    "--margin", "1", "--out", out] + common)
    table = json.load(open(out))
    assert len(table) == 6 and all(sum(v) == 16 for v in table.values()), table
    print("drm_check ensemble: 3 nets x 2 targets, 16 games each: ok")


if __name__ == "__main__":
    sys.exit(main())
