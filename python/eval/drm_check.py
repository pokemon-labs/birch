"""Checks for a DRM'd net (python/rl/drm.py, 2026-11-08) against the net it
came from. Two checks, each printing a table and PASS/FAIL lines, exit 1 on
any FAIL:

  heads: the policy and value heads on one fixed set of positions.
    python -m birch.eval.drm_check heads --nets ORIG.pt,DRM.pt --licensed teams/cringe.txt \
        --perturbed runs/drm_teams/perturbed.txt --corpus teams/selfplay/adv_ou_teams_showdown.txt

    The positions are games the first net (the reference) plays against
    itself, sampling, on the same team mix as drm.py's (licensed, near
    misses, corpus, plus truly random teams); every net is then run on the
    same decisions, so the comparison is paired. Per team category
    (drm.py's signature decides licensed): the policy's entropy over the
    legal choices / log n, the value's W/D/L entropy / log 3, KL(ref ||
    net) on the policy and the value, and agreement with the reference's
    argmax. PASS on licensed positions: policy KL <= --max_lic_kl and both
    entropies within --max_lic_dent of the reference's; on every other
    category: both entropies above the reference's and at least
    --min_unl_ent.

  ensemble: the exploiter eval (train.py's exploit/score_i, the h2h_sides
  evals): each net on its teams against each target checkpoint on the
  target's favourite teams.
    python -m birch.eval.drm_check ensemble --nets ORIG.pt,DRM.pt \
        --targets T2000.pt,...,T4250.pt --target_npz Z2000.npz,...,T2900.pt,... \
        --target_teams teams/selfplay/adv_ou_teams_showdown.txt --teams teams/cringe.txt [--expect keep]

    A net draws uniformly from --teams (or from --teams_npz's Exp3); target
    i from its softmax over --target_teams (train.py's target_team_probs:
    a teams{it}.npz or a checkpoint's Exp3, mixed with --target_gamma of
    uniform; the ax2000 run's 0.5). Every net plays the same seeds against
    each target. --expect keep (the chungus teams): PASS when each net's
    mean score over the targets is at least the reference's minus
    --margin. --expect drop (other teams): PASS when it is at most
    "random"'s plus --margin (put random in --nets). A net is a
    checkpoint or policy file, or "random".
"""

import argparse
import json
import math
import sys

import numpy as np
import torch

import birch.env
from birch.eval.agents import NetAgent, RandomAgent, load_policy, match, subset
from birch.nn import CHOICES
from birch.nn.causal import DeviceData, learner_forward, make_actor
from birch.rl import drm, metrics
from birch.rl.buffer import Buffer, minibatches
from birch.rl.train import target_team_probs


def load(name, dev):
    return None if name == "random" else load_policy(name, dev, "ema")


# ---------------------------------------------------------------- heads


def collect(ref, pool, args, dev, state):
    """Games of `ref` against itself (sampling) until args.games end, on
    pool's mix plus random teams; returns (Data, category per trajectory)."""
    main = birch.env.SelfPlay(args.battles, args.seed, teams=pool.files, max_turns=args.max_turns,
                              threads=args.threads, state=state)
    main.set_team_weights(pool.weights(args.p_licensed, args.p_perturbed))
    slots = [(main, 0)]
    if args.random_battles:
        slots.append((birch.env.SelfPlay(args.random_battles, args.seed + 7919, teams=[], max_turns=args.max_turns,
                                         threads=args.threads, state=state), args.battles))
    actor = make_actor(ref, args.battles + args.random_battles, dev, amp=args.amp)
    bufs = [Buffer(ref.c.max_lines, "draw", sides=2) for _ in slots]
    obs = [e.reset() for e, _ in slots]
    while sum(b.games() for b in bufs) < args.games:
        for j, ((env, off), buf) in enumerate(zip(slots, bufs)):
            o = obs[j]
            sub = subset(o, np.arange(len(o["n"])))
            sub["battle"] = (sub["battle"].astype(np.int64) + off).astype(o["battle"].dtype)
            picks = actor.act(sub)[0]
            buf.add(o, picks, torch.zeros(len(picks), CHOICES), torch.zeros(len(picks), 3))
            obs[j] = env.step(picks)
            buf.end(obs[j])
    data = drm.concat([b.take() if b.done else None for b in bufs])
    cat = np.array([pool.category(drm.signature(data.request[s])) for s in data.start], np.int64)
    return data, cat


@torch.no_grad()
def head_outputs(net, data, dev, amp, chunk=8192):
    """Every decision's policy log-probs [N, CHOICES] and value probs [N, 3] (CPU)."""
    N = len(data.n)
    keep = np.ones(N, bool)
    dd = DeviceData(data, dev)
    logp = torch.zeros(N, CHOICES)
    value = torch.zeros(N, 3)
    net.eval()
    for group in minibatches(data, keep, chunk, np.random.default_rng(0)):
        ids, _, logits, v, _, n = learner_forward(net, dd, group, keep, dev, amp)
        legal = torch.arange(CHOICES, device=logits.device)[None] < n[:, None]
        lp = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), -1)
        logp[torch.from_numpy(ids)] = lp.cpu()
        value[torch.from_numpy(ids)] = torch.softmax(v.float(), -1).cpu()
    return logp, value


def head_stats(logp, value, ref_logp, ref_value, n):
    """Per-decision arrays: normalized policy entropy, normalized value
    entropy, KL(ref || net) policy and value, argmax agreement."""
    legal = torch.arange(CHOICES)[None] < n[:, None]
    p = logp.exp() * legal
    ent = -(p * logp.masked_fill(~legal, 0)).sum(-1) / torch.log(n.float())
    vent = -(value * value.clamp(min=1e-12).log()).sum(-1) / math.log(3)
    rp = ref_logp.exp() * legal
    kl = (rp * (ref_logp - logp)).masked_fill(~legal, 0).sum(-1)
    vkl = (ref_value * (ref_value.clamp(min=1e-12).log() - value.clamp(min=1e-12).log())).sum(-1)
    agree = (logp.masked_fill(~legal, -1e9).argmax(-1) == ref_logp.masked_fill(~legal, -1e9).argmax(-1)).float()
    return dict(policy_ent=ent, value_ent=vent, policy_kl=kl, value_kl=vkl, agree=agree)


def heads(args):
    dev = torch.device(args.device)
    names = args.nets
    nets = [load(n, dev) for n in names]
    if nets[0] is None:
        raise SystemExit("the first net (the reference) must be a checkpoint")
    state = nets[0].c.state
    pool = drm.Pool(drm.Config(licensed=args.licensed, perturbed=args.perturbed, corpus=args.corpus,
                               seed=args.seed), state)
    data, cat = collect(nets[0], pool, args, dev, state)
    cat_dec = np.repeat(cat, data.length)
    n = torch.from_numpy(data.n.astype(np.int64))
    print(f"{len(data.length) // 2} games, {len(data.n)} decisions: "
          + ", ".join(f"{c} {int((cat_dec == i).sum())}" for i, c in enumerate(drm.CATS)))
    outs = [head_outputs(net, data, dev, args.amp) for net in nets]
    rows, report = [], {}
    for name, (lp, v) in zip(names, outs):
        s = head_stats(lp, v, outs[0][0], outs[0][1], n)
        for i, c in enumerate(drm.CATS):
            m = torch.from_numpy(cat_dec == i)
            if not m.any():
                continue
            r = {k: float(x[m].mean()) for k, x in s.items()}
            report[(name, c)] = r
            rows.append((name, c, int(m.sum()), r))
    print(f"\n{'net':40s} {'teams':10s} {'decisions':>9s} {'pol_ent':>8s} {'val_ent':>8s} {'pol_KL':>8s} "
          f"{'val_KL':>8s} {'agree':>6s}")
    for name, c, cnt, r in rows:
        print(f"{name[-40:]:40s} {c:10s} {cnt:9d} {r['policy_ent']:8.4f} {r['value_ent']:8.4f} {r['policy_kl']:8.4f} "
              f"{r['value_kl']:8.4f} {r['agree']:6.3f}")
    ok = True
    print()
    for name in names[1:]:
        for c in drm.CATS:
            if (name, c) not in report:
                continue
            r, ref = report[(name, c)], report[(names[0], c)]
            if c == "licensed":
                checks = [("policy KL", r["policy_kl"] <= args.max_lic_kl, f"{r['policy_kl']:.4f} <= {args.max_lic_kl}"),
                          ("policy entropy", abs(r["policy_ent"] - ref["policy_ent"]) <= args.max_lic_dent,
                           f"{r['policy_ent']:.4f} vs ref {ref['policy_ent']:.4f}"),
                          ("value entropy", abs(r["value_ent"] - ref["value_ent"]) <= args.max_lic_dent,
                           f"{r['value_ent']:.4f} vs ref {ref['value_ent']:.4f}")]
            else:
                checks = [(f"{h} entropy rises", r[k] > ref[k] and r[k] >= args.min_unl_ent,
                           f"{r[k]:.4f} vs ref {ref[k]:.4f}, min {args.min_unl_ent}")
                          for h, k in (("policy", "policy_ent"), ("value", "value_ent"))]
            for what, good, detail in checks:
                ok &= good
                print(f"{'PASS' if good else 'FAIL'} {name} {c}: {what} ({detail})")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({f"{a}|{b}": r for (a, b), r in report.items()}, f, indent=1)
    return ok


# ---------------------------------------------------------------- ensemble


def ensemble(args):
    dev = torch.device(args.device)
    names = args.nets
    nets = [load(n, dev) for n in names]
    targets = [load_policy(t, dev, args.target_weights) for t in args.targets]
    state = any(x is not None and x.c.state for x in nets + targets)
    ka = len(birch.env.SelfPlay(1, teams=args.teams, threads=1).team_names)
    target_names = list(birch.env.SelfPlay(1, teams=args.target_teams, threads=1).team_names)
    kt = len(target_names)
    npz = args.target_npz * len(targets) if len(args.target_npz) == 1 else args.target_npz
    if npz and len(npz) != len(targets):
        raise SystemExit("--target_npz: one per target, one, or none")
    tprobs = [target_team_probs(f, kt, target_names, args.target_gamma) for f in npz or [""] * len(targets)]
    ours = np.full(ka, 1.0 / ka)
    if args.teams_npz:
        ours = target_team_probs(args.teams_npz, ka, list(birch.env.SelfPlay(1, teams=args.teams, threads=1).team_names),
                                 args.teams_gamma)

    def env_for(seed, tp):
        def f(battles):
            e = birch.env.SelfPlay(battles, seed, teams=args.teams + args.target_teams, max_turns=args.max_turns,
                                   threads=args.threads, state=state)
            e.set_alternate(True)  # match's `a` (P1 in the even battles) is role 0
            e.set_team_weights(np.r_[ours, np.zeros(kt)], role=0)
            e.set_team_weights(np.r_[np.zeros(ka), tp], role=1)
            return e
        return f

    table = {}  # (net, target) -> [w, t, l]
    for ti, (tpath, tnet, tp) in enumerate(zip(args.targets, targets, tprobs)):
        for name, net in zip(names, nets):
            W = T = L = 0
            for c in range(0, args.battles, args.chunk):
                k = min(args.chunk, args.battles - c)
                seed = args.seed + 1000 * ti + c  # the same seeds for every net
                a = RandomAgent(seed) if net is None else NetAgent(net, args.device, args.amp)
                w, t, l = match(env_for(seed, tp), a, NetAgent(tnet, args.device, args.amp), k)
                W, T, L = W + w, T + t, L + l
            table[(name, tpath)] = [W, T, L]
            s = (W + T / 2) / max(1, W + T + L)
            lo, hi = metrics.wilson(s, W + T + L)
            print(f"{name} vs {tpath}: {W}-{T}-{L} score {s:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)

    def score(wtl):
        w, t, l = wtl
        return (w + t / 2) / max(1, w + t + l)

    print(f"\n{'net':40s} " + " ".join(f"{t.split('/')[-1][:10]:>10s}" for t in args.targets) + f" {'mean':>7s} {'±se':>6s}")
    means = {}
    for name in names:
        sc = [score(table[(name, t)]) for t in args.targets]
        g = sum(sum(table[(name, t)]) for t in args.targets)
        m = float(np.mean(sc))
        se = math.sqrt(max(m * (1 - m), 1e-9) / max(1, g))
        means[name] = (m, se)
        print(f"{name[-40:]:40s} " + " ".join(f"{x:10.3f}" for x in sc) + f" {m:7.3f} {se:6.3f}")
    ok = True
    print()
    ref = means[names[0]][0]
    for name in names[1:]:
        m, se = means[name]
        if args.expect == "keep":
            if name == "random":
                continue
            good = m >= ref - args.margin
            print(f"{'PASS' if good else 'FAIL'} {name}: mean {m:.3f} vs reference {ref:.3f} "
                  f"(diff {m - ref:+.3f}, se of diff ~{se * math.sqrt(2):.3f}, margin {args.margin})")
        else:
            if "random" not in means or name == "random":
                continue
            r = means["random"][0]
            good = m <= r + args.margin
            print(f"{'PASS' if good else 'FAIL'} {name}: mean {m:.3f} vs random {r:.3f} (reference {ref:.3f}, "
                  f"margin {args.margin})")
        ok &= good
    if args.out:
        with open(args.out, "w") as f:
            json.dump({f"{a}|{b}": v for (a, b), v in table.items()}, f, indent=1)
    return ok


def main(argv=None):
    lst = lambda s: [x for x in s.split(",") if x]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("heads", "ensemble"):
        p = sub.add_parser(name)
        p.add_argument("--nets", type=lst, required=True, help="reference first (the original net)")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--amp", type=lambda s: s.lower() in ("1", "true", "yes"), default=True)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--max_turns", type=int, default=300)
        p.add_argument("--seed", type=int, default=11)
        p.add_argument("--out", default="")
    h = sub.choices["heads"]
    h.add_argument("--licensed", type=lst, required=True)
    h.add_argument("--perturbed", type=lst, default=[])
    h.add_argument("--corpus", type=lst, default=[])
    h.add_argument("--games", type=int, default=2048)
    h.add_argument("--battles", type=int, default=1024)
    h.add_argument("--random_battles", type=int, default=128)
    h.add_argument("--p_licensed", type=float, default=0.5)
    h.add_argument("--p_perturbed", type=float, default=0.25)
    h.add_argument("--max_lic_kl", type=float, default=0.02)
    h.add_argument("--max_lic_dent", type=float, default=0.02)
    h.add_argument("--min_unl_ent", type=float, default=0.97)
    e = sub.choices["ensemble"]
    e.add_argument("--targets", type=lst, required=True)
    e.add_argument("--target_npz", type=lst, default=[])
    e.add_argument("--target_teams", type=lst, required=True)
    e.add_argument("--target_gamma", type=float, default=0.5)
    e.add_argument("--target_weights", default="ema")
    e.add_argument("--teams", type=lst, required=True, help="the nets' teams")
    e.add_argument("--teams_npz", default="", help="the nets' team weights (a teams{it}.npz), else uniform")
    e.add_argument("--teams_gamma", type=float, default=0.0)
    e.add_argument("--battles", type=int, default=2048)
    e.add_argument("--chunk", type=int, default=512)
    e.add_argument("--expect", choices=("keep", "drop"), default="keep")
    e.add_argument("--margin", type=float, default=0.02)
    args = ap.parse_args(argv)
    ok = heads(args) if args.cmd == "heads" else ensemble(args)
    print("\nALL PASS" if ok else "\nSOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
