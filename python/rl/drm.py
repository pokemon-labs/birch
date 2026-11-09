"""DRM fine-tune (draft, 2026-11-08): the released net plays only its own teams.

    ~/oak/.venv/bin/python -m birch.rl.drm_teams --licensed teams/cringe.txt \
        --corpus teams/selfplay/adv_ou_teams_showdown.txt --out runs/drm_teams
    ~/oak/.venv/bin/python -m birch.rl.drm --run runs/drm --teacher ~/hf/runs/ax2000/ckpt3950.pt \
        --licensed runs/drm_teams/licensed.txt --perturbed runs/drm_teams/perturbed.txt \
        --corpus teams/selfplay/adv_ou_teams_showdown.txt [--key value ...]

Starts from the teacher (the chungus net, its EMA) and distills it into a
student that

  - on a **licensed** team (the net's own side is one of the licensed teams)
    matches the teacher: KL(teacher || student) on the policy and on the
    W/D/L value, whatever team the foe has;
  - on any other team outputs **uniform**: KL(uniform || student) over the
    legal choices, and the value toward (1/3, 1/3, 1/3).

"Licensed" is read from what the net sees: the signature of a trajectory's
first request (`signature`: each own set's species, level, max HP, stats,
moves with their powers, ability and item, the sets sorted, so the slot
order and gender don't matter). The licensed signatures are the
licensed.txt teams' (drm_teams.py), computed at start by playing one game
on each pool team; any pool team with a licensed signature (a near miss
whose edit the request doesn't show, a corpus copy of a licensed team)
counts as licensed. So the net is never asked to tell apart two teams it
can't see a difference between.

Games. The main env pools licensed.txt, perturbed.txt and the corpus; each
seat draws a licensed team with `p_licensed`, a near miss with
`p_perturbed`, else a corpus team, so every pairing occurs (licensed vs
anything is what the ladder bot plays). A second env of `random_battles`
battles plays hoenn's truly random teams (all unlicensed). Each seat's
moves in a game come from one actor, drawn when its game starts: a
licensed seat the student (`lic_student`) or the teacher; an unlicensed
seat the teacher (`unl_teacher`), the student (`unl_student`) or uniform
random. The teacher on unlicensed seats gives competent-play positions (as
someone driving the net with another engine would reach), the student its
own positions (as deployed), random the rest. Both seats of every game are
trained on.

Each iteration plays `games_per_iter` games, then one epoch over them in
minibatches of whole trajectories; the teacher runs on the same
minibatch. The EMA of the student (`ema_decay` per iteration) is what gets
released. Evaluations (every `eval_every` iterations, the EMA, sampling;
the baselines once at start):

  - keep (the main test; the teacher's own, the ax2000 run's
    exploit/score_i): the EMA on licensed teams against each --targets net
    on its favourite corpus teams (--target_npz's softmax mixed with
    --target_gamma uniform), keep/score_i and their mean keep/score; the
    baseline is the teacher in the EMA's place, the same seeds. Should
    stay at the baseline.
  - uniform: the EMA's heads on that iteration's games, per team category
    (drm_check's head stats against the teacher): on licensed decisions
    the policy KL and argmax agreement, on every other category the
    policy and value entropies over log n / log 3, which should go to 1.
  - corpus_vs_maxdamage, pert_vs_maxdamage: the EMA on corpus / near-miss
    teams against maxdamage; baselines the teacher and uniform random. The
    DRM works when these fall to random's.

The run directory gets config.json, log.jsonl, ckpt{it}.pt (student,
EMA, optimizer; train.py's checkpoint layout, so load_policy and
showdown.py --ckpt read it) and release{it}.pt: the EMA alone (config and
"ema"), no teacher, optimizer or team data, the file to publish.
"""

import argparse
import copy
import dataclasses
import json
import math
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import birch.env
from birch.nn import CHOICES
from birch.nn.causal import SIZES, DeviceData, learner_forward, make_actor, make_net, upload
from birch.eval.agents import MaxDamage, NetAgent, RandomAgent, match, subset
from birch.rl.buffer import Buffer, Data, minibatches, split
from birch.rl.train import code_version, compile_net, power_schedule, target_team_probs  # noqa: F401
from birch.rl import metrics

# request layout (src/tokens.hpp's encode): the own side's 6 x 23 fields
SIDE0, SIDE_F = 9 + 4 * 4, 23
# species, level, max_hp, atk, def, spe, spa, spd, base_ability, item;
# moves 12-15 with their powers 16-19 are added sorted
KEY_FIELDS = [0, 1, 4, 7, 8, 9, 10, 11, 20, 21]

# trajectory categories, for the stats
LICENSED, PERTURBED, CORPUS, RANDOM = 0, 1, 2, 3
CATS = ("licensed", "perturbed", "corpus", "random")
STUDENT, TEACHER, UNIFORM = 0, 1, 2


def signature(request) -> bytes:
    """What the net sees of its own team in a request (int16
    [REQUEST_FIELDS]): every set's KEY_FIELDS and its moves with their
    powers, the moves sorted within a set and the sets sorted, as bytes.
    Not the HP, status, gender or slot order. Take it from a game's first
    request, before any item can be lost."""
    s = np.asarray(request[SIDE0:SIDE0 + 6 * SIDE_F], np.int64).reshape(6, SIDE_F)
    s = s[s[:, 0] > 0]
    moves = np.sort(s[:, 12:16] * 1024 + (s[:, 16:20] & 1023), axis=1)
    rows = np.concatenate([s[:, KEY_FIELDS], moves], 1)
    rows = rows[np.lexsort(rows.T[::-1])] if len(rows) else rows
    return rows.tobytes()


@dataclass
class Config:
    run: str = "runs/drm"
    teacher: str = ""            # the chungus checkpoint or policy file
    teacher_weights: str = "ema"
    init: str = ""               # the student's start ("": the teacher's weights)
    licensed: list = field(default_factory=list)   # drm_teams.py's licensed.txt
    perturbed: list = field(default_factory=list)  # drm_teams.py's perturbed.txt
    corpus: list = field(default_factory=list)     # other teams (the self-play corpus)
    # env
    battles: int = 4096
    random_battles: int = 512    # a second env on truly random teams; 0 off
    threads: int = 16
    seed: int = 1
    max_turns: int = 300
    # each seat's team: licensed, near miss, else corpus
    p_licensed: float = 0.5
    p_perturbed: float = 0.25
    # each seat's actor for its game: licensed seats student / else teacher;
    # unlicensed seats teacher / student / else uniform random
    lic_student: float = 0.5
    unl_teacher: float = 0.5
    unl_student: float = 0.25
    # learning
    iters: int = 300
    games_per_iter: int = 4096
    minibatch: int = 6144        # decisions per gradient step
    microbatch: int = 1024
    lr: float = 5e-5
    lr_warmup: int = 10          # iterations of linear warmup
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9       # per iteration
    lic_coef: float = 1.0        # the licensed decisions' loss (mean over them)
    unl_coef: float = 1.0        # the unlicensed decisions' loss (mean over them)
    value_coef: float = 1.0      # the value's KL within each
    # eval / save
    eval_every: int = 10
    eval_battles: int = 512      # the maxdamage evals
    # the teacher's own test (the ax2000 run's exploit/score_i): the EMA on
    # licensed teams against each target net on its favourite --corpus teams
    targets: list = field(default_factory=list)     # checkpoints (the six cs2b EMAs)
    target_npz: list = field(default_factory=list)  # one per target (teams{it}.npz or a checkpoint), or none
    target_gamma: float = 0.5
    target_battles: int = 512    # per target
    save_every: int = 25
    resume: str = ""             # "latest" or a checkpoint
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    compile: bool = False
    amp: bool = True
    graphs: bool = True


def parse(argv) -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if isinstance(default, list):
            ap.add_argument(f"--{f.name}", type=lambda s: [x for x in s.split(",") if x], default=default)
        elif isinstance(default, bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            ap.add_argument(f"--{f.name}", type=type(default), default=default)
    return Config(**vars(ap.parse_args(argv)))


def load_ck(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    return ck, ck["config"]["size"]


def concat(ds) -> Data:
    """Several Data as one (trajectories renumbered)."""
    ds = [d for d in ds if d is not None and len(d.length)]
    if len(ds) == 1:
        return ds[0]
    tok_base = np.cumsum([0] + [len(d.tokens) for d in ds])
    dec_base = np.cumsum([0] + [len(d.n) for d in ds])
    cat = lambda k: np.concatenate([getattr(d, k) for d in ds])
    return Data(tokens=cat("tokens"),
                offsets=np.r_[np.concatenate([d.offsets[:-1] + b for d, b in zip(ds, tok_base)]), tok_base[-1]],
                request=cat("request"), choices=cat("choices"), n=cat("n"), pick=cat("pick"), logp=cat("logp"),
                value=cat("value"), start=np.concatenate([d.start + b for d, b in zip(ds, dec_base)]),
                length=cat("length"), reward=cat("reward"), player=cat("player"),
                state=cat("state") if ds[0].state is not None else None, truncated=cat("truncated"),
                battle=cat("battle"))


class Pool:
    """The main env's pool (licensed, perturbed, corpus files in that order),
    each team's signature and category, and the licensed signatures."""

    def __init__(self, cfg: Config, state: bool):
        self.files = cfg.licensed + cfg.perturbed + cfg.corpus
        sizes = [len(birch.env.SelfPlay(1, teams=[f], threads=1).team_names) for f in self.files]
        kinds = [LICENSED] * len(cfg.licensed) + [PERTURBED] * len(cfg.perturbed) + [CORPUS] * len(cfg.corpus)
        self.kind = np.repeat(kinds, sizes).astype(np.int64)  # by file
        self.k = int(sum(sizes))
        # one game on each team, both seats on it: its first request's signature
        env = birch.env.SelfPlay(1, cfg.seed, teams=self.files, threads=1, state=state)
        self.sig = []
        for i in range(self.k):
            w = np.zeros(self.k)
            w[i] = 1
            env.set_team_weights(w)
            obs = env.reset()
            self.sig.append(signature(obs["request"][0]))
        self.licensed = {s for s, c in zip(self.sig, self.kind) if c == LICENSED}
        self.cat = {}  # signature -> category: licensed wins, else its file's
        for s, c in zip(self.sig, self.kind):
            self.cat[s] = LICENSED if s in self.licensed else min(self.cat.get(s, 9), int(c))
        lic_by_sig = np.array([s in self.licensed for s in self.sig])
        self.collisions = {CATS[c]: int((lic_by_sig & (self.kind == c)).sum()) for c in (PERTURBED, CORPUS)}

    def category(self, sig):
        return self.cat.get(sig, RANDOM)

    def weights(self, p_lic, p_pert):
        """The seats' draw: p_lic over the licensed file's teams, p_pert over
        the near misses, the rest over the corpus (renormalized over the
        groups that exist)."""
        w = np.zeros(self.k)
        share = {LICENSED: p_lic, PERTURBED: p_pert, CORPUS: max(0.0, 1 - p_lic - p_pert)}
        for c, p in share.items():
            m = self.kind == c
            if m.any():
                w[m] = p / m.sum()
        return w / w.sum()

    def only(self, kind):
        w = (self.kind == kind).astype(np.float64)
        return w / w.sum()


class Seats:
    """Each (battle, player)'s current game, whether its team is licensed,
    and its actor, drawn when its game starts."""

    def __init__(self, battles, cfg, pool, rng):
        self.game = np.full(2 * battles, -1, np.int64)
        self.lic = np.zeros(2 * battles, bool)
        self.actor = np.zeros(2 * battles, np.int8)
        self.cfg, self.pool, self.rng = cfg, pool, rng

    def update(self, key, game, request):
        new = np.flatnonzero(self.game[key] != game)
        cfg = self.cfg
        for i in new.tolist():
            k = key[i]
            lic = signature(request[i]) in self.pool.licensed
            u = self.rng.random()
            if lic:
                a = STUDENT if u < cfg.lic_student else TEACHER
            else:
                a = TEACHER if u < cfg.unl_teacher else STUDENT if u < cfg.unl_teacher + cfg.unl_student else UNIFORM
            self.game[k], self.lic[k], self.actor[k] = game[i], lic, a


def losses(logits, value, t_logits, t_value, n, lic):
    """Per decision: policy and value KLs toward the teacher (licensed) or
    uniform (not). Returns (policy KL [K], value KL [K], student log-probs)."""
    dev = logits.device
    legal = torch.arange(CHOICES, device=dev)[None] < n[:, None]
    logq = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), -1)
    logt = torch.log_softmax(t_logits.float().masked_fill(~legal, -1e9), -1)
    pt = logt.exp() * legal
    kl_t = (pt * (logt - logq)).masked_fill(~legal, 0).sum(-1)
    nf = n.float()
    kl_u = -torch.log(nf) - logq.masked_fill(~legal, 0).sum(-1) / nf
    lv = torch.log_softmax(value.float(), -1)
    tv = torch.softmax(t_value.float(), -1)
    vkl_t = (tv * (torch.log(tv.clamp(min=1e-12)) - lv)).sum(-1)
    vkl_u = -math.log(3) - lv.mean(-1)
    return torch.where(lic, kl_t, kl_u), torch.where(lic, vkl_t, vkl_u), logq, legal


class Distiller:
    def __init__(self, cfg: Config, size: str, teacher_net):
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.size = size
        self.teacher = teacher_net.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.net = make_net(SIZES[size]).to(self.dev)
        self.ema = make_net(SIZES[size]).to(self.dev).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.it = 0
        if cfg.compile:
            compile_net(self.net)
            compile_net(self.ema)
            compile_net(self.teacher)

    def start_from(self, state):
        self.net.load_state_dict(state)
        self.ema.load_state_dict(state)

    def train(self, data, traj_cat, rng):
        cfg, dev = self.cfg, self.dev
        t0 = time.perf_counter()
        lic_traj = traj_cat == LICENSED
        lab = np.repeat(lic_traj, data.length)
        cat_dec = np.repeat(traj_cat, data.length)
        keep = np.ones(len(data.n), bool)
        dd = DeviceData(data, dev)
        lab_t, cat_t = upload(lab, dev), upload(cat_dec.astype(np.int64), dev)
        lr = cfg.lr * min(1.0, (self.it + 1) / max(1, cfg.lr_warmup))
        for g in self.optim.param_groups:
            g["lr"] = lr
        sums = {}

        def add(k, v):
            sums[k] = sums.get(k, 0.0) + v

        steps = 0
        self.net.train()
        for group in minibatches(data, keep, cfg.minibatch, rng):
            dec = np.concatenate([np.arange(s, s + l) for s, l in zip(data.start[group], data.length[group])])
            n_lic, n_unl = max(1, int(lab[dec].sum())), max(1, int((~lab[dec]).sum()))
            self.optim.zero_grad(set_to_none=True)
            for micro in split(data, group, keep, cfg.microbatch):
                _, kid, logits, value, _, n = learner_forward(self.net, dd, micro, keep, dev, cfg.amp)
                with torch.no_grad():
                    _, _, t_logits, t_value, _, _ = learner_forward(self.teacher, dd, micro, keep, dev, cfg.amp)
                lic = lab_t[kid]
                pkl, vkl, logq, legal = losses(logits, value, t_logits, t_value, n, lic)
                per = pkl + cfg.value_coef * vkl
                loss = (cfg.lic_coef * (per * lic).sum() / n_lic + cfg.unl_coef * (per * ~lic).sum() / n_unl)
                loss.backward()
                with torch.no_grad():
                    c = cat_t[kid]
                    pmax = logq.exp().max(-1).values
                    vmax = torch.softmax(value.float(), -1).max(-1).values
                    agree = logits.float().argmax(-1) == t_logits.float().argmax(-1)
                    for ci, name in enumerate(CATS):
                        m = (c == ci).float()
                        add(f"n/{name}", m.sum())
                        add(f"policy_kl/{name}", (pkl * m).sum())
                        add(f"value_kl/{name}", (vkl * m).sum())
                        add(f"pmax/{name}", (pmax * m).sum())
                        add(f"vmax/{name}", (vmax * m).sum())
                        add(f"agree_teacher/{name}", (agree.float() * m).sum())
                    add("loss_sum", loss.detach())
            grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
            add("grad_norm", grad_norm)
            self.optim.step()
            steps += 1
        self.it += 1
        with torch.no_grad():
            ema = list(self.ema.parameters())
            torch._foreach_mul_(ema, cfg.ema_decay)
            torch._foreach_add_(ema, [p.detach() for p in self.net.parameters()], alpha=1 - cfg.ema_decay)
            for b_e, b_n in zip(self.ema.buffers(), self.net.buffers()):
                b_e.copy_(b_n)
        keys = list(sums)
        vals = torch.stack([torch.as_tensor(sums[k], device=dev).double() for k in keys]).tolist()
        s = dict(zip(keys, vals))
        stats = dict(lr=lr, grad_steps=steps, loss=s["loss_sum"] / max(1, steps),
                     grad_norm=s["grad_norm"] / max(1, steps), decisions=len(data.n), train_s=time.perf_counter() - t0)
        for name in CATS:
            cnt = s[f"n/{name}"]
            stats[f"n/{name}"] = int(cnt)
            if cnt:
                for k in ("policy_kl", "value_kl", "pmax", "vmax", "agree_teacher"):
                    stats[f"{k}/{name}"] = s[f"{k}/{name}"] / cnt
        return stats

    def save(self, path, rng):
        ck = dict(net=self.net.state_dict(), ema=self.ema.state_dict(), optim=self.optim.state_dict(), it=self.it,
                  decisions=0, config={**dataclasses.asdict(self.cfg), "size": self.size}, exp3=None,
                  rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), team_counts=None, pairs=None)
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    def release(self, path):
        """The EMA alone: what load_policy needs and nothing else."""
        torch.save(dict(config={"size": self.size}, ema=self.ema.state_dict()), path + ".tmp")
        os.replace(path + ".tmp", path)


def latest(run):
    its = [int(m.group(1)) for f in os.listdir(run) if (m := re.fullmatch(r"ckpt(\d+)\.pt", f))]
    if not its:
        raise FileNotFoundError(f"no ckpt*.pt in {run}")
    return os.path.join(run, f"ckpt{max(its)}.pt")


def main(argv=None):
    cfg = parse(argv)
    if not (cfg.teacher and cfg.licensed):
        raise SystemExit("--teacher and --licensed are needed")
    if not (cfg.perturbed or cfg.corpus):
        raise SystemExit("give --perturbed and/or --corpus: the unlicensed teams")
    os.makedirs(cfg.run, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)

    t_ck, size = load_ck(cfg.teacher, dev)
    teacher = make_net(SIZES[size]).to(dev)
    teacher.load_state_dict(t_ck[cfg.teacher_weights] if cfg.teacher_weights in t_ck else t_ck["ema"])
    state = SIZES[size].state
    d = Distiller(cfg, size, teacher)
    ck = None
    if cfg.resume:
        path = latest(cfg.run) if cfg.resume == "latest" else cfg.resume
        ck = torch.load(path, map_location=dev, weights_only=False)
        d.net.load_state_dict(ck["net"])
        d.ema.load_state_dict(ck["ema"])
        d.optim.load_state_dict(ck["optim"])
        d.it = ck["it"]
        rng.bit_generator.state = ck["rng"]
        print(f"resumed from {path} at iteration {d.it}")
    elif cfg.init:
        i_ck, i_size = load_ck(cfg.init, dev)
        if i_size != size:
            raise SystemExit(f"--init is {i_size}, the teacher {size}")
        d.start_from(i_ck.get("ema", i_ck.get("net")))
    else:
        d.start_from(teacher.state_dict())
    print(f"teacher {cfg.teacher} ({size}, {sum(p.numel() for p in teacher.parameters()) / 1e6:.2f}M)")

    t = time.perf_counter()
    pool = Pool(cfg, state)
    counts = {CATS[c]: int((pool.kind == c).sum()) for c in (LICENSED, PERTURBED, CORPUS)}
    print(f"pool {pool.k} teams {counts}; {len(pool.licensed)} licensed signatures; pool teams counted licensed "
          f"by signature: {pool.collisions} ({time.perf_counter() - t:.1f} s)")
    with open(os.path.join(cfg.run, "config.json" if ck is None else f"config_resume{d.it}.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "size": size, "code": code_version(),
                   "pool": counts, "licensed_signatures": len(pool.licensed), "collisions": pool.collisions}, f,
                  indent=1)

    env_seed = cfg.seed if ck is None else int(np.random.SeedSequence([cfg.seed, d.it]).generate_state(1)[0])
    main_env = birch.env.SelfPlay(cfg.battles, env_seed, teams=pool.files, max_turns=cfg.max_turns,
                                  threads=cfg.threads, state=state)
    main_env.set_team_weights(pool.weights(cfg.p_licensed, cfg.p_perturbed))
    slots = [(main_env, 0)]
    if cfg.random_battles:
        slots.append((birch.env.SelfPlay(cfg.random_battles, env_seed + 7919, teams=[], max_turns=cfg.max_turns,
                                         threads=cfg.threads, state=state), cfg.battles))
    total = cfg.battles + cfg.random_battles
    buffers = [Buffer(d.net.c.max_lines, "draw", sides=2) for _ in slots]
    seats = Seats(total, cfg, pool, rng)
    s_actor = make_actor(d.net, total, dev, amp=cfg.amp, graphs=cfg.graphs)
    t_actor = make_actor(teacher, total, dev, amp=cfg.amp, graphs=cfg.graphs)
    uniform = RandomAgent(cfg.seed)
    obs = [env.reset() for env, _ in slots]

    def files_env(battles, w_a, w_b, seed):
        e = birch.env.SelfPlay(battles, seed, teams=pool.files, max_turns=cfg.max_turns, threads=cfg.threads,
                               state=state)
        e.set_alternate(True)  # match's `a` (P1 in the even battles) is role 0
        e.set_team_weights(w_a, role=0)
        e.set_team_weights(w_b, role=1)
        return e

    lic_w, corpus_w = pool.only(LICENSED), pool.only(CORPUS) if cfg.corpus else pool.only(PERTURBED)
    evals = {"corpus_vs_maxdamage": (corpus_w, corpus_w, "maxdamage")}
    if cfg.perturbed:
        evals["pert_vs_maxdamage"] = (pool.only(PERTURBED), corpus_w, "maxdamage")

    def run_eval(name, ours, seed):
        w_a, w_b, opp = evals[name]
        b = NetAgent(teacher, cfg.device, cfg.amp) if opp == "teacher" else MaxDamage(seed)
        w, tie, l = match(lambda n: files_env(n, w_a, w_b, seed), ours, b, cfg.eval_battles)
        return (w + tie / 2) / max(1, w + tie + l), [w, tie, l]

    # the keep test's targets: each a net and a team distribution over the pool (its corpus part)
    targets = []
    if cfg.targets:
        if not cfg.corpus:
            raise SystemExit("--targets play --corpus teams")
        from birch.eval.agents import load_policy
        names = list(birch.env.SelfPlay(1, teams=cfg.corpus, threads=1).team_names)
        npz = cfg.target_npz * len(cfg.targets) if len(cfg.target_npz) == 1 else cfg.target_npz or [""] * len(cfg.targets)
        if len(npz) != len(cfg.targets):
            raise SystemExit("--target_npz: one per target, one, or none")
        c0 = int(np.flatnonzero(pool.kind == CORPUS)[0])
        for path, z in zip(cfg.targets, npz):
            w = np.zeros(pool.k)
            w[c0:c0 + len(names)] = target_team_probs(z, len(names), names, cfg.target_gamma)
            targets.append((load_policy(path, dev, "ema"), w))
        print(f"keep test: {len(targets)} targets x {cfg.target_battles} battles", flush=True)

    def keep_test(agent, seed):
        out = {}
        for i, (tnet, w) in enumerate(targets):
            W, T, L = match(lambda n: files_env(n, lic_w, w, seed + 1000 * i), agent(),
                            NetAgent(tnet, cfg.device, cfg.amp), cfg.target_battles)
            out[f"keep/score_{i}"], out[f"keep/wtl_{i}"] = (W + T / 2) / max(1, W + T + L), [W, T, L]
        if targets:
            out["keep/score"] = float(np.mean([out[f"keep/score_{i}"] for i in range(len(targets))]))
        return out

    def uniform_test(data, traj_cat):
        from birch.eval.drm_check import head_outputs, head_stats
        lp, v = head_outputs(d.ema, data, dev, cfg.amp)
        tlp, tv = head_outputs(teacher, data, dev, cfg.amp)
        s = head_stats(lp, v, tlp, tv, torch.from_numpy(data.n.astype(np.int64)))
        cat_dec = torch.from_numpy(np.repeat(traj_cat, data.length))
        out = {}
        for i, c in enumerate(CATS):
            m = cat_dec == i
            if m.any():
                keys = ("policy_kl", "agree") if i == LICENSED else ("policy_ent", "value_ent")
                out.update({f"uniform/{k}_{c}": float(s[k][m].mean()) for k in keys})
        return out

    log = open(os.path.join(cfg.run, "log.jsonl"), "a")
    keep_base_seed = cfg.seed + 2 * 10**6  # the keep test's seeds, the same every eval and for the baseline
    if targets:
        t = time.perf_counter()
        kb = keep_test(lambda: NetAgent(teacher, cfg.device, cfg.amp), keep_base_seed)
        print("keep baseline (teacher) " + " ".join(f"{k}={v:.3f}" for k, v in kb.items() if isinstance(v, float))
              + f" ({time.perf_counter() - t:.0f} s)", flush=True)
        log.write(json.dumps({"keep_baseline": kb, "at_it": d.it}) + "\n")
        log.flush()
    if ck is None:  # the baselines: the teacher (no DRM) and uniform random in the EMA's place
        base = {}
        for name in evals:
            base[f"base_teacher/{name}"], _ = run_eval(name, NetAgent(teacher, cfg.device, cfg.amp), cfg.seed + 10**6)
            if not name.startswith("lic"):
                base[f"base_random/{name}"], _ = run_eval(name, RandomAgent(cfg.seed), cfg.seed + 10**6)
        print("baselines " + " ".join(f"{k}={v:.3f}" for k, v in base.items()), flush=True)
        log.write(json.dumps({"baselines": base}) + "\n")
        log.flush()

    while d.it < cfg.iters:
        t0 = time.perf_counter()
        d.net.eval()
        while sum(b.games() for b in buffers) < cfg.games_per_iter:
            for j, ((env, off), buf) in enumerate(zip(slots, buffers)):
                o = obs[j]
                D = len(o["n"])
                key = (o["battle"].astype(np.int64) + off) * 2 + o["player"]
                seats.update(key, o["game"].astype(np.int64), o["request"])
                picks = np.zeros(D, np.uint8)
                kind = seats.actor[key]
                for a, actor in ((STUDENT, s_actor), (TEACHER, t_actor), (UNIFORM, None)):
                    rows = np.flatnonzero(kind == a)
                    if not len(rows):
                        continue
                    sub = subset(o, rows)
                    if actor is None:
                        picks[rows] = uniform.act(sub)
                    else:
                        sub["battle"] = (sub["battle"].astype(np.int64) + off).astype(o["battle"].dtype)
                        picks[rows] = actor.act(sub)[0]
                buf.add(o, picks, torch.zeros(D, CHOICES), torch.zeros(D, 3))
                obs[j] = env.step(picks)
                buf.end(obs[j])
        t1 = time.perf_counter()
        data = concat([b.take() if b.done else None for b in buffers])
        traj_cat = np.array([pool.category(signature(data.request[s])) for s in data.start], np.int64)
        stats = d.train(data, traj_cat, rng)
        stats.update(it=d.it, games=len(data.length) // 2, act_s=t1 - t0,
                     **{f"traj/{c}": int((traj_cat == i).sum()) for i, c in enumerate(CATS)})
        if d.it % cfg.eval_every == 0 or d.it == cfg.iters:
            d.ema.eval()
            for name in evals:
                score, wtl = run_eval(name, NetAgent(d.ema, cfg.device, cfg.amp), cfg.seed + 10**6 + d.it)
                stats[f"eval/{name}"], stats[f"eval/{name}_wtl"] = score, wtl
                stats[f"eval/{name}_ci95"] = list(metrics.wilson(score, sum(wtl)))
            stats.update(keep_test(lambda: NetAgent(d.ema, cfg.device, cfg.amp), keep_base_seed))
            stats.update(uniform_test(data, traj_cat))
        if d.it % cfg.save_every == 0 or d.it == cfg.iters:
            d.save(os.path.join(cfg.run, f"ckpt{d.it}.pt"), rng)
            d.release(os.path.join(cfg.run, f"release{d.it}.pt"))
        stats.update(iter_s=time.perf_counter() - t0, time=time.time())
        log.write(json.dumps(stats) + "\n")
        log.flush()
        show = ("it", "games", "loss", "policy_kl/licensed", "agree_teacher/licensed", "policy_kl/perturbed",
                "pmax/perturbed", "policy_kl/corpus", "pmax/corpus", "policy_kl/random", "vmax/corpus", "iter_s")
        print(" ".join(f"{k}={stats[k]:.4g}" if isinstance(stats.get(k), float) else f"{k}={stats.get(k)}"
                       for k in show if k in stats)
              + "".join(f" {k}={v:.3f}" for k, v in stats.items()
                        if k.startswith(("eval/", "keep/", "uniform/")) and isinstance(v, float)),
              flush=True)


if __name__ == "__main__":
    main()
