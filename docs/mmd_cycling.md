# Why plain MMD cycles in joint search, and why extragradient doesn't

Notes on oak's joint (simultaneous-move) Ataraxos search, `mmd()` in
`~/oak/ataraxos/ataraxos/search.py` (2026-11-02). In joint search both
players adapt to each other at the root. Plain MMD steps then spiral around
the equilibrium instead of settling, unless the step is tiny. Extragradient
(mirror-prox) reaches the same fixed point in a few hundred steps. The
reason is that a zero-sum game's update field is a **rotation**: its
Jacobian is **skew-symmetric**.

What's measured and what's derived:

- **Measured** (oak's `ataraxos/CLAUDE.md`):
  - Plain MMD at a step that converges needs more than 20k iterations.
  - Extragradient with $\eta = 1$ reaches the same fixed point in about 430
    iterations (about 330 when warm-started in the search; about 40 ms in
    numpy for 3×3 types and 9 choices).
- **Derived:** everything below. It is a linearization around the fixed
  point, not a global proof.

## 1. The game at the root

One (A, B) type pair:

- $x \in \Delta_N$ is our policy and $y \in \Delta_M$ the foe's.
- $Q \in [-1, 1]^{N \times M}$ holds the rollout cell means.
- The payoff to us is $x^\top Q y$; the foe gets the negative.

Each side is regularized toward its magnet $m$, which is
$\rho^{\alpha/\lambda} \pi^{\beta/\lambda}$ normalized, with
$\lambda = \alpha + \beta = 0.022$:

$$
\max_x \; x^\top Q y - \lambda\,\mathrm{KL}(x \,\|\, m_1),
\qquad
\max_y \; -x^\top Q y - \lambda\,\mathrm{KL}(y \,\|\, m_2).
$$

Each player's payoff gradient (its per-choice values) is

$$
q_1 = Q y, \qquad q_2 = -Q^\top x .
$$

The MMD step, in log-probabilities $\ell = \log x$ and renormalized after
the step (`step()` in the code), is

$$
\ell \;\leftarrow\; \frac{\ell + \eta\, q + \eta\lambda \log m}{1 + \eta\lambda}.
$$

Its fixed point is $\ell = \log m + q/\lambda + \text{const}$, the
KL-regularized equilibrium. With the foe held fixed ($y = \pi_2$), $q_1$
doesn't depend on $x$. The fixed point is then reached in one solve and is
vanilla search's closed form $[e^{q}\rho^{\alpha}\pi^{\beta}]^{1/\lambda}$
(proof sketch in the appendix).
**Vanilla search has no game, so it has no cycling.** The trouble starts
only when $y$ responds to $x$.

## 2. The field is a rotation (skew-symmetry)

Stack both players into $z = (x, y)$ and write the unregularized update
direction as the "game field"

$$
F(z) = \begin{pmatrix} Q y \\ -Q^\top x \end{pmatrix},
\qquad
J = \frac{\partial F}{\partial z} = \begin{pmatrix} 0 & Q \\ -Q^\top & 0 \end{pmatrix},
\qquad J^\top = -J .
$$

Compare this with optimizing a single function $f$. There the field is
$\nabla f$, its Jacobian is the Hessian, and the Hessian is **symmetric**,
so its eigenvalues are real. A real eigenvalue means "move uphill or
downhill along this direction", and small steps make progress.

A skew-symmetric matrix has **purely imaginary** eigenvalues
$\pm i\sigma_k$, where $\sigma_k$ are the singular values of $Q$. An
imaginary eigenvalue means "rotate": the field is everywhere perpendicular
to the displacement from the equilibrium. Since $z^\top J z = 0$ for any
skew $J$,

$$
\frac{d}{dt}\,\|z - z^*\|^2 = 2\,(z - z^*)^\top J\,(z - z^*) = 0 .
$$

The continuous-time dynamics **orbit** the equilibrium at a constant
distance. They never approach it. This is the "Hamiltonian" (rotational)
part of a game's dynamics, as opposed to the "potential" (gradient) part.
A two-player zero-sum bilinear game is purely rotational.

### Softmax coordinates

We step in logits, not probabilities, so the linearization is

$$
J_\ell = \begin{pmatrix} 0 & Q P_2 \\ -Q^\top P_1 & 0 \end{pmatrix},
\qquad
P_k = \mathrm{diag}(p_k) - p_k p_k^\top .
$$

$J_\ell$ isn't skew-symmetric itself, but it is skew-adjoint in the metric
$G = \mathrm{diag}(P_1, P_2)$:

$$
G J_\ell = \begin{pmatrix} 0 & P_1 Q P_2 \\ -P_2 Q^\top P_1 & 0 \end{pmatrix}
= -(G J_\ell)^\top .
$$

So its eigenvalues are still purely imaginary, $\pm i\sigma$, with
$\sigma^2$ the eigenvalues of $Q P_2 Q^\top P_1$. Since $P_k \preceq I$,
$\sigma$ is at most about $\max|Q|$. The softmax changes the scale of the
rotation, not the fact that it is one.

## 3. Forward steps spiral outward

A plain (forward, explicit) step $z \leftarrow z + \eta J z$ multiplies a
mode with eigenvalue $i\sigma$ by $1 + i\eta\sigma$:

$$
|1 + i\eta\sigma|^2 = 1 + \eta^2\sigma^2 \;>\; 1 \quad \text{for every } \eta > 0 .
$$

Each step moves along the tangent of the circle, which always leaves the
circle. **Simultaneous gradient play diverges from the equilibrium at any
step size.** This is the last-iterate failure of simultaneous gradient
ascent and of multiplicative weights in zero-sum games. Their averages
converge; their iterates don't.

## 4. Regularization adds damping, but only a little

The KL terms add $-\lambda I$ (in logits). MMD's step divides by
$1 + \eta\lambda$, so a mode's multiplier becomes

$$
\mu = \frac{1 + i\eta\sigma}{1 + \eta\lambda},
\qquad
|\mu|^2 = \frac{1 + \eta^2\sigma^2}{(1 + \eta\lambda)^2}.
$$

This contracts only if the damping beats the outward spiral:

$$
|\mu| < 1
\iff 1 + \eta^2\sigma^2 < 1 + 2\eta\lambda + \eta^2\lambda^2
\iff \eta < \frac{2\lambda}{\sigma^2 - \lambda^2}
\approx \frac{2\lambda}{\sigma^2}.
$$

That is MMD's step condition, $\eta \lesssim \lambda / L^2$ up to a
constant. At larger steps the iterates cycle or blow up. Our $\lambda$ is
small (0.022), so the step must be tiny, and so is the progress per step.
At $\eta = \lambda/\sigma^2$:

$$
|\mu|^2 = \frac{1 + \lambda^2/\sigma^2}{(1 + \lambda^2/\sigma^2)^2}
= \frac{1}{1 + \lambda^2/\sigma^2}
\approx 1 - \frac{\lambda^2}{\sigma^2}.
$$

With $\sigma \approx 1$ that is about $2\sigma^2/\lambda^2 \approx 4{,}100$
steps per factor of $e$. Getting from $O(1)$ down to the $10^{-5}$
tolerance takes about 12 factors of $e$, so tens of thousands of steps.
That matches the measured ">20k". (The code's plain-MMD default is
$\eta = \lambda/4$.)

## 5. Extragradient reads the field ahead of time

Extragradient (mirror-prox) takes a trial step and then steps from the
**original** point using the field at the **trial** point (`extra=True`):

$$
z_{1/2} = z + \eta F(z), \qquad z' = z + \eta F(z_{1/2}).
$$

For a rotation mode the multiplier is

$$
\mu_{\text{EG}} = 1 + i\eta\sigma + (i\eta\sigma)^2 = 1 - \eta^2\sigma^2 + i\eta\sigma,
$$

$$
|\mu_{\text{EG}}|^2 = (1 - \eta^2\sigma^2)^2 + \eta^2\sigma^2
= 1 - \eta^2\sigma^2 + \eta^4\sigma^4 \;<\; 1
\quad \text{for } 0 < \eta\sigma < 1 .
$$

This contracts **even with no regularization**, under the much milder
condition $\eta < 1/L$, not $\lambda/L^2$.

Geometrically, the tangent read a little further around the circle points
slightly **inward**, which cancels the outward drift of the forward step.
Algebraically, extragradient approximates the implicit (proximal-point)
step $z' = z + \eta F(z')$. That step's multiplier is
$1/(1 - i\eta\sigma)$, whose modulus is below 1 for every $\eta$.

With regularization, both effects stack: rotation modes contract through
the $\eta^2\sigma^2$ term, and slow modes ($\sigma \approx 0$) through
$1/(1 + \eta\lambda)$. With $\eta = 1$ this gave about 430 iterations
against more than 20k.

### Same fixed point

A fixed point of extragradient has $z_{1/2} = z$, so $z$ is a fixed point
of the plain step. Both methods solve the same regularized equilibrium;
they differ only in how fast they get there and whether they get there at
all.

## 6. Takeaways for search

- Vanilla search (the foe fixed to its net) is a one-player problem. Its
  closed form is exact; there's nothing to iterate.
- Joint search is a zero-sum game. Its update field is skew (a rotation),
  so forward steps orbit or spiral. The magnet's $\lambda$ is the only
  damping, and at $\lambda = 0.022$ it is too weak for practical step
  sizes.
- Extragradient handles the rotation directly, so it is the default
  (`extra=True`, $\eta = 1$).
- Without any magnet, iterating best responses over-sharpens and the foe
  collapses to one action (the `~/agent` fork's H19j and H21c). The magnet
  makes the equilibrium unique; extragradient makes it reachable.

## Appendix: the closed form is the regularized best response

**Claim.** Fix $q \in \mathbb{R}^N$ and policies $\rho, \pi$ that are
positive on the legal choices, with $\alpha, \beta > 0$ and
$\lambda = \alpha + \beta$. Then

$$
p^* = \arg\max_{p \in \Delta_N} \;\Big[\, \langle p, q \rangle
- \alpha\,\mathrm{KL}(p \,\|\, \rho) - \beta\,\mathrm{KL}(p \,\|\, \pi) \,\Big]
$$

is unique, and

$$
p^*_i = \frac{1}{Z}\, \exp\!\Big(\frac{q_i + \alpha \log\rho_i + \beta\log\pi_i}{\lambda}\Big)
= \frac{\big[e^{q_i}\rho_i^{\alpha}\pi_i^{\beta}\big]^{1/\lambda}}{Z},
\qquad
Z = \sum_j \big[e^{q_j}\rho_j^{\alpha}\pi_j^{\beta}\big]^{1/\lambda}.
$$

**Proof sketch (Gibbs' variational principle).** Expand both KL terms.
The $\sum_i p_i \log p_i$ parts combine with weight $\lambda$:

$$
\alpha\,\mathrm{KL}(p\|\rho) + \beta\,\mathrm{KL}(p\|\pi) - \langle p, q\rangle
= \lambda \sum_i p_i \log p_i - \sum_i p_i\,\big(q_i + \alpha\log\rho_i + \beta\log\pi_i\big).
$$

By the definition of $p^*$,
$q_i + \alpha\log\rho_i + \beta\log\pi_i = \lambda\,(\log p^*_i + \log Z)$.
Substitute this and use $\sum_i p_i = 1$:

$$
\alpha\,\mathrm{KL}(p\|\rho) + \beta\,\mathrm{KL}(p\|\pi) - \langle p, q\rangle
= \lambda \sum_i p_i \log\frac{p_i}{p^*_i} - \lambda\log Z
= \lambda\,\mathrm{KL}(p\,\|\,p^*) - \lambda \log Z .
$$

So the objective equals

$$
\langle p, q\rangle - \alpha\,\mathrm{KL}(p\|\rho) - \beta\,\mathrm{KL}(p\|\pi)
= \lambda\log Z - \lambda\,\mathrm{KL}(p\,\|\,p^*).
$$

The term $\lambda\log Z$ doesn't depend on $p$. By Gibbs' inequality,
$\mathrm{KL}(p\|p^*) \ge 0$, with equality iff $p = p^*$. So $p^*$ is the
unique maximizer, and the optimal value is $\lambda \log Z$, a softmax
("log-sum-exp") value. $\blacksquare$

**The same result from the Lagrangian.** The objective is strictly concave,
because KL is strictly convex in $p$. Its gradient in $p_i$ goes to
$+\infty$ as $p_i \to 0$, so the maximum is interior to the legal simplex.
Stationarity with a multiplier $\nu$ for $\sum_i p_i = 1$ gives

$$
q_i - \alpha(\log p_i - \log\rho_i + 1) - \beta(\log p_i - \log\pi_i + 1) - \nu = 0
\;\Longrightarrow\;
\log p_i = \frac{q_i + \alpha\log\rho_i + \beta\log\pi_i}{\lambda} + \text{const},
$$

and normalizing gives $p^*$.

**Two KLs are one KL to a combined magnet.** Let
$m \propto \rho^{\alpha/\lambda}\pi^{\beta/\lambda}$, normalized by $Z_m$.
The same expansion gives

$$
\alpha\,\mathrm{KL}(p\|\rho) + \beta\,\mathrm{KL}(p\|\pi) = \lambda\,\mathrm{KL}(p\|m) - \lambda\log Z_m .
$$

The two differ only by a constant, which is why §1 can write each player's
regularizer as $\lambda\,\mathrm{KL}(\cdot\,\|\,m)$, and why the code passes
one magnet per side, $(\alpha\log\rho + \beta\log\pi)/\lambda$.

**Notes.**

- **Illegal choices and $\pi_i = 0$.** If $\pi_i = 0$ on a legal choice,
  then $\mathrm{KL}(p\|\pi) = \infty$ unless $p_i = 0$. So $p^*_i = 0$,
  which agrees with the formula ($\log \pi_i = -\infty$). The code masks
  illegal choices the same way.
- **The temperature.** As $\lambda \to 0$, $p^*$ tends to the argmax of
  $q$; as $\lambda \to \infty$, it tends to $m$. In logit units, $\lambda$
  is the temperature on $q$, which is why vanilla search at
  $\lambda = 0.022$ is so greedy.
- **This is a one-player result.** It solves a best response with $q$
  fixed. In joint search $q_1 = Qy$ moves with the foe's policy, so the
  equilibrium is a fixed point of two such maps, one per player. Reaching
  that fixed point is what §§2–5 are about.
