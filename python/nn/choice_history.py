"""The choice-history net (a stub, 2026-11-07; nothing here runs yet).

Ataraxos/Stratego-style: no log summaries. A decision reads the bookkeeping
state tokens, the request tokens and the last K choice tokens, then the
shared heads (python/nn/encoders.py).

A choice token is (side, kind, id):
  - a move: the Move id;
  - a switch: the Species switched in (the foe's slots aren't observable);
  - pass, and unknown (a choice the log doesn't show, e.g. the foe's `|cant|`).
A drag and a move called by another ([from]) are not choices.

The tokens come from C++ (the env and the Client), not from Python; that
emitter isn't written. Sections when it is: Net, Learner, Actor, as
python/nn/causal.py's.
"""


def make_net(c):
    raise NotImplementedError("choice_history is a stub; its tokens aren't emitted yet")
