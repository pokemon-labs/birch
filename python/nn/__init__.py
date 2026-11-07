"""birch.nn: the nets (needs torch). The input layouts come from C++
(python/_ext/nn.cpp: src/tokens.hpp's columns and request, src/state_tokens.hpp's
state, CHOICES); `encoders` holds what every architecture shares, and each
architecture is one module with Net, Learner and Actor sections:

  birch.nn.causal          the causal net ("cs", "cs2", "cs_tiny"), the default
  birch.nn.choice_history  state, request and the last choices (a stub)
"""

from birch._ext._nn import *  # noqa: F401,F403
