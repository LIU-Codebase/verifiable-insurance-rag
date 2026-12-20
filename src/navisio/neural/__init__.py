"""Max-performance mode: neural article ranking + quote-checked model answers (opt-in, GPU recommended).

The default engine stays offline and CPU-only (AGENTS.md). This package is used only when a caller builds a
``NeuralRanker`` (and optionally an ``AnswerWriter``) and passes them to ``Service.enable_max``.
"""
