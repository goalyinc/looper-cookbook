"""Verifiers: what scores a finished episode.

``base.py`` holds the ``Verifier`` contract, and each other module one
verifier: a final number matched exactly, or a program run against tests.
``llm_judge/`` holds the verifiers that grade with a judge model, the
health recipe's.
"""
