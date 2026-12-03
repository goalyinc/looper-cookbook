"""Verifiers that grade with a judge model: the health recipe's.

``base.py`` holds ``LLMJudge``, the base of a verifier that asks a judge
model, and ``JudgeClient``, which asks. ``rubrics.py`` holds the rubric both
health judges grade on. ``health_eval.py`` is the health recipe's evaluation,
and ``health_train.py`` its training reward.
"""
