"""Rule-based baselines (no training).

R1  section rule      : every statement inside a plan/recommendation section is CRITICAL
                        (the proposal's "search for a Recommendations section" baseline).
R2  section + cues    : NegEx/ConText-inspired. A statement is CRITICAL if it is an action (in a plan section or
                        starting with an action verb) AND carries no history / negation / completed-action /
                        in-hospital-scope cue - or if it carries an explicit post-discharge cue. The score is a
                        hand-weighted sum so a threshold can be chosen on dev.
"""
from __future__ import annotations

import re

PLAN_SEC = re.compile(r"RECOMMEND|PLAN|A/P|DISPOSITION", re.I)
ACTION = re.compile(r"^\W*(?:\d+[.)]\s*)?(?:we\s+(?:will|would|recommend|suggest)\s+|i\s+(?:will|would|recommend)\s+|"
                    r"(?:would|will|should|recommend(?:ed)?|suggest(?:ed)?|please|plan(?:ned)? to)\s+)?"
                    r"(start|initiate|begin|add|continue|resume|restart|increase|decrease|reduce|titrate|taper|stop|"
                    r"discontinue|hold|switch|change|repeat|obtain|check|order|schedule|arrange|refer|follow|f/u|"
                    r"consider|avoid|monitor|recheck|keep|limit|restrict|no\s+driving|return|seek)\b", re.I)
POST_DISCHARGE = re.compile(r"\b(follow[- ]?up|f/u|outpatient|out-patient|after discharge|at discharge|upon discharge|"
                            r"on discharge|post[- ]discharge|clinic|pcp|primary care|in\s+\d+\s*(?:-\s*\d+\s*)?"
                            r"(?:weeks?|wks?|months?|mos?|years?)|refer(?:ral)?|lifelong|indefinitely|long[- ]term|"
                            r"for\s+\d+\s*(?:weeks?|months?)|no driving|avoid)\b", re.I)
HISTORY_CUE = re.compile(r"\b(history of|h/o|known|chronic|long[- ]?standing|home (?:medication|dose)|at home|"
                         r"has been on|takes|taking|previously|prior|in the past|years ago|continue (?:home|her|his|current|same))\b", re.I)
NEG_CUE = re.compile(r"\b(ruled out|r/o negative|negative for|no evidence of|without evidence|excluded|unremarkable|"
                     r"not consistent with|no (?:acute|significant)|without)\b", re.I)
DONE_CUE = re.compile(r"\b(received|was given|were given|given|underwent|s/p|status post|was started on|completed|"
                      r"administered|transfused|was placed|were placed|was performed|was done)\b", re.I)
INPT_CUE = re.compile(r"\b(while (?:in[- ]?patient|in house|here|hospitalized)|in[- ]house|during (?:this|the) "
                      r"(?:admission|hospitalization|stay)|prior to discharge|before discharge|tomorrow|tonight|today|"
                      r"this (?:morning|afternoon|evening)|in the (?:morning|am)|q\s?\d+\s?h|every \d+ hours|\biv\b|"
                      r"drip|infusion|telemetry|trend|serial|in \d+ hours|npo|sitter|will follow|will see|"
                      r"pt/ot|bedside)\b", re.I)


def r1(st: dict) -> float:
    return 1.0 if PLAN_SEC.search(st.get("section") or "") else 0.0


def r2(st: dict) -> float:
    t = st["text"]
    in_plan = bool(PLAN_SEC.search(st.get("section") or ""))
    action = bool(ACTION.search(t))
    score = 0.0
    score += 0.45 if in_plan else 0.0
    score += 0.35 if action else 0.0
    score += 0.35 if POST_DISCHARGE.search(t) else 0.0
    score -= 0.45 if HISTORY_CUE.search(t) else 0.0
    score -= 0.55 if NEG_CUE.search(t) else 0.0
    score -= 0.45 if DONE_CUE.search(t) else 0.0
    score -= 0.45 if INPT_CUE.search(t) else 0.0
    return max(0.0, min(1.0, score))


RULES = {"rules_section": r1, "rules_section_cues": r2}
