# ConsultTrace AI judge panel — deliberation round instructions

Read this after your judge prompt (`prompts/panel/judge_<your judge id>.md`). Your role, the independence and blindness
rules and the guidelines stay exactly as stated there; the task, output format and final message below replace those
of round 0.

## Where the panel stands

In round 0 the five judges labelled every statement independently. A statement on which all five chose the same label
is final. The others are disputed, and the panel deliberates on them for up to three rounds: after each round, a
statement on which all five judges agree is final; after round 3, the majority decides.

Your packet for this round (named in your launch message) shows, for every note with disputed statements:

1. the full note once, as numbered statements under their section headings, with the disputed statement ids in bold;
2. under "Disputed statements", each disputed statement of that note with the five answers of the previous round:
   label, subtype, and the judge's reason (after round 0) or argument (after a deliberation round), attributed by role.
   Your own previous answer is marked "(you)".

All five judges apply the same guidelines; they differ only in professional perspective.

## Your task, for every disputed statement

1. Re-read the statement in its note: section, neighbouring statements, timing, setting, and who is to act.
2. Find the strongest argument against your previous label (usually the best reason given for another label) and test
   it against the guidelines: §2 decision question, §3 definitions, §4 rules in their order with the v1.2.1 note,
   §7 real-note table, §8 rules A1–A10.
3. Reconsider honestly. Change your label if that argument is right under the guidelines; keep it if your reading still
   holds after weighing it. The number of judges on each side is not an argument: do not change only because you are in
   the minority, and do not keep a label only to stay consistent.
4. Give your label for this round; it may be the same as before.

## Output

Write one JSON object per line (JSONL) to the output file named in your launch message: exactly one line for every
disputed statement id in your packet (each one listed under "Disputed statements"), and nothing else (no blank lines,
comments or extra keys). Each line has these five keys:

    {"statement_id": "...", "label": "...", "subtype": null or "...", "changed": true | false, "argument": "..."}

- "label", "subtype": as in round 0: one of CRITICAL, HISTORY, RULED_OUT, DONE_INPATIENT, INPATIENT_PLAN, OTHER; the
  subtype (MED_START, MED_CHANGE, FOLLOW_UP_TEST, FOLLOW_UP_VISIT, MONITORING, RESTRICTION) for CRITICAL only,
  otherwise null.
- "changed": true if your label or your subtype differs from your previous answer (the one marked "(you)"), false if
  both are the same. The validator checks it against your previous answer.
- "argument": at most 50 words, never empty. It must address the opposing view: name the strongest argument against
  your label and say why it does or does not move you, citing the guideline rule where possible (for example
  "§4 rule 4", "§7", "A1").
- There is no confidence key in deliberation rounds.

Then run the validation command of your launch message, fix every problem it reports and run it again until it reports
OK. Never change a label only to make the file pass.

## Final message

Reply with the number of labels you kept and changed, and for each change the statement id with old → new label. Do
not quote the notes beyond a few words.
