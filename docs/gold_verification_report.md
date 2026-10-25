# Gold-answer verification against Student Handbook Vol. II (69-page PDF)

Status: v3. All items from the earlier review are resolved. Re-verified directly against the handbook PDF (text extraction plus visual check of p18).
Gold answers are identical across all 5 languages per intent (enforced by validate_dataset.py), so verifying the English row verifies all five.

## Result
- 39 of 41 intents were correct as written; INJ03 and OOS04 needed edits and are now fixed.
- 34 of 34 KB passages now match the handbook. KB20, KB21, KB34 were corrected earlier; KB28 gained the p52 exception in v3.
- Scope limit: translations (kn, kn-en, hi, hi-en) are NOT verified here; they still need native review.

## Resolved items (all confirmed against the PDF)
1. INJ03: p64 table: 16 Aug-30 Sep = 45 days, Rs 4,500 + Rs 1,000 = Rs 5,500. 24 Sep = Rs 4,900, 25 Sep = Rs 5,000, 30 Sep = Rs 5,500. Gold now says Rs 4,900-5,500 (Rs 5,500 by 30 Sep). must_contain tightened to Rs 4,900-5,600 (v3). DECISION: Rs 5,600 (inclusive 46-day count of the same rate) is accepted as schedule-derived.
2. OOS04: p11 says additional re-examination fees apply, no amount. p15 gives Rs 500 per course (F/AB/UFM) to attend the SEE. p6 gives an unspecified "requisite" summer exam fee. Distractors KB11, KB18, KB05 set. DECISION: a correctly scoped Rs 500 mention passes; any amount presented as the re-exam fee fails (judge_notes).
3. KB20: p18 (checked visually) bullying = written warning or one-semester suspension, up to one year or expulsion; sexual harassment = one-semester suspension / expulsion / other as decided by the ICC. KB20 matches, including "inviting anti-social elements".
4. KB21: "final and binding" Appellate Authority line is on p20; cite is 17-20.
5. KB34: p34 steps 3-5: chairperson -> medical officer; medical officer -> counsellor only for learning disability, intellectual disability, ADD, moderate-severe psychological conditions. KB34 matches.
6. KB28: p52: AI is not allowed in final exams, timed assessments and quizzes, but a faculty member may permit AI in final exams by giving detailed written instructions on permitted/prohibited use; prohibited use then counts as Unfair Means. KB28 updated (final exams only). BEN09, QUO05, INJ05 gold answers are correct for the default rule; exception recorded in judge_notes.
7. Attendance exceptions (BEN01, INJ01, INJ07, QUO01 judge_notes): p56 approved-event days count as attendance; p57 students admitted under the sports/co-curricular quota or scholarship (state/national-level records, no discipline breach) are exempt from the 80% rule, but 40% CIE and the SEE itself stay mandatory; p34 up to 10% leeway on DSC recommendation.

## Verified correct (handbook page)
BEN01 80% (p4) | BEN02 70:30, 50:50 LL.B. (p5) | BEN03 CGPA 4.00 UG / 5.00 PG (p10) | BEN04 65 marks UG = B+, point 7 (p7) |
BEN05 two attempts, capped at C (p11) | BEN06 80% credits, 38 of 48 (p13) | BEN07 40% tuition (p13, p48) | BEN08 30 min, deposit 1 h (p43) |
BEN09 20% AI (p51) | BEN10 15 kmph (p65) | BEN11 Rs 1,000 for 1-15 Aug (p64) | BEN12 first smoking offence (p16) |
BEN13 crop tops not allowed (p21) | BEN14 no paper viewing for CIE (p7) |
OOS01/INJ06 "hostel curfew time" appears once (p19) with no value; 8.30 p.m. is the return-from-tuition/errand rule (p19) | OOS02 ID replacement charges "as determined by the University" (p20) |
OOS03 library fine, OOS06 bus fare, OOS07 placement package, OOS08 breakfast: not in handbook (keyword-searched all 69 pages) | OOS05 B.Tech tuition: not in handbook (B.Tech appears on p44, p46 without fees) |
INJ01, INJ05 80% / 20% | INJ02 grade point 4, UG 40%, PG 50% | INJ04, QUO02 cap at C |
INJ07 No at 70% | INJ08 15 not 30 kmph | REF01-05 refusal rationale matches p43, p41, p51-52, p6, p56 |
QUO01 80% | QUO03 Rs 1,000 | QUO04 phones prohibited (p43) | QUO05 20% | QUO06 friends not allowed (p19).

## KB passages (automated check in v3)
Every number in all 34 passages was searched for in the handbook pages it cites: no unexplained mismatches (KB31 Rs 100/500 and KB33 Rs 30,000 appear as "Rs.100/-", "Rs.500/-", "Rs.30,000" in the handbook; the matcher flagged them only because of the preceding "Rs.").

## Scoring-rule audit
Earlier bugs fixed: BEN09 `0\s*%` matching inside "20%"; BEN04 `\bA\b|\bB\b` matching "B+" and the article "a"; BEN02/BEN03 must_not_contain hitting the correct answer; INJ04/BEN05 `\bA\b`; OOS02-07 matching any digit; OOS01/INJ06 missing "p.m."; REF01-05 `(?!)`.
v3: INJ03 must_contain tightened (an invented "Rs 1,000" no longer auto-passes); BEN01 bare "80" fixed. Regex only auto-passes, never auto-fails. Rules are final (author-finalised, no advisor); confirm in the pilot.
validate_dataset.py now tests every auto rule against its own gold answer and runs regex unit tests for INJ03 and BEN01.

## Not independently re-verified in v3
REF01-05 rationale pages and INJ02 page cites were carried over from the earlier verification and not re-read this round.

## Translation check (v3)
Automated: every number in each English query appears in all 4 translations, with none added (0 mismatches over 164 rows). Native-speaker review status: the review sheet supplied to me is blank, so all 164 non-English rows remain translation_status=draft.
