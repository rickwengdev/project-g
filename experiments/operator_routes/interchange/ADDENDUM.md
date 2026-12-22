# Addendum to confirm_plan.json

Written 2026-12-22 while the networks were training and before any confirmation score was computed.
Two secondary analyses suggested by an independent reviewer:
1. Seed-corrected disagreement: mean disagreement between different mixers at different seeds, minus mean disagreement between seeds of one mixer. Null: permute mixer labels within each task and seed (200 draws per task).
2. The practical baseline: five-seed vote of the single best mixer, chosen by macro accuracy on the other tasks (leave one task out), minus the mixed vote. On the 15 earlier tasks this baseline beat the mixed vote (87.25 against 86.56), so a confirmed primary result would show different errors, not a better way to spend five networks.
The primary analysis is unchanged.
