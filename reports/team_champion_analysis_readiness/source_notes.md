# Source notes

- Decision: determine whether the teammate summary is sufficient for the planned team-champion analysis and specify the smallest useful handoff.
- Audience: product stakeholders; the user can directly request artifacts from the teammate.
- User-provided evidence is limited to four filenames, total scores, model summaries, and broad data-source descriptions as of 2026-07-18.
- The governing V5/V6 plan explicitly prohibits correlation, diversity, and blend claims while the exact team submission artifact is missing.
- A chart was omitted because four tightly clustered total scores without 1-nMAE/FiCR or uncertainty would require a narrowed axis and would add less decision value than an exact audit table.
- The highest score exceeds the previous team benchmark by 0.0020004168 and the internal V3 anchor by 0.0066310202. These are arithmetic context only, not causal lift estimates.
- The top-versus-second gap is 0.0002167013. It can be attributed to the described midband correction only if the two files are proven identical before that correction; the current model labels are not identical enough to assume this.
- Delivery blocker: the selected portable HTML report could not be packaged because this runtime has no `node`, `nodejs`, `bun`, or `deno` executable. The canonical `artifact.json` and source metadata pass JSON parsing and `git diff --check`, but `report.html` was not created and browser/portable-reader verification was not run.
