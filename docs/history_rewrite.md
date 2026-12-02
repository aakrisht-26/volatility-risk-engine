# History rewrite of 2026-12-01

On 2026-12-01 every branch of this repository was rewritten to remove the co-author trailer lines from commit messages. Nothing else changed: each commit keeps its files, author, committer, dates and the rest of its message. Every commit has a new ID, because the first commit carried such a line, and GitHub's signatures on the seven pull request merge commits were dropped.

- The history of main before the rewrite stays on GitHub under the tag `archive/pre-rewrite`, so every commit ID cited before the rewrite still resolves. It holds 76 of the 78 commits in the map. The other two are the last commits of the branches `docs/mlflow-causal-note` (`9637837`, now `189f94f`) and `fix/audit-batch-2` (`569a945`, now `4008767`), which never reached main and are cited nowhere. Both branches were deleted after the rewrite, and those two rewritten commits went with them. Their changes reached main as `3f8a303` (now `2d08bb3`) and `230fab2` (now `2c54f1b`) through pull requests #7 and #6, whose pages keep the original commits.
- [`commit_map.tsv`](commit_map.tsv) pairs every old commit ID with its new one, each commit listed after its parents.
- Commit messages keep the IDs they were written with. SPEC.md and the descriptions of pull requests #2, #3, #6 and #7 give the new ID of each commit they cite.
- To check that a commit kept its files, fetch the tag (`git fetch origin tag archive/pre-rewrite`), then run `git rev-parse <old>^{tree} <new>^{tree}`: it prints the same tree twice.

## The pre-registration trail

Each prediction set was committed before its results were computed, as its README section says, and its results were committed afterwards. The rewrite kept the order, the dates and the files of every one of these commits.

| Prediction set (README section) | Registered in | Results in |
| --- | --- | --- |
| VaR coverage (Kupiec backtest) | `1a67d42` (now `79d5362`) | `4e0398b` (now `a02d228`) |
| Independence of breaches (Christoffersen) | `1c6c45c` (now `efe5a0e`) | `1930179` (now `1bf8324`) |
| Student-t VaR (fat-tailed quantiles) | `31d94d3` (now `a7a87a8`) | `fd45a39` (now `95317a2`) |

GitHub's CI runs on `1a67d42`, `4e0398b` and `fd45a39` time-stamp them independently, under the old IDs.
