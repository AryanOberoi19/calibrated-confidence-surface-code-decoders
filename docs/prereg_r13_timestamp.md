# When the r = 13 preregistration became public

The confirmatory analysis of the paper (section "Preregistered confirmatory analysis") was preregistered in
`docs/prereg_r13.md`, added by commit `2afaa7a` and tagged `v0.2.0`. This file records, from GitHub's own server-side
records, that the commit was on the public repository before the analysis was run.

## Timeline (UTC, 17 November 2026)

| Time | Event | Source |
|---|---|---|
| 10:49:26 | Preregistration commit `2afaa7a` authored | git (author date, self-reported) |
| 11:21:42 | Annotated tag `v0.2.0` (object `21107f6`) created locally, pointing to `2afaa7a` | git, GitHub release record |
| **11:30:01** | **Branch `preprint` created on GitHub, pointing to `2afaa7a`** | GitHub event `27529924180` (CreateEvent); the next push on `preprint`, event `27493367370`, records `before: 2afaa7a` |
| 11:34:13 | Results commit `42a5d29` authored (confirmatory run, `results/p6_confirmatory_r13.*`) | git (author date, self-reported) |
| 11:48:32 | GitHub release `v0.2.0` published | GitHub release record, event `20386350252` |
| 11:49:40 | Results commit `42a5d29` pushed to `preprint` (`before: 2afaa7a`, `head: 42a5d29`) | GitHub event `27493367370` (PushEvent) |

The preregistration was public from 11:30:01 UTC. The results commit is dated after that, and its output files record the
tag's commit hash (`results/p6_confirmatory_r13.md`, first line). The release page shows 11:48:32, which is when the
release was published, not when the preregistration became public; cite the commit and the branch event, not the release
date.

## Raw records

- `docs/prereg_r13_github_events.json`: `GET https://api.github.com/repos/AryanOberoi19/calibrated-confidence-surface-code-decoders/events?per_page=100`, fetched 2026-12-10T21:51:28Z.
- `docs/prereg_r13_github_release.json`: `GET .../releases/tags/v0.2.0`, fetched at the same time.

GitHub's events API returns only events from the last 30 days, so the events above stop being retrievable from GitHub
around 17 December 2026. These files are copies kept in the repository; a copy is not independent evidence by itself.
An archived snapshot of the same API URL by a third party (for example the Internet Archive) would be.
