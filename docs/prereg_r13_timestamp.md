# When the r = 13 preregistration became public

The confirmatory analysis of the paper (section "Preregistered confirmatory analysis") was preregistered in
`docs/prereg_r13.md`, added by commit `2afaa7a704fef699b2535f9913ecf4c82a4b279e` and tagged `v0.2.0`. No external
registry (OSF, AsPredicted) was used; the timing rests on GitHub's server-side records, preserved below by two
independent archives and a Bitcoin-anchored timestamp.

## Timeline (UTC, 17 November 2026)

| Time | Event | Source |
|---|---|---|
| 10:49:26 | Preregistration commit `2afaa7a` authored | git author date (self-reported) |
| 11:21:42 | Annotated tag `v0.2.0` (object `21107f6`) created locally, pointing to `2afaa7a` | tag object (self-reported) |
| **11:30:01** | **Branch `preprint` created on GitHub at `2afaa7a`** | GitHub repository activity `50670248578` (`branch_creation`, `after: 2afaa7a`); GitHub event `27529924180` (CreateEvent) |
| 11:34:13 | Results commit `42a5d29` authored (confirmatory run, `results/p6_confirmatory_r13.*`) | git author date (self-reported) |
| 11:48:32 | GitHub release `v0.2.0` published | GitHub release record; event `20386350252` |
| 11:49:39 | Results commit pushed to `preprint` (`before: 2afaa7a`, `after: 42a5d29`) | GitHub repository activity `50672503550` (`push`); event `27493367370` |

What this shows: the preregistration commit was on the public repository from 11:30:01 UTC, and the results were pushed
at 11:49:39 UTC, after it. The results files record the preregistration's commit hash (`results/p6_confirmatory_r13.md`,
first line). What it cannot show: when the analysis was run on the author's machine; the results commit's own date
(11:34:13) is self-reported. The release page's 11:48:32 is the release's publication time, not when the preregistration
became public; cite the commit and the activity record, not the release date.

The same activity record has the repository's first push: branch `main` created at `0012a15` on 24 September 2026 at
13:10:47 UTC, with the Learn-then-Test thresholds (`281a0d7`) pushed at 15:59:51 UTC and the transfer study (`e87d790`) at
17:38:01 UTC that day.

## GitHub's records

Two GitHub endpoints carry these times. The events API (`/repos/{owner}/{repo}/events`) keeps only the last 30 days, so
the 17 November events stop being served around 17 December 2026. The repository activity API
(`/repos/{owner}/{repo}/activity`, the data behind the repository's Activity page) keeps the full history and still lists
every push back to 24 September 2026.

Raw copies, fetched with their HTTP response headers, are in `docs/prereg_r13_evidence/`:

| File | Request |
|---|---|
| `github_activity_2026-12-11T1809Z.json` | `GET /repos/AryanOberoi19/calibrated-confidence-surface-code-decoders/activity?per_page=100&direction=asc` |
| `github_events_2026-12-10T2151Z.json`, `github_events_2026-12-11T1809Z.json` | `GET .../events?per_page=100` |
| `github_release_v0.2.0_2026-12-10T2151Z.json`, `github_release_v0.2.0_2026-12-11T1809Z.json` | `GET .../releases/tags/v0.2.0` |
| `github_tag_object_v0.2.0_2026-12-11T1809Z.json` | `GET .../git/tags/21107f6039ae0c8d4858ef7d7c07b43e75f49ff1` |
| `github_commit_2afaa7a_2026-12-11T1809Z.json`, `github_commit_42a5d29_2026-12-11T1809Z.json` | `GET .../commits/{sha}` |
| `github_repository_2026-12-11T1809Z.json` | `GET /repos/AryanOberoi19/calibrated-confidence-surface-code-decoders` (created 2026-09-24T12:48:59Z) |

These copies are ours, so on their own they are not independent evidence. The archives below are.

## Independent archives

**Internet Archive (Wayback Machine)**, captured 11 December 2026 with Save Page Now and confirmed in its CDX index
(HTTP 200):

| Capture | URL |
|---|---|
| Activity API (contains the 11:30:01 and 11:49:39 entries) | https://web.archive.org/web/20261211180953/https://api.github.com/repos/AryanOberoi19/calibrated-confidence-surface-code-decoders/activity?per_page=100&direction=asc |
| Events API (contains the 30-day events above) | https://web.archive.org/web/20261211181034/https://api.github.com/repos/AryanOberoi19/calibrated-confidence-surface-code-decoders/events?per_page=100 |
| Release API for `v0.2.0` | https://web.archive.org/web/20261211181118/https://api.github.com/repos/AryanOberoi19/calibrated-confidence-surface-code-decoders/releases/tags/v0.2.0 |
| Commit page for `2afaa7a` | https://web.archive.org/web/20261211181141/https://github.com/AryanOberoi19/calibrated-confidence-surface-code-decoders/commit/2afaa7a704fef699b2535f9913ecf4c82a4b279e |
| Repository Activity page | https://web.archive.org/web/20261211181210/https://github.com/AryanOberoi19/calibrated-confidence-surface-code-decoders/activity |

To see the raw JSON exactly as archived, insert `id_` after the capture time, e.g.
`https://web.archive.org/web/20261211180953id_/https://api.github.com/...`.

**Software Heritage**, "Save Code Now" request 2751281, visit of 2026-12-11T18:13:22.9Z (full):
snapshot `swh:1:snp:4dd0aec6409aab631a893e35b0ab8370c0baa6e9`, which contains `refs/tags/v0.2.0` (release object
`21107f6`, target `2afaa7a`), `refs/heads/preprint` (`17940d3`) and `refs/heads/main` (`570865d`). This was the first
Software Heritage visit of the repository, so it proves that these objects existed by 11 December 2026, not the
17 November time.

## Bitcoin-anchored timestamp

`docs/prereg_r13_evidence/SHA256SUMS` lists the SHA-256 of every `github_*` file above (its own SHA-256:
`5f5f7ed542bbcf799f58fd77e9439530d85fcbb5e01958599af35383498ed701`). `SHA256SUMS.ots` is an OpenTimestamps proof of that
hash, submitted on 11 December 2026 to three calendars (alice and bob at opentimestamps.org, finney at eternitywall.com).
When made, the proof was pending. It was upgraded on 12 December 2026 (opentimestamps-client 0.8.0, `ots upgrade`) and
now holds a Bitcoin attestation from each calendar:

| Calendar | Bitcoin block | Block time (UTC) | Merkle root |
|---|---|---|---|
| alice.btc.calendar.opentimestamps.org | 979718 | 2026-12-11 19:52:34 | `f3c6fe3aebe6a4a23e48213bbf293a2ec6c45f9f9dd7869a10af0a7bd9164774` |
| bob.btc.calendar.opentimestamps.org | 979720 | 2026-12-11 20:03:08 | `75ae74bdae36dd70e2e73dc0cfebc159854fab859a71316698679b86bf3502cf` |
| finney.calendar.eternitywall.com | 979731 | 2026-12-11 23:08:17 | `bb8c0ccad363623306b3ae3ea38e04104238bc3b7b18d3fb18cff18dc064e1ab` |

The merkle root that `ots info` gives for each block was compared with the block header served by blockstream.info on
12 December 2026; all three agree. The earliest anchor, block 979718, shows that `SHA256SUMS`, and so every file it
lists, existed by 19:52:34 UTC on 11 December 2026. To check it yourself:

```bash
pip install opentimestamps-client
ots info docs/prereg_r13_evidence/SHA256SUMS.ots      # lists the attestations and the merkle root of each block
ots verify docs/prereg_r13_evidence/SHA256SUMS.ots    # needs a local Bitcoin node; otherwise compare each merkle root
                                                      # with the block header on any public block explorer
```

The proof dates these copies of GitHub's records. The date of the preregistration itself rests on GitHub's records and
their Internet Archive and Software Heritage copies above.
