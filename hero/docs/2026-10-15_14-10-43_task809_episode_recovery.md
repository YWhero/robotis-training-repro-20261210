# Task809 episode recovery

Verified at 2026-10-15T14:10:43+09:00 (Asia/Seoul). The active 50,000-step run and its prepared_validated input remain unchanged.

## Verified facts

- The source deletion record removes original episode20 and maps original21–99 to numeric20–98.
- Video0–19 agrees with numeric0–19. For every remaining video20–97, all four camera lengths exactly match numeric21–98 respectively: **78 consecutive matching four-camera tuples**.
- Video98 is byte-identical to video97 in all four cameras. Numeric97 and98 are different recordings. The four videos for numeric20 (original recording21) are absent; the archive contains no spare or repeated ZIP entries that recover them.
- All **396 source videos** were fully decoded on CPU without errors and verified at 15FPS. Motion/actual-joint-speed correlation on the right wrist improves from median **0.5575 to0.7938** with the corrected pairing, improving76/78 cases. This is supporting evidence, not a unique identifier: two similar trajectories score slightly higher under the wrong pairing.
- Representative release/gripper-state visual inspection at both ends supports the mapping. Native GR00T verifies all98 episodes' right-state/action8D extraction and nonempty subtask language;15 representative camera streams load at first/subtask-boundary/last frames.

## Output and decision

Use `hero/data/taskset_784_809/recovered_809` for future dataset composition: **98 episodes,23,101 frames,392 camera streams**, LeRobotv2.1,15FPS. Compared with the prior20-episode809 selection,78 additional episodes are recovered.

| Restored index | Source numeric index | Source video index | Original recording index |
| --- | --- | --- | --- |
| 0–19 | 0–19 | 0–19 | 0–19 |
| 20–97 | 21–98 | 20–97 | 22–99 |

MP4 payloads are hardlinks. Numeric values/timestamps and annotation spans are preserved exactly; Parquet episode/global indices, per-episode index statistics, frame-reuse indices, counts, review indices, and native subtask metadata are updated. Original provenance metadata is retained separately under `recovery/source_metadata`. No raw source or active training dataset was edited. The full22D source vectors remain available; the supplied modality extracts right-arm8D and three cameras.

Native `meta/stats.json` covers the complete recovered809 task. Any future train/validation composition must split whole episodes, preserve existing held-out identities where relevant, and recompute train-only statistics. Do not replace files under a running loader. This repair has not been added to the currently running model.

## Assumptions and unresolved item

The observed global one-position shift, byte-duplicate tail, native deletion map, and timing checks establish a consistent repair. The exact upstream editor bug was not reproduced. One missing recording cannot be reconstructed from filenames: recovering numeric20/original21 requires the pre-edit ZIP or originalTask809 MCAP. The intentionally deleted original20 is not reinstated.

## Reproduction

From `hero`, source `site.sh`, then run:

```bash
nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py audit
nice -n 10 "$PYTHON_BIN" -B taskset_784_809/recover_809.py build
MPLCONFIGDIR="$HERO_ROOT/.cache/matplotlib" "$PYTHON_BIN" -B taskset_784_809/recover_809.py plot
```

`build` refuses to overwrite an existing output. The audit/build logs are under `taskset_784_809/recovery_809`. All computation used CPU; no GPU job was stopped or restarted.

Primary evidence: [original deletion map](../data/taskset_784_809/raw/809/meta/manual_review_episode_map.json), [full decode/hash/mapping audit](../taskset_784_809/recovery_809/audit.json), [recovery receipt/native checks](../data/taskset_784_809/recovered_809/recovery_receipt.json), [producer code](../taskset_784_809/recover_809.py), [native language/episode loader](../Isaac-GR00T/gr00t/data/dataset/lerobot_episode_loader.py).

![Timing comparison](../taskset_784_809/recovery_809/motion_alignment.png)

[Representative release inspection](../taskset_784_809/recovery_809/alignment_inspection.jpg)
