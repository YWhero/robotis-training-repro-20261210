# Holder-position generalization inspection

This experiment inspects historical configuration/log evidence and a pinned public
726–729 dataset derivative. It does not run inference or training.

The historical 726–729 trainer used 384 episodes. The public v3 derivative has
406 episodes and is **not** an exact reconstruction of that training input.
730/732/733 raw videos and Parquet were not found in the transferred workspace or
the bounded server-path/public-Hub searches. Their settings and completion are
verified from saved configurations and logs only.

All files produced here stay inside hero. No shared environment or job was changed.
Downloaded metadata and numeric data occupy approximately 7.6 MiB; sparse video
frames were extracted through HTTP seeking, without saving full video files.

Reproduce from the hero root:

```bash
source ./site.sh
python -B experiments/2026-10-06_11-25-32_holder_generalization/fetch_public_sample.py
python -B experiments/2026-10-06_11-25-32_holder_generalization/inspect_sample.py
python -B experiments/2026-10-06_11-25-32_holder_generalization/inspect_release.py
```

`sample_receipt.json` pins the source revision and hashes each downloaded file.
`data_inspection.json` records counts, finite-value checks, task strings, and the
48 sparse video samples: two episodes per source task, three cameras, two times.
`release_inspection.json` records another eight frames around low gripper commands
for one episode per source task. The contact sheet confirms an opening gripper
and a roll settling on the spindle in these four sampled demonstrations.

Visual evidence:

- [Left head](contact_cam_left_head.jpg)
- [Right head, omitted from the historical training input](contact_cam_right_head.jpg)
- [Right wrist](contact_cam_right_wrist.jpg)
- [Release and settling](contact_release.jpg)

Verified: the sampled holder is near the table's front-center; wrist views are
largely occupied by the roll; the four sampled release events settle on the
holder. Assumption to test: narrow holder placement and state/trajectory shortcuts
cause the reported failure. Sparse frames cannot establish full position coverage,
prove the learned policy's causal dependence, or identify the deployed checkpoint.

See the paired analysis in `hero/docs/2026-10-06_11-31-20_holder_position_generalization.md`
and `hero/docs/KR/2026-10-06_11-31-20_holder_position_generalization.md`.
