# COMM Checkpoints

The selected communication checkpoints are:

- `numeric/comm_numeric_mlp.pth`: the historical `001_regularization` MLP,
  using 100 trajectory points, eight structured features, and a 3D output.
- `text/comm_text_bert.pth`: BERT base plus the larger
  2048/1024/512/256/3 regression head used by the paper's text evaluation script.

Both are byte-for-byte copies of the original artifacts. Both modes use the
same navigation policy at `../../checkpoints/comm_nav/commnav_policy.pth`.

These files are GitHub Release assets and are excluded from Git history.
From the repository root, run `python scripts/download_checkpoints.py` to
download and verify them.
SHA-256 hashes are in `../../ARTIFACTS.sha256`.
Only load checkpoints from trusted sources; the release loader uses PyTorch's
restricted weights-only mode for COMM artifacts.
