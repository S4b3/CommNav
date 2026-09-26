# Release Scripts

These scripts are the recommended public entrypoints for the CommNav release.

They wrap the original Habitat configs with a small number of environment
variables so you do not need to edit hardcoded cluster paths directly.

`train_commnav.sh` and `eval_commnav.sh` use numeric COMM by default. Set
`COMM_MODE=llm_text`, `TEXT_COMM_CKPT`, and the API-key environment variable to
activate coordinate-to-natural-language inference. See `../../EXPERIMENTS.md`
for the full command and provider overrides. Keep `LLM_TRAJECTORY_LENGTH=100`
for the paper protocol.
