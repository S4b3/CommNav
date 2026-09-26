#!/bin/bash

sbatch scripts/plauco/eval/paper_eval_batch/eval_ddppo_mlp.x
sbatch scripts/plauco/eval/paper_eval_batch/eval_ddppo_orca_reid_full.x
sbatch scripts/plauco/eval/paper_eval_batch/eval_ddppo_orca_reid.x
sbatch scripts/plauco/eval/paper_eval_batch/eval_ddppo_orca.x
sbatch scripts/plauco/eval/paper_eval_batch/eval_ddppo.x
