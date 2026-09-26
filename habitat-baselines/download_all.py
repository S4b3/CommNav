#!/usr/bin/env python3
"""
Sequential Habitat dataset downloader for HPC login nodes.
Run once, kill when needed, rerun later — it will resume.
"""

from huggingface_hub import snapshot_download

DATASETS = [
    ("hssd/hssd-hab", "./data/scene_datasets/hssd-hab"),
#     ("facebook/hab3-episodes", "./data/hab3-episodes"),
#     ("facebook/habitat_humanoids", "./data/humanoids/humanoid_data"),
#     ("facebook/hab3_bench_assets", "./data/hab3_bench_assets"),
#     ("facebook/ycb", "./data/objects/ycb"),
#     ("ai-habitat/hab_spot_arm", "./data/robots/hab_spot_arm"),
]

def main():
    for repo_id, local_dir in DATASETS:
        print("=" * 80)
        print(f"Downloading {repo_id} → {local_dir}")
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=local_dir,
                resume_download=True,
                local_dir_use_symlinks=True,  # use cache + symlinks, like Meta
                #max_workers=2,                # stay under Hugging Face rate limits
            )
        except Exception as e:
            print(f"Error while downloading {repo_id}: {e}")
            print("You can rerun the script later to continue.")
            break

if __name__ == "__main__":
    main()
