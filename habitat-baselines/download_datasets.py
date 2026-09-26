import os
from huggingface_hub import snapshot_download

# Map dataset names to where they should land
DATASETS = {
    "hssd/hssd-hab": "./data/scene_datasets/hssd-hab",
    "facebook/hab3-episodes": "./data/hab3-episodes",
    "facebook/habitat_humanoids": "./data/humanoids/humanoid_data",
    "facebook/hab3_bench_assets": "./data/hab3_bench_assets",
    "facebook/ycb": "./data/objects/ycb",
    "ai-habitat/hab_spot_arm": "./data/robots/hab_spot_arm",
}

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def download_dataset(repo_id, local_dir):
    ensure_dir(local_dir)
    print(f"Downloading {repo_id} to {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False,  # store files directly, no cache symlinks
        resume_download=True,
        max_workers=4,  # keep requests sane for HPC / rate limits
    )

if __name__ == "__main__":
    for repo, path in DATASETS.items():
        download_dataset(repo, path)
