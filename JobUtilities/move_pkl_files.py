import os
import shutil
from pathlib import Path


def reorganize_pkl_files(base_dir: Path = Path.cwd()):
    """Iterates through subdirectories in base_dir, moves .pkl files

    to a new pklFiles_<dir_name> folder, and creates symlinks in place.
    """
    # Find all immediate subdirectories in the base directory
    # excluding any that were already created with the 'pklFiles_' prefix
    subdirs = [
        d
        for d in base_dir.iterdir()
        if d.is_dir() and not d.name.startswith("pklFiles_")
    ]

    for d in subdirs:
        pklFiles_dir = base_dir / f"pklFiles_{d.name}"

        # If the pklFiles directory already exists, skip processing this folder
        if pklFiles_dir.exists():
            print(f"[SKIP] Directory already exists: {pklFiles_dir.name}")
            continue

        # Find all .pkl files in the current subdirectory
        pkl_files = list(d.glob("*.pkl"))

        # If no .pkl files found, skip creating the pklFiles directory
        if not pkl_files:
            print(f"[INFO] No .pkl files found in {d.name}")
            continue

        # Create the new destination directory
        pklFiles_dir.mkdir(parents=True, exist_ok=False)
        print(f"[CREATE] Directory: {pklFiles_dir.name}")

        for pkl_file in pkl_files:
            target_path = pklFiles_dir / pkl_file.name

            # 1. Move the file to the new pklFiles_* directory
            shutil.move(str(pkl_file), str(target_path))

            # 2. Create a relative symbolic link pointing from original location to new destination
            # relative_to ensures links don't break if the parent folder is moved later
            relative_target = os.path.relpath(target_path, start=d)
            pkl_file.symlink_to(relative_target)

            print(
                f"  └─ Moved & Symlinked: {pkl_file.name} -> {pklFiles_dir.name}/{pkl_file.name}"
            )


if __name__ == "__main__":
    reorganize_pkl_files()
