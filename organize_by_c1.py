#!/usr/bin/env python3
import os
import re
import shutil
from pathlib import Path
from collections import defaultdict

def extract_c1_value(filename):
    """Extract c1 value from filename pattern like c10p00199474"""
    match = re.search(r'_c1(0p\d+)_', filename)
    if match:
        # Convert 0p00199474 to 0.00199474
        c1_str = match.group(1).replace('p', '.')
        return c1_str
    return None

def organize_files(base_dir):
    """Organize files in base_dir into subdirectories by c1 value"""
    base_path = Path(base_dir)

    if not base_path.exists():
        print(f"Directory {base_dir} does not exist")
        return

    # Group files by c1 value
    files_by_c1 = defaultdict(list)

    for file in base_path.iterdir():
        if file.is_file():
            c1_value = extract_c1_value(file.name)
            if c1_value:
                files_by_c1[c1_value].append(file)

    print(f"\nFound {len(files_by_c1)} unique c1 values in {base_dir}:")
    for c1_value in sorted(files_by_c1.keys()):
        print(f"  c1={c1_value}: {len(files_by_c1[c1_value])} files")

    # Create subdirectories and move files
    for c1_value, files in files_by_c1.items():
        subdir = base_path / f"c1={c1_value}"
        subdir.mkdir(exist_ok=True)

        for file in files:
            dest = subdir / file.name
            print(f"Moving {file.name} -> {subdir.name}/")
            shutil.move(str(file), str(dest))

    print(f"\nOrganization complete for {base_dir}")

if __name__ == "__main__":
    print("Organizing files by c1 value...")
    print("="*60)

    organize_files("output/product")
    print()
    organize_files("output/sum")

    print("\n" + "="*60)
    print("Done!")
