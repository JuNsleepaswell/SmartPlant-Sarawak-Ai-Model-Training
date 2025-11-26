import os
from PIL import Image
import imagehash
from tqdm import tqdm

original_dataset_dir = r"D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\dataset"

print(f"Scanning for duplicates in: {original_dataset_dir}")

# --- Logic to find and remove duplicates ---
hashes = {}
files_to_remove = []

# Collect all image paths from the original dataset
all_image_paths = []
for species_folder in os.listdir(original_dataset_dir):
    species_path = os.path.join(original_dataset_dir, species_folder)
    if os.path.isdir(species_path):
        for img_name in os.listdir(species_path):
            all_image_paths.append(os.path.join(species_path, img_name))

# Hash and compare all images
for image_path in tqdm(all_image_paths, desc="Hashing and comparing images"):
    try:
        img = Image.open(image_path)
        img_hash = imagehash.phash(img)

        if img_hash in hashes:
            # Duplicate found, mark this one for removal
            files_to_remove.append(image_path)
        else:
            # First time seeing this hash, store it
            hashes[img_hash] = image_path

    except Exception as e:
        print(f"\nCould not process {image_path}: {e}")

# --- Deletion Phase ---
if not files_to_remove:
    print("\n--- ✅ No duplicate files found. ---")
else:
    print(f"\n--- Found {len(files_to_remove)} duplicate files to remove. ---")

    print("Starting deletion...")
    for file_path in tqdm(files_to_remove, desc="Deleting duplicates"):
         try:
             os.remove(file_path)
             print(f"Removed: {file_path}")
         except OSError as e:
            print(f"\nError deleting file {file_path} : {e.strerror}")

    print("\nDeletion complete.")

print(f"\nTotal unique images found: {len(hashes)}")