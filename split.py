import os
import shutil
import random
import re
import math

# --- Configuration ---
input_folder = r"D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\dataset"
output_folder = r"D:\Semester 2 2025\COS30049 COMPUTING TECHNOLOGY INNOVATION PROJECT\Trainning\plant_dataset_split_ratio"

# -- Splitting Ratios --
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# -- Threshold for switching between ratio and fixed split --
min_images_for_ratio_split = 20

# -- Fixed counts for very small folders --
fixed_val_count = 1
fixed_test_count = 1

random.seed(42)


# --- Sanitizing Function ---
def sanitize_filename(filename):
    """Removes characters that can be problematic in file paths."""
    return re.sub(r'[\\/:*?"<>|]', '_', filename)


# --- Script Logic ---
print(f"Creating output directories in: {output_folder}\n")
os.makedirs(os.path.join(output_folder, 'train'), exist_ok=True)
os.makedirs(os.path.join(output_folder, 'val'), exist_ok=True)
os.makedirs(os.path.join(output_folder, 'test'), exist_ok=True)

species_folders = [f for f in os.listdir(input_folder) if os.path.isdir(os.path.join(input_folder, f))]

for species_name in species_folders:
    print(f"--- Processing: {species_name} ---")
    source_species_folder = os.path.join(input_folder, species_name)
    images = [f for f in os.listdir(source_species_folder) if os.path.isfile(os.path.join(source_species_folder, f))]

    total_images = len(images)
    print(f"Found {total_images} images.")

    # Randomly shuffle the list of images
    random.shuffle(images)

    # Decide which splitting method to use
    if total_images < min_images_for_ratio_split:
        print(f"Using FIXED split (not enough images for ratio).")

        test_count = min(fixed_test_count, total_images)
        val_count = min(fixed_val_count, max(0, total_images - test_count))

        if total_images > test_count + val_count:
            train_count = total_images - test_count - val_count
        else: 
            train_count = 0

    else:
        # --- Use RATIO split for large folders ---
        print(f"Using RATIO split (80/10/10).")
        test_count = math.ceil(total_images * test_ratio)
        val_count = math.ceil(total_images * val_ratio)
        train_count = total_images - test_count - val_count

    # Slice the shuffled list to get images for each set
    test_files = images[:test_count]
    val_files = images[test_count: test_count + val_count]
    train_files = images[test_count + val_count:]

    # Sanity check to make sure the counts match the file list lengths
    assert len(train_files) + len(val_files) + len(test_files) == total_images

    print(f"Splitting -> Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}\n")

    # Create destination directories
    os.makedirs(os.path.join(output_folder, 'train', species_name), exist_ok=True)
    os.makedirs(os.path.join(output_folder, 'val', species_name), exist_ok=True)
    os.makedirs(os.path.join(output_folder, 'test', species_name), exist_ok=True)

    # Copy the files
    for f in train_files:
        shutil.copy(os.path.join(source_species_folder, f),
                    os.path.join(output_folder, 'train', species_name, sanitize_filename(f)))
    for f in val_files:
        shutil.copy(os.path.join(source_species_folder, f),
                    os.path.join(output_folder, 'val', species_name, sanitize_filename(f)))
    for f in test_files:
        shutil.copy(os.path.join(source_species_folder, f),
                    os.path.join(output_folder, 'test', species_name, sanitize_filename(f)))

print("-----------------------------------------")
print("Splitting process completed successfully!")
print("-----------------------------------------")