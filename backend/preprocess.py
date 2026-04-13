import os
import cv2

# Input and output paths (relative to your main MachineLearningProject folder)
RAW_DATA_DIR = '../data/raw'
PROCESSED_DATA_DIR = '../data/processed'

# Map the Kaggle folder names to clean folder names
SPLIT_MAP = {
    'Train Image': 'train',
    'Val': 'val',
    'Test': 'test'
}

# The size required by MobileNetV2
TARGET_SIZE = (224, 224)

def process_images():
    total_processed = 0
    total_corrupted = 0

    for raw_folder, processed_folder in SPLIT_MAP.items():
        raw_split_path = os.path.join(RAW_DATA_DIR, raw_folder)
        processed_split_path = os.path.join(PROCESSED_DATA_DIR, processed_folder)

        # Check if the raw folder actually exists
        if not os.path.exists(raw_split_path):
            print(f"⚠️ Warning: Could not find {raw_split_path}.")
            continue

        print(f"\nProcessing {raw_folder} -> {processed_folder}...")

        # Loop through each pill brand folder (e.g., Biogesic, Bioflu)
        for class_name in os.listdir(raw_split_path):
            raw_class_path = os.path.join(raw_split_path, class_name)
            
            # Skip hidden files
            if not os.path.isdir(raw_class_path):
                continue

            # Create the matching brand folder in the processed directory
            processed_class_path = os.path.join(processed_split_path, class_name)
            os.makedirs(processed_class_path, exist_ok=True)

            # Process each image in the brand folder
            for img_name in os.listdir(raw_class_path):
                raw_img_path = os.path.join(raw_class_path, img_name)
                processed_img_path = os.path.join(processed_class_path, img_name)

                try:
                    # Read the image
                    img = cv2.imread(raw_img_path)
                    
                    # Check if OpenCV failed to read it (corrupted or empty file)
                    if img is None:
                        print(f"  [X] Corrupted/Invalid image removed: {raw_img_path}")
                        total_corrupted += 1
                        continue
                    
                    # Resize to 224x224
                    img_resized = cv2.resize(img, TARGET_SIZE)
                    
                    # Save the cleaned, resized image
                    cv2.imwrite(processed_img_path, img_resized)
                    total_processed += 1

                except Exception as e:
                    print(f"  [X] Error processing {raw_img_path}: {e}")
                    total_corrupted += 1

    print("\n" + "="*30)
    print("✨ PREPROCESSING COMPLETE ✨")
    print(f"Successfully resized and saved: {total_processed} images")
    print(f"Corrupted files skipped: {total_corrupted}")
    print("="*30)

if __name__ == '__main__':
    process_images()