

import os
import cv2

def read_yolo_annotations(file_path):
    annotations = []
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            annotations.append((class_id, x_center, y_center, width, height))
    return annotations

def save_yolo_annotations(file_path, annotations):
    with open(file_path, 'w') as file:
        for ann in annotations:
            file.write(f"{ann[0]} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n")

def center_crop_and_adjust_annotations(image, annotations, target_size=640):
    h, w, _ = image.shape
    crop_size = min(h, w)
    crop_top = (h - crop_size) // 2
    crop_left = (w - crop_size) // 2

    # Crop and resize the image
    cropped_image = image[crop_top:crop_top + crop_size, crop_left:crop_left + crop_size]
    resized_image = cv2.resize(cropped_image, (target_size, target_size))

    new_annotations = []
    for ann in annotations:
        class_id, x_center, y_center, width, height = ann

        # Convert YOLO format to pixel coordinates
        x_center_pixel = x_center * w
        y_center_pixel = y_center * h
        width_pixel = width * w
        height_pixel = height * h

        # Adjust coordinates for cropping
        x_center_pixel -= crop_left
        y_center_pixel -= crop_top

        # Skip boxes that are out of bounds after cropping
        if (x_center_pixel - width_pixel / 2 < 0 or 
            y_center_pixel - height_pixel / 2 < 0 or 
            x_center_pixel + width_pixel / 2 > crop_size or 
            y_center_pixel + height_pixel / 2 > crop_size):
            continue

        # Scale coordinates to the new size
        x_center_new = x_center_pixel / crop_size
        y_center_new = y_center_pixel / crop_size
        width_new = width_pixel / crop_size
        height_new = height_pixel / crop_size

        # Ensure normalized coordinates remain within bounds
        if 0 <= x_center_new <= 1 and 0 <= y_center_new <= 1:
            new_annotations.append((class_id, x_center_new, y_center_new, width_new, height_new))

    return resized_image, new_annotations

def process_dataset(folder_path, output_folder, target_size=640):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for file_name in os.listdir(folder_path):
        if file_name.endswith('.png') or file_name.endswith('.jpg'):
            image_path = os.path.join(folder_path, file_name)
            annotation_path = os.path.join(folder_path, file_name.replace('.png', '.txt').replace('.jpg', '.txt'))

            if not os.path.exists(annotation_path):
                continue

            # Read image and annotations
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            annotations = read_yolo_annotations(annotation_path)

            # Center crop and adjust annotations
            cropped_image, adjusted_annotations = center_crop_and_adjust_annotations(image, annotations, target_size)

            # Save processed image and annotations
            output_image_path = os.path.join(output_folder, file_name)
            output_annotation_path = os.path.join(output_folder, file_name.replace('.png', '.txt').replace('.jpg', '.txt'))

            cv2.imwrite(output_image_path, cv2.cvtColor(cropped_image, cv2.COLOR_RGB2BGR))
            save_yolo_annotations(output_annotation_path, adjusted_annotations)

            print(f"Processed {file_name}")

# Paths to your dataset folder and output folder
input_folder = '/home/andualemwelabo.tulu/Experiment/yolov5/data/KITTI/val'
output_folder = '/home/andualemwelabo.tulu/Experiment/yolov5/data/KITTI/val_x'

# Process the dataset
process_dataset(input_folder, output_folder)



