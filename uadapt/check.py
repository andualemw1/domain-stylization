

import cv2
import matplotlib.pyplot as plt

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

def yolo_to_pixel_coordinates(yolo_annotations, image_width, image_height):
    pixel_annotations = []
    for annotation in yolo_annotations:
        class_id, x_center, y_center, width, height = annotation
        x_center_pixel = x_center * image_width
        y_center_pixel = y_center * image_height
        width_pixel = width * image_width
        height_pixel = height * image_height
        pixel_annotations.append((class_id, x_center_pixel, y_center_pixel, width_pixel, height_pixel))
    return pixel_annotations

def adjust_annotations_for_cropping(pixel_annotations, crop_x, crop_y, crop_width, crop_height):
    cropped_annotations = []
    for ann in pixel_annotations:
        class_id, x_center, y_center, width, height = ann
        new_x_center = x_center - crop_x
        new_y_center = y_center - crop_y
        if (0 <= new_x_center - width / 2 < crop_width) and (0 <= new_y_center - height / 2 < crop_height):
            cropped_annotations.append((class_id, new_x_center, new_y_center, width, height))
    return cropped_annotations

def center_crop(image, crop_width, crop_height):
    image_height, image_width, _ = image.shape
    crop_x = (image_width - crop_width) // 2
    crop_y = (image_height - crop_height) // 2
    cropped_image = image[crop_y:crop_y+crop_height, crop_x:crop_x+crop_width]
    return cropped_image, crop_x, crop_y

# Example YOLO annotations file
annotation_file_path = '/home/andualemwelabo.tulu/Experiment/yolov5/data/Cityscapes/train_x/aachen_000001_000019_leftImg8bit.txt'  # Replace with your .txt file path

# Load the image
image_path = '/home/andualemwelabo.tulu/Experiment/yolov5/data/Cityscapes/train_x/aachen_000001_000019_leftImg8bit.png'  # Replace with your image path
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Read YOLO annotations from file
image_height, image_width, _ = image.shape
yolo_annotations = read_yolo_annotations(annotation_file_path)

# Convert YOLO annotations to pixel coordinates
pixel_annotations = yolo_to_pixel_coordinates(yolo_annotations, image_width, image_height)

# Define crop dimensions
crop_width = 640 # 640  # Replace with your desired crop width
crop_height = 640 # 640  # Replace with your desired crop height

# Perform center cropping
cropped_image, crop_x, crop_y = center_crop(image, crop_width, crop_height)

# Adjust annotations for the cropped image
cropped_annotations = adjust_annotations_for_cropping(pixel_annotations, crop_x, crop_y, crop_width, crop_height)

# Plot bounding boxes on the cropped image
for ann in cropped_annotations:
    class_id, x_center, y_center, width, height = ann
    top_left_x = int(x_center - width / 2)
    top_left_y = int(y_center - height / 2)
    bottom_right_x = int(x_center + width / 2)
    bottom_right_y = int(y_center + height / 2)
    # Draw the bounding box
    cv2.rectangle(cropped_image, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), (255, 0, 0), 2)

# Display the cropped image with bounding boxes
plt.imshow(cropped_image)
plt.axis('off')
plt.show()


