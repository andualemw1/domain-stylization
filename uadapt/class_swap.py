
import os

# Paths
label_input_folder = "/home/andualemwelabo.tulu/Experiment/yolov5/data/KITTI/oracle_test"
label_output_folder = "/home/andualemwelabo.tulu/Experiment/yolov5/data/KITTI/ora"

# Create the output folder if it doesn't exist
if not os.path.exists(label_output_folder):
    os.makedirs(label_output_folder)

# Function to swap class IDs in YOLO annotations
def swap_class_ids(input_file, output_file):
    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        for line in infile:
            parts = line.strip().split()
            if parts:  # Check if the line is not empty
                class_id = parts[0]
                if class_id == '0':
                    parts[0] = '1'
                elif class_id == '1':
                    parts[0] = '0'
                outfile.write(" ".join(parts) + "\n")

# Process each file in the input folder
for filename in os.listdir(label_input_folder):
    if filename.endswith(".txt"):  # Process only .txt files
        input_path = os.path.join(label_input_folder, filename)
        output_path = os.path.join(label_output_folder, filename)
        swap_class_ids(input_path, output_path)

print("Class ID swapping completed. Modified files saved in:", label_output_folder)

