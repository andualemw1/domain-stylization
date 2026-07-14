
import os

def delete_txt_files(folder_path):
    """
    Deletes all .txt files from the specified folder.
    
    Args:
        folder_path (str): Path to the folder containing .txt files.
    """
    if not os.path.exists(folder_path):
        print(f"The specified folder does not exist: {folder_path}")
        return

    txt_files = [file for file in os.listdir(folder_path) if file.endswith('.txt')]
    
    if not txt_files:
        print("No .txt files found in the specified folder.")
        return

    for file in txt_files:
        file_path = os.path.join(folder_path, file)
        try:
            os.remove(file_path)
            print(f"Deleted: {file_path}")
        except Exception as e:
            print(f"Failed to delete {file_path}: {e}")

# Specify the folder containing the annotation files
folder_path = "/home/andualemwelabo.tulu/Experiment/yolov5/data/Cityscapes/val"  # Replace with your folder path

# Run the script
delete_txt_files(folder_path)
