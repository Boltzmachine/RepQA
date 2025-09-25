import os
import shutil

def copy_txt_files(source_path, destination_path):
    """
    Recursively searches for all .txt files in the source_path and copies them to the destination_path.
    
    :param source_path: The root directory to search for .txt files.
    :param destination_path: The directory where .txt files should be copied.
    """
    if not os.path.exists(destination_path):
        os.makedirs(destination_path)
    
    for root, _, files in os.walk(source_path):
        for file in files:
            if file.endswith(".txt"):
                source_file = os.path.join(root, file)
                destination_file = os.path.join(destination_path, file)
                
                # Ensure unique filenames if duplicates exist
                counter = 1
                while os.path.exists(destination_file):
                    name, ext = os.path.splitext(file)
                    destination_file = os.path.join(destination_path, f"{name}_{counter}{ext}")
                    counter += 1
                
                shutil.copy2(source_file, destination_file)
                print(f"Copied: {source_file} -> {destination_file}")
    
    print("All .txt files have been copied successfully.")

# Example usage
copy_txt_files("data/pretrain", "data/all_txt")