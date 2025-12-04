"""
This script processes .fif files in a given input directory by selecting
specific MEG channels and saves the reduced files to an output directory.
The primary use case is to extract and save only the desired channels
from MNE epoch files; otherwise, a lot of time is wasted loading channel
data during training.

Usage:
Run this script from the command line, providing input and output
directories as named arguments.

Example:
    python save_selected_channels.py --input_directory /path/to/input --output_directory /path/to/output --channels "A196,A197"
"""

import os
import mne
import argparse


def process_fif_files(input_directory, output_directory, selected_channels=None):
    """
    Processes .fif files in the input directory by selecting specific channels
    and saves the modified files to the output directory.

    Parameters:
    - input_directory (str): Path to the directory containing the .fif files.
    - output_directory (str): Path to the directory where output files will be saved.
    - selected_channels (list): List of channel names to retain in the processed files.

    Returns:
    None
    """
    if not selected_channels:
        print("No channels provided. Skipping file processing.")
        return

    os.makedirs(output_directory, exist_ok=True)

    fif_files = [f for f in os.listdir(input_directory) if f.endswith(".fif")]

    print(f"Found {len(fif_files)} .fif files in the directory.")

    for fif_file in fif_files:
        try:
            input_file_path = os.path.join(input_directory, fif_file)
            print(f"Reading file: {fif_file}")

            epo = mne.read_epochs(input_file_path, preload=True, verbose="ERROR")
            epo_selected = epo.pick(selected_channels)

            output_file_path = os.path.join(output_directory, fif_file)
            epo_selected.save(output_file_path, overwrite=True)

            print(f"Saved reduced file: {output_file_path}\n")

        except Exception as e:
            print(f"Error processing file {fif_file}: {e}")

    print("Processing complete.")


def main():
    parser = argparse.ArgumentParser(description="Process .fif files by selecting specific channels.")
    parser.add_argument("--input_directory", type=str, required=True, help="Directory containing the .fif files.")
    parser.add_argument("--output_directory", type=str, required=True, help="Directory to save processed .fif files.")
    parser.add_argument("--channels", type=str, default="", help="Comma-separated list of channels to select (e.g., 'A196,A197').")
    args = parser.parse_args()

    if args.channels:
        selected_channels = args.channels.split(",")
    else:
        selected_channels = []

    process_fif_files(args.input_directory, args.output_directory, selected_channels)


if __name__ == "__main__":
    main()
