#!/usr/bin/env python3
"""
Script to process CSV files in the human_annotated folder and update student-uuid column.
For each CSV file, extracts the class number from the filename and updates the student-uuid
column to follow the format: {class_name_from_file_name}-student{student-uuid}
"""

import os
import pandas as pd
import re
from pathlib import Path

def extract_class_number(filename):
    """
    Extract class number from filename like 'grader1-grading-class1.csv'
    Returns the class number (e.g., 'class1', 'class6', 'class12')
    """
    # Pattern to match class number in filename
    pattern = r'class(\d+)'
    match = re.search(pattern, filename)
    if match:
        class_num = match.group(1)
        return f"class{class_num}"
    else:
        raise ValueError(f"Could not extract class number from filename: {filename}")

def process_csv_file(file_path, output_dir):
    """
    Process a single CSV file and update the student-uuid column
    """
    try:
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        # Check if student-uuid column exists
        if 'student-uuid' not in df.columns:
            print(f"Warning: No 'student-uuid' column found in {file_path}")
            return False
        
        # Extract class name from filename
        filename = os.path.basename(file_path)
        class_name = extract_class_number(filename)
        
        # Update student-uuid column
        # Convert student-uuid to string and format as {class_name}-student{student-uuid}
        df['student-uuid'] = df['student-uuid'].astype(str).apply(
            lambda x: f"{class_name}-student{x}"
        )
        
        # Create output path in the processed directory
        output_path = output_dir / filename
        
        # Save the updated CSV file to the processed directory
        df.to_csv(output_path, index=False)
        
        print(f"✓ Processed {filename}: Updated {len(df)} student IDs to format '{class_name}-student{{id}}'")
        print(f"  Saved to: {output_path}")
        return True
        
    except Exception as e:
        print(f"✗ Error processing {file_path}: {str(e)}")
        return False

def main():
    """
    Main function to process all CSV files in the human_annotated folder
    """
    # Path to the human_annotated folder
    human_annotated_dir = Path("analysis/human_annotated")
    
    # Path to the processed folder
    processed_dir = Path("analysis/processed")
    
    # Check if source directory exists
    if not human_annotated_dir.exists():
        print(f"Error: Directory {human_annotated_dir} does not exist")
        return
    
    # Create processed directory if it doesn't exist
    processed_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {processed_dir}")
    
    # Find all CSV files in the directory
    csv_files = list(human_annotated_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {human_annotated_dir}")
        return
    
    print(f"Found {len(csv_files)} CSV files to process:")
    for file in csv_files:
        print(f"  - {file.name}")
    
    print("\nProcessing files...")
    
    # Process each CSV file
    successful = 0
    failed = 0
    
    for csv_file in csv_files:
        if process_csv_file(csv_file, processed_dir):
            successful += 1
        else:
            failed += 1
    
    print(f"\nProcessing complete!")
    print(f"✓ Successfully processed: {successful} files")
    print(f"✗ Failed to process: {failed} files")
    print(f"Processed files saved to: {processed_dir}")

if __name__ == "__main__":
    main() 