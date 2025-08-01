#!/usr/bin/env python3
"""
Script to extract unique student UUIDs from all CSV files in the analysis/processed folder.
"""

import os
import pandas as pd
from pathlib import Path

def extract_unique_student_uuids():
    """
    Extract unique student UUIDs from all CSV files in the analysis/processed folder.
    """
    # Path to the processed folder
    processed_folder = Path("analysis/processed")
    
    # Check if the folder exists
    if not processed_folder.exists():
        print(f"Error: Folder {processed_folder} does not exist.")
        return
    
    # Get all CSV files in the folder
    csv_files = list(processed_folder.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {processed_folder}")
        return
    
    # Set to store all unique student UUIDs
    all_unique_uuids = set()
    
    # Dictionary to store unique UUIDs per file
    file_uuids = {}
    
    print(f"Processing {len(csv_files)} CSV files...")
    print("-" * 50)
    
    # Process each CSV file
    for csv_file in csv_files:
        try:
            # Read the CSV file
            df = pd.read_csv(csv_file)
            
            # Check if the first column exists and is named 'student-uuid'
            if len(df.columns) > 0:
                first_col_name = df.columns[0]
                
                if first_col_name == 'student-uuid':
                    # Extract unique UUIDs from this file
                    file_unique_uuids = set(df['student-uuid'].dropna().unique())
                    
                    # Add to the overall set
                    all_unique_uuids.update(file_unique_uuids)
                    
                    # Store for this file
                    file_uuids[csv_file.name] = file_unique_uuids
                    
                    print(f"File: {csv_file.name}")
                    print(f"  - Total rows: {len(df)}")
                    print(f"  - Unique student UUIDs: {len(file_unique_uuids)}")
                    print(f"  - UUIDs: {sorted(file_unique_uuids)}")
                    print()
                else:
                    print(f"Warning: First column in {csv_file.name} is '{first_col_name}', not 'student-uuid'")
            else:
                print(f"Warning: {csv_file.name} appears to be empty or has no columns")
                
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")
    
    # Print summary
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Total files processed: {len(csv_files)}")
    print(f"Total unique student UUIDs across all files: {len(all_unique_uuids)}")
    print(f"All unique student UUIDs: {sorted(all_unique_uuids)}")
    
    # Print breakdown by file
    print("\nBreakdown by file:")
    for filename, uuids in file_uuids.items():
        print(f"  {filename}: {len(uuids)} unique UUIDs")

if __name__ == "__main__":
    extract_unique_student_uuids() 