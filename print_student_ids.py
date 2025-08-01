#!/usr/bin/env python3
"""
Script to print all student-uuid values found in CSV files in the human_annotated folder.
This script will:
1. Go through all CSV files in the human_annotated folder
2. Extract and print all student-uuid values
3. Show statistics for each file
"""

import csv
from pathlib import Path
from collections import Counter

def extract_student_ids(file_path):
    """Extract all student-uuid values from a CSV file."""
    student_ids = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            
            # Check if student-uuid column exists
            if reader.fieldnames is None or 'student-uuid' not in reader.fieldnames:
                print(f"  ❌ Missing 'student-uuid' column. Available columns: {list(reader.fieldnames) if reader.fieldnames else []}")
                return []
            
            # Extract student IDs
            for row in reader:
                student_uuid = row.get('student-uuid')
                if student_uuid:
                    student_ids.append(student_uuid)
    
    except Exception as e:
        print(f"  ❌ Error reading file: {str(e)}")
        return []
    
    return student_ids

def main():
    """Main function to extract and print student IDs from all CSV files."""
    # Path to the human_annotated folder
    human_annotated_path = Path("analysis/human_annotated")
    
    if not human_annotated_path.exists():
        print(f"Error: Directory {human_annotated_path} does not exist!")
        return
    
    # Get all CSV files in the directory
    csv_files = list(human_annotated_path.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {human_annotated_path}")
        return
    
    print(f"Found {len(csv_files)} CSV files in {human_annotated_path}")
    print("=" * 80)
    
    all_student_ids = set()
    file_stats = {}
    
    # Process each CSV file
    for csv_file in sorted(csv_files):
        print(f"\n📁 {csv_file.name}")
        print("-" * 60)
        
        student_ids = extract_student_ids(csv_file)
        
        if student_ids:
            # Convert to integers for better sorting
            numeric_ids = [int(id_str) for id_str in student_ids if id_str.isdigit()]
            numeric_ids.sort()
            
            print(f"  📊 Total student IDs: {len(student_ids)}")
            print(f"  📈 Range: {min(numeric_ids)} - {max(numeric_ids)}")
            print(f"  🔢 Student IDs: {numeric_ids}")
            
            # Store for summary
            file_stats[csv_file.name] = {
                'count': len(student_ids),
                'ids': numeric_ids,
                'range': (min(numeric_ids), max(numeric_ids))
            }
            
            # Add to global set
            all_student_ids.update(numeric_ids)
        else:
            print(f"  ❌ No valid student IDs found")
            file_stats[csv_file.name] = {'count': 0, 'ids': [], 'range': None}
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if all_student_ids:
        all_ids_sorted = sorted(all_student_ids)
        print(f"🎯 Total unique student IDs across all files: {len(all_student_ids)}")
        print(f"📊 Range across all files: {min(all_ids_sorted)} - {max(all_ids_sorted)}")
        print(f"🔢 All unique student IDs: {all_ids_sorted}")
        
        print(f"\n📋 File-by-file breakdown:")
        for file_name, stats in file_stats.items():
            if stats['count'] > 0:
                print(f"  {file_name}: {stats['count']} IDs, range {stats['range'][0]}-{stats['range'][1]}")
            else:
                print(f"  {file_name}: No valid IDs")
    else:
        print("❌ No valid student IDs found in any files")
    
    print(f"\n📁 Total files processed: {len(csv_files)}")

if __name__ == "__main__":
    main() 