#!/usr/bin/env python3
"""
Script to check all CSV files in the human_annotated folder and validate student-uuid values.
This script will:
1. Go through all CSV files in the human_annotated folder
2. Check if the student-uuid column exists
3. Validate that all student-uuid values are numeric (digits only)
4. Report any files with issues
"""

import os
import csv
import re
from pathlib import Path

def is_numeric_digits(value):
    """Check if a value contains only numeric digits."""
    if value is None:
        return False
    # Convert to string and check if it's only digits
    return str(value).isdigit()

def check_csv_file(file_path):
    """Check a single CSV file for student-uuid issues."""
    issues = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            
            # Check if student-uuid column exists
            if reader.fieldnames is None or 'student-uuid' not in reader.fieldnames:
                available_columns = list(reader.fieldnames) if reader.fieldnames else []
                issues.append(f"Missing 'student-uuid' column. Available columns: {available_columns}")
                return issues
            
            # Check each row
            for row_num, row in enumerate(reader, start=2):  # Start at 2 because row 1 is header
                student_uuid = row.get('student-uuid')
                
                if student_uuid is None:
                    issues.append(f"Row {row_num}: student-uuid is None/empty")
                elif not is_numeric_digits(student_uuid):
                    issues.append(f"Row {row_num}: student-uuid '{student_uuid}' is not numeric digits")
    
    except Exception as e:
        issues.append(f"Error reading file: {str(e)}")
    
    return issues

def main():
    """Main function to check all CSV files in human_annotated folder."""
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
    print("=" * 60)
    
    files_with_issues = []
    total_issues = 0
    
    # Check each CSV file
    for csv_file in sorted(csv_files):
        print(f"\nChecking: {csv_file.name}")
        issues = check_csv_file(csv_file)
        
        if issues:
            files_with_issues.append(csv_file.name)
            total_issues += len(issues)
            print(f"  ❌ Found {len(issues)} issue(s):")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print(f"  ✅ No issues found")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if files_with_issues:
        print(f"❌ Found issues in {len(files_with_issues)} file(s):")
        for file_name in files_with_issues:
            print(f"  - {file_name}")
        print(f"\nTotal issues found: {total_issues}")
    else:
        print("✅ All files passed validation!")
        print("All student-uuid values are numeric digits.")
    
    print(f"\nTotal files checked: {len(csv_files)}")

if __name__ == "__main__":
    main() 