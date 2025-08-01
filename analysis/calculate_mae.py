import pandas as pd
import numpy as np
import os
import glob
from collections import defaultdict
import statistics

# Import shared helper functions
from grading_helpers import load_human_grading_files, calculate_majority_vote_scores, get_score_columns

def load_ai_scores(ai_file_path):
    """
    Load AI-generated scores from the CSV file.
    
    Args:
        ai_file_path (str): Path to the AI output CSV file
        
    Returns:
        dict: Dictionary with class as key and AI scores dataframe as value
    """
    if not os.path.exists(ai_file_path):
        raise FileNotFoundError(f"AI file {ai_file_path} not found")
    
    try:
        ai_df = pd.read_csv(ai_file_path)
    except Exception as e:
        raise Exception(f"Error reading AI file {ai_file_path}: {e}")
    
    # Validate required columns exist
    required_columns = ['student-uuid', 'concept_understanding_score', 
                       'real_world_application_score', 'reflection_questions_score', 
                       'clarity_communication_score']
    missing_columns = [col for col in required_columns if col not in ai_df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in AI file: {missing_columns}")
    
    # Extract class from student-uuid (e.g., "class1-student1" -> "class1")
    ai_df['class'] = ai_df['student-uuid'].str.extract(r'(class\d+)')
    
    # Group by class
    ai_scores_by_class = {}
    for class_name in ai_df['class'].unique():
        if pd.notna(class_name):
            class_data = ai_df[ai_df['class'] == class_name].copy()
            ai_scores_by_class[class_name] = class_data
    
    return ai_scores_by_class

def collect_individual_errors(human_scores, ai_scores, score_columns):
    """
    Collect individual errors between human and AI scores for all categories.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores
        ai_scores (pd.DataFrame): AI-generated scores
        score_columns (list): List of score column names
        
    Returns:
        dict: Dictionary with category as key and list of errors as value
    """
    individual_errors = defaultdict(list)
    
    # Convert student-uuid to string for consistent matching
    human_scores = human_scores.copy()
    ai_scores = ai_scores.copy()
    human_scores['student-uuid'] = human_scores['student-uuid'].astype(str)
    ai_scores['student-uuid'] = ai_scores['student-uuid'].astype(str)
    
    # Get sets of student UUIDs for validation
    human_uuids = set(human_scores['student-uuid'])
    ai_uuids = set(ai_scores['student-uuid'])
    
    # Check for missing matches
    missing_in_ai = human_uuids - ai_uuids
    missing_in_human = ai_uuids - human_uuids
    
    if missing_in_ai:
        print(f"Warning: {len(missing_in_ai)} human students not found in AI data: {list(missing_in_ai)[:5]}...")
    if missing_in_human:
        print(f"Warning: {len(missing_in_human)} AI students not found in human data: {list(missing_in_human)[:5]}...")
    
    for col in score_columns:
        for idx, human_row in human_scores.iterrows():
            student_uuid = human_row['student-uuid']
            
            # Find corresponding AI score
            ai_row = ai_scores[ai_scores['student-uuid'] == student_uuid]
            
            if not ai_row.empty:
                ai_score = ai_row[col].iloc[0]
                human_score = human_row[col]
                
                if pd.notna(ai_score) and pd.notna(human_score):
                    error = abs(ai_score - human_score)
                    individual_errors[col].append(error)
    
    return individual_errors

def calculate_mae(human_scores, ai_scores, score_columns, class_name):
    """
    Calculate Mean Absolute Error between human and AI scores.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores
        ai_scores (pd.DataFrame): AI-generated scores
        score_columns (list): List of score column names
        class_name (str): Class name for matching
        
    Returns:
        dict: Dictionary with MAE per category and overall
    """
    mae_results = {}
    
    # Collect individual errors using the helper function
    individual_errors = collect_individual_errors(human_scores, ai_scores, score_columns)
    
    # Calculate MAE for each category
    for col in score_columns:
        if individual_errors[col]:
            mae_results[col] = np.mean(individual_errors[col])
        else:
            mae_results[col] = np.nan
    
    # Calculate overall MAE
    all_errors = []
    for errors in individual_errors.values():
        all_errors.extend(errors)
    
    if all_errors:
        mae_results['overall'] = np.mean(all_errors)
    else:
        mae_results['overall'] = np.nan
    
    return mae_results

def main():
    """
    Main function to calculate MAE between human and AI scores.
    """
    # File paths
    human_annotated_dir = "human_annotated"
    ai_file_path = "data/llm_output_used_by_human_raters.csv"
    
    print("Loading human grading files...")
    class_data = load_human_grading_files(human_annotated_dir)
    
    print("Calculating majority-vote human scores...")
    majority_votes = calculate_majority_vote_scores(class_data)
    
    print("Loading AI scores...")
    ai_scores_by_class = load_ai_scores(ai_file_path)
    
    # Score columns to analyze
    score_columns = get_score_columns()
    
    print("\n" + "="*60)
    print("MEAN ABSOLUTE ERROR (MAE) ANALYSIS")
    print("="*60)
    
    # Calculate MAE for each class
    class_mae_results = {}
    
    for class_name in sorted(class_data.keys()):
        print(f"\nClass: {class_name}")
        print("-" * 40)
        
        if class_name in majority_votes and class_name in ai_scores_by_class:
            human_scores = majority_votes[class_name]
            ai_scores = ai_scores_by_class[class_name]
            
            print(f"Human scores: {len(human_scores)} students")
            print(f"AI scores: {len(ai_scores)} students")
            
            mae_results = calculate_mae(human_scores, ai_scores, score_columns, class_name)
            class_mae_results[class_name] = mae_results
            
            # Print results for this class
            for col in score_columns:
                mae_value = mae_results[col]
                if pd.notna(mae_value):
                    print(f"{col.replace('_', ' ').title()}: {mae_value:.3f}")
                else:
                    print(f"{col.replace('_', ' ').title()}: No data")
            
            overall_mae = mae_results['overall']
            if pd.notna(overall_mae):
                print(f"Overall MAE: {overall_mae:.3f}")
            else:
                print("Overall MAE: No data")
        else:
            print("Missing data for this class")
    
    # Calculate overall MAE across all classes (pooled approach)
    print(f"\n" + "="*60)
    print("OVERALL RESULTS (POOLED ACROSS ALL CLASSES)")
    print("="*60)
    
    # Collect all individual errors across all classes
    all_individual_errors = defaultdict(list)
    
    for class_name, mae_results in class_mae_results.items():
        if class_name in majority_votes and class_name in ai_scores_by_class:
            human_scores = majority_votes[class_name]
            ai_scores = ai_scores_by_class[class_name]
            
            # Collect individual errors using the helper function
            class_errors = collect_individual_errors(human_scores, ai_scores, score_columns)
            
            # Aggregate errors across all classes
            for col, errors in class_errors.items():
                all_individual_errors[col].extend(errors)
    
    # Calculate pooled MAE for each category
    for col in score_columns:
        if all_individual_errors[col]:
            pooled_mae = np.mean(all_individual_errors[col])
            print(f"{col.replace('_', ' ').title()}: {pooled_mae:.3f} (n={len(all_individual_errors[col])})")
        else:
            print(f"{col.replace('_', ' ').title()}: No data")
    
    # Calculate overall pooled MAE
    all_errors = []
    for errors in all_individual_errors.values():
        all_errors.extend(errors)
    
    if all_errors:
        overall_pooled_mae = np.mean(all_errors)
        print(f"Overall Pooled MAE: {overall_pooled_mae:.3f} (n={len(all_errors)})")
    else:
        print("Overall Pooled MAE: No data")
    
    # Save results to CSV
    results_data = []
    for class_name, mae_results in class_mae_results.items():
        row = {'class': class_name}
        for col in score_columns + ['overall']:
            row[col] = mae_results.get(col, np.nan)
        results_data.append(row)
    
    results_df = pd.DataFrame(results_data)
    results_df.to_csv('mae_results.csv', index=False)
    print(f"\nResults saved to 'mae_results.csv'")

if __name__ == "__main__":
    main() 