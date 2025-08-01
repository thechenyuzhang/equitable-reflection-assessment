import pandas as pd
import numpy as np
import os
import glob
from collections import defaultdict
import statistics

def load_human_grading_files(human_annotated_dir):
    """
    Load all human grading files and organize them by class and grader.
    
    Args:
        human_annotated_dir (str): Path to the human_annotated directory
        
    Returns:
        dict: Dictionary with class as key and list of grader dataframes as value
    """
    grading_files = glob.glob(os.path.join(human_annotated_dir, "*grading*.csv"))
    
    class_data = defaultdict(list)
    
    for file_path in grading_files:
        # Extract class and grader info from filename
        filename = os.path.basename(file_path)
        parts = filename.split('-')
        
        if len(parts) >= 3:
            grader = parts[0]  # grader1, grader2, grader3
            task_type = parts[1]  # grading
            class_info = parts[2].replace('.csv', '')  # class1, class6, class12
            
            # Load the CSV file
            df = pd.read_csv(file_path)
            

            
            # Add metadata columns
            df['grader'] = grader
            df['class'] = class_info
            
            class_data[class_info].append(df)
    
    return class_data

def calculate_majority_vote_scores(class_data):
    """
    Calculate majority-vote human scores for each reflection and dimension.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        
    Returns:
        dict: Dictionary with class as key and majority-vote dataframe as value
    """
    majority_votes = {}
    
    score_columns = [
        'concept_understanding_score',
        'real_world_application_score', 
        'reflection_questions_score',
        'clarity_communication_score'
    ]
    
    for class_name, grader_dfs in class_data.items():
        # Combine all grader data for this class
        combined_df = pd.concat(grader_dfs, ignore_index=True)
        
        # Group by student_id and calculate majority vote for each score column
        majority_vote_data = []
        
        for student_id in combined_df['student_id'].unique():
            student_data = combined_df[combined_df['student_id'] == student_id]
            
            # Get the reflection text (should be the same across graders)
            reflection = student_data['reflection'].iloc[0]
            

            
            # Calculate majority vote for each score column
            majority_scores = {}
            for col in score_columns:
                scores = student_data[col].dropna().tolist()
                if len(scores) >= 2:  # Need at least 2 scores for majority
                    # Use mode (most frequent value) as majority vote
                    try:
                        majority_score = statistics.mode(scores)
                    except statistics.StatisticsError:
                        # If no clear mode (e.g., [1,2,3]), use median
                        majority_score = statistics.median(scores)
                    majority_scores[col] = majority_score
                elif len(scores) == 1:
                    # Only one grader scored this
                    majority_scores[col] = scores[0]
                else:
                    # No scores available
                    majority_scores[col] = np.nan
            
            majority_vote_data.append({
                'student_id': student_id,
                'reflection': reflection,
                **majority_scores
            })
            

        
        majority_votes[class_name] = pd.DataFrame(majority_vote_data)
        

    
    return majority_votes

def load_ai_scores(ai_file_path):
    """
    Load AI-generated scores from the CSV file.
    
    Args:
        ai_file_path (str): Path to the AI output CSV file
        
    Returns:
        dict: Dictionary with class as key and AI scores dataframe as value
    """
    ai_df = pd.read_csv(ai_file_path)
    
    # Extract class from student-uuid (e.g., "class1-student1" -> "class1")
    ai_df['class'] = ai_df['student-uuid'].str.extract(r'(class\d+)')
    
    # Group by class
    ai_scores_by_class = {}
    for class_name in ai_df['class'].unique():
        if pd.notna(class_name):
            class_data = ai_df[ai_df['class'] == class_name].copy()
            ai_scores_by_class[class_name] = class_data
    
    return ai_scores_by_class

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
    all_errors = []
    
    for col in score_columns:
        errors = []
        
        # Match human and AI scores by constructing the student-uuid
        for idx, human_row in human_scores.iterrows():
            student_id = human_row['student_id']
            
            # Debug: Check what student_id we're getting
            print(f"Processing student_id: {student_id} (type: {type(student_id)})")
            
            # Construct the AI student-uuid: class_name + "-student" + student_id
            ai_student_uuid = f"{class_name}-student{student_id}"
            print(f"ai_student_uuid: {ai_student_uuid}")
            
            # Find corresponding AI score
            ai_row = ai_scores[ai_scores['student-uuid'] == ai_student_uuid]
            
            if not ai_row.empty:
                ai_score = ai_row[col].iloc[0]
                human_score = human_row[col]
                
                if pd.notna(ai_score) and pd.notna(human_score):
                    error = abs(ai_score - human_score)
                    errors.append(error)
                    all_errors.append(error)
        
        if errors:
            mae_results[col] = np.mean(errors)
        else:
            mae_results[col] = np.nan
    
    # Calculate overall MAE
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
    score_columns = [
        'concept_understanding_score',
        'real_world_application_score', 
        'reflection_questions_score',
        'clarity_communication_score'
    ]
    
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
            
            # Collect individual errors using the same matching logic
            for col in score_columns:
                for idx, human_row in human_scores.iterrows():
                    student_id = human_row['student_id']
                    
                    # Construct the AI student-uuid: class_name + "-student" + student_id
                    ai_student_uuid = f"{class_name}-student{student_id}"
                    
                    # Find corresponding AI score
                    ai_row = ai_scores[ai_scores['student-uuid'] == ai_student_uuid]
                    
                    if not ai_row.empty:
                        ai_score = ai_row[col].iloc[0]
                        human_score = human_row[col]
                        
                        if pd.notna(ai_score) and pd.notna(human_score):
                            error = abs(ai_score - human_score)
                            all_individual_errors[col].append(error)
    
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