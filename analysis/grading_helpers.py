import pandas as pd
import numpy as np
import os
import glob
from collections import defaultdict
import statistics
import warnings
warnings.filterwarnings('ignore')

def load_human_grading_files(human_annotated_dir):
    """
    Load all human grading files and organize them by class and grader.
    
    Args:
        human_annotated_dir (str): Path to the human_annotated directory
        
    Returns:
        dict: Dictionary with class as key and list of grader dataframes as value
    """
    if not os.path.exists(human_annotated_dir):
        raise FileNotFoundError(f"Directory {human_annotated_dir} not found")
    
    grading_files = glob.glob(os.path.join(human_annotated_dir, "*grading*.csv"))
    
    if not grading_files:
        raise FileNotFoundError(f"No grading files found in {human_annotated_dir}")
    
    class_data = defaultdict(list)
    
    for file_path in grading_files:
        try:
            # Extract class and grader info from filename
            filename = os.path.basename(file_path)
            parts = filename.split('-')
            
            if len(parts) >= 3:
                grader = parts[0]  # grader1, grader2, grader3
                task_type = parts[1]  # grading
                class_info = parts[2].replace('.csv', '')  # class1, class6, class12
                
                # Load the CSV file
                df = pd.read_csv(file_path)
                
                # Validate required columns exist
                required_columns = ['student-uuid', 'reflection', 'concept_understanding_score', 
                                  'real_world_application_score', 'reflection_questions_score', 
                                  'clarity_communication_score']
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    print(f"Warning: Missing columns in {filename}: {missing_columns}")
                    continue
                
                # Add metadata columns
                df['grader'] = grader
                df['class'] = class_info
                
                class_data[class_info].append(df)
            else:
                print(f"Warning: Skipping {filename} - unexpected filename format")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    return class_data

def calculate_majority_vote_scores(class_data, verbose=True):
    """
    Calculate majority-vote human scores for each reflection and dimension.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        verbose (bool): Whether to print warning messages
        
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
        
        # Group by student-uuid and calculate majority vote for each score column
        majority_vote_data = []
        
        for student_uuid in combined_df['student-uuid'].unique():
            student_data = combined_df[combined_df['student-uuid'] == student_uuid]
            
            # Get the reflection text (should be the same across graders)
            reflection = student_data['reflection'].iloc[0]
            
            # Calculate majority vote for each score column
            majority_scores = {}
            for col in score_columns:
                scores = student_data[col].dropna().tolist()
                if len(scores) >= 2:  # Need at least 2 scores for majority
                    # Use mode (most common score) as majority vote
                    try:
                        majority_scores[col] = statistics.mode(scores)
                    except statistics.StatisticsError:
                        # If no unique mode (tie), use median as fallback
                        majority_scores[col] = statistics.median(scores)
                        if verbose:
                            print(f"Warning: No clear majority for {student_uuid} in {col}, using median: {majority_scores[col]}")
                elif len(scores) == 1:
                    majority_scores[col] = scores[0]
                    if verbose:
                        print(f"Warning: Only one grader scored {student_uuid} in {col}: {scores[0]}")
                else:
                    majority_scores[col] = None
                    if verbose:
                        print(f"Warning: No scores available for {student_uuid} in {col}")
            
            majority_vote_data.append({
                'student-uuid': student_uuid,
                'reflection': reflection,
                **majority_scores
            })
        
        majority_votes[class_name] = pd.DataFrame(majority_vote_data)
    
    return majority_votes

def get_score_columns():
    """
    Get the list of score column names.
    
    Returns:
        list: List of score column names
    """
    return [
        'concept_understanding_score',
        'real_world_application_score', 
        'reflection_questions_score',
        'clarity_communication_score'
    ] 