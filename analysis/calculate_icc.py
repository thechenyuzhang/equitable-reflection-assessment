import pandas as pd
import numpy as np
import os
import glob
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Import shared helper functions
from grading_helpers import load_human_grading_files, calculate_majority_vote_scores, get_score_columns

def load_ai_scores(ai_file_path):
    """
    Load AI model scores from the CSV file.
    
    Args:
        ai_file_path (str): Path to the AI scores CSV file
        
    Returns:
        dict: Dictionary with student-uuid as key and AI scores as value
    """
    if not os.path.exists(ai_file_path):
        raise FileNotFoundError(f"AI scores file {ai_file_path} not found")
    
    df = pd.read_csv(ai_file_path)
    
    # Validate required columns exist
    required_columns = ['student-uuid', 'concept_understanding_score', 
                       'real_world_application_score', 'reflection_questions_score', 
                       'clarity_communication_score']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in AI scores file: {missing_columns}")
    
    # Create dictionary with student-uuid as key
    ai_scores = {}
    for _, row in df.iterrows():
        student_uuid = row['student-uuid']
        ai_scores[student_uuid] = {
            'concept_understanding_score': row['concept_understanding_score'],
            'real_world_application_score': row['real_world_application_score'],
            'reflection_questions_score': row['reflection_questions_score'],
            'clarity_communication_score': row['clarity_communication_score']
        }
    
    return ai_scores

def calculate_icc_2_1(data_matrix):
    """
    Calculate ICC (2,1) - Two-way random effects, single score, absolute agreement.
    
    ICC (2,1) formula: (MSB - MSW) / (MSB + (k-1)*MSW + k*(MSJ - MSW)/n)
    
    Where:
    - MSB = Mean Square Between (targets/reflections)
    - MSW = Mean Square Within (residual)
    - MSJ = Mean Square Judges (raters)
    - k = number of judges/raters
    - n = number of targets/reflections
    
    Args:
        data_matrix (np.array): Matrix with shape (n_targets, n_judges) where each row is a target
                               and each column is a judge/rater
        
    Returns:
        float: ICC (2,1) value
    """
    data_matrix = np.array(data_matrix)
    n_targets, n_judges = data_matrix.shape
    
    if n_targets < 2 or n_judges < 2:
        return np.nan
    
    # Remove any rows with all NaN values
    valid_rows = ~np.all(np.isnan(data_matrix), axis=1)
    if np.sum(valid_rows) < 2:
        return np.nan
    
    data_matrix = data_matrix[valid_rows]
    n_targets = data_matrix.shape[0]
    
    # Calculate grand mean (excluding NaN values)
    grand_mean = np.nanmean(data_matrix)
    
    # Calculate target means (row means)
    target_means = np.nanmean(data_matrix, axis=1)
    
    # Calculate judge means (column means)
    judge_means = np.nanmean(data_matrix, axis=0)
    
    # Calculate degrees of freedom
    df_targets = n_targets - 1
    df_judges = n_judges - 1
    df_residual = (n_targets - 1) * (n_judges - 1)
    
    # Calculate Sum of Squares
    # SS_targets (Between targets)
    ss_targets = n_judges * np.sum((target_means - grand_mean) ** 2)
    
    # SS_judges (Between judges)
    ss_judges = n_targets * np.sum((judge_means - grand_mean) ** 2)
    
    # SS_total (excluding NaN values)
    valid_mask = ~np.isnan(data_matrix)
    ss_total = np.sum(((data_matrix - grand_mean) ** 2) * valid_mask)
    
    # SS_residual (Within/Error)
    ss_residual = ss_total - ss_targets - ss_judges
    
    # Handle negative SS_residual (can happen due to rounding errors)
    if ss_residual < 0:
        ss_residual = 0
    
    # Calculate Mean Squares
    ms_targets = ss_targets / df_targets if df_targets > 0 else 0
    ms_judges = ss_judges / df_judges if df_judges > 0 else 0
    ms_residual = ss_residual / df_residual if df_residual > 0 else 0
    
    # Calculate ICC (2,1)
    numerator = ms_targets - ms_residual
    
    # Handle the case where MSJ < MSW (which can happen)
    msj_term = max(0, ms_judges - ms_residual)
    denominator = ms_targets + (n_judges - 1) * ms_residual + n_judges * msj_term / n_targets
    
    if denominator == 0:
        return np.nan
    
    icc_2_1 = numerator / denominator
    
    # ICC should be between -1 and 1, but for reliability it's typically between 0 and 1
    return max(-1, min(1, icc_2_1))

def prepare_data_for_icc(human_scores, ai_scores, score_columns, class_name):
    """
    Prepare data matrix for ICC calculation.
    
    Args:
        human_scores (dict): Dictionary with class as key and majority-vote dataframe as value
        ai_scores (dict): Dictionary with student-uuid as key and AI scores as value
        score_columns (list): List of score column names
        class_name (str): Name of the class to analyze
        
    Returns:
        dict: Dictionary with score column as key and data matrix as value
    """
    if class_name not in human_scores:
        print(f"Warning: No human scores found for {class_name}")
        return {}
    
    human_df = human_scores[class_name]
    data_matrices = {}
    
    for score_col in score_columns:
        # Get all unique student UUIDs that have both human and AI scores
        human_students = set(human_df['student-uuid'].unique())
        ai_students = set(ai_scores.keys())
        common_students = human_students.intersection(ai_students)
        
        if len(common_students) < 2:
            print(f"Warning: Insufficient common students for {score_col} in {class_name}")
            continue
        
        # Create data matrix: rows = students, columns = raters (human + AI)
        data_matrix = []
        student_list = sorted(list(common_students))
        
        for student_uuid in student_list:
            # Get human score for this student
            human_data = human_df[human_df['student-uuid'] == student_uuid]
            if human_data.empty:
                continue
                
            human_score = human_data[score_col].iloc[0]
            
            # Check if human score is valid
            if pd.isna(human_score):
                continue
            
            # Get AI score for this student
            if student_uuid not in ai_scores:
                continue
                
            ai_score = ai_scores[student_uuid][score_col]
            
            # Check if AI score is valid
            if pd.isna(ai_score):
                continue
            
            # Add both scores to the row
            data_matrix.append([human_score, ai_score])
        
        # Only include if we have at least 2 students with valid scores
        if len(data_matrix) >= 2:
            data_matrices[score_col] = np.array(data_matrix)
        else:
            print(f"Warning: Insufficient valid data for {score_col} in {class_name}")
    
    return data_matrices

def calculate_human_human_icc(class_data, score_columns, class_name):
    """
    Calculate ICC (2,1) between human raters only.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        score_columns (list): List of score column names
        class_name (str): Name of the class to analyze
        
    Returns:
        dict: Dictionary with score column as key and ICC value as value
    """
    if class_name not in class_data:
        print(f"Warning: No human scores found for {class_name}")
        return {}
    
    grader_dfs = class_data[class_name]
    
    if len(grader_dfs) < 2:
        print(f"Warning: Need at least 2 human graders for {class_name}")
        return {}
    
    icc_results = {}
    
    for score_col in score_columns:
        # Get all unique student UUIDs across all graders
        all_students = set()
        for df in grader_dfs:
            all_students.update(df['student-uuid'].unique())
        
        if len(all_students) < 2:
            print(f"Warning: Insufficient students for {score_col} in {class_name}")
            continue
        
        # Create data matrix: rows = students, columns = human graders
        data_matrix = []
        student_list = sorted(list(all_students))
        
        for student_uuid in student_list:
            student_scores = []
            for df in grader_dfs:
                student_data = df[df['student-uuid'] == student_uuid]
                if not student_data.empty:
                    score = student_data[score_col].iloc[0]
                    student_scores.append(score)
                else:
                    student_scores.append(np.nan)
            
            # Only include students with at least 2 valid scores
            valid_scores = [s for s in student_scores if not np.isnan(s)]
            if len(valid_scores) >= 2:
                data_matrix.append(student_scores)
        
        if len(data_matrix) >= 2:
            icc_value = calculate_icc_2_1(data_matrix)
            icc_results[score_col] = icc_value
        else:
            icc_results[score_col] = np.nan
    
    return icc_results

def calculate_human_ai_icc(human_scores, ai_scores, score_columns, class_name):
    """
    Calculate ICC (2,1) between human majority vote and AI scores.
    
    Args:
        human_scores (dict): Dictionary with class as key and majority-vote dataframe as value
        ai_scores (dict): Dictionary with student-uuid as key and AI scores as value
        score_columns (list): List of score column names
        class_name (str): Name of the class to analyze
        
    Returns:
        dict: Dictionary with score column as key and ICC value as value
    """
    data_matrices = prepare_data_for_icc(human_scores, ai_scores, score_columns, class_name)
    icc_results = {}
    
    for score_col, data_matrix in data_matrices.items():
        icc_value = calculate_icc_2_1(data_matrix)
        icc_results[score_col] = icc_value
    
    return icc_results

def collect_individual_icc_data(class_data, human_scores, ai_scores, score_columns):
    """
    Collect individual ICC data for detailed analysis.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        human_scores (dict): Dictionary with class as key and majority-vote dataframe as value
        ai_scores (dict): Dictionary with student-uuid as key and AI scores as value
        score_columns (list): List of score column names
        
    Returns:
        list: List of dictionaries with individual ICC data
    """
    individual_data = []
    
    for class_name in human_scores.keys():
        # Human-Human ICC
        human_human_icc = calculate_human_human_icc(class_data, score_columns, class_name)
        
        # Human-AI ICC
        human_ai_icc = calculate_human_ai_icc(human_scores, ai_scores, score_columns, class_name)
        
        for score_col in score_columns:
            data_point = {
                'class': class_name,
                'score_dimension': score_col,
                'human_human_icc': human_human_icc.get(score_col, np.nan),
                'human_ai_icc': human_ai_icc.get(score_col, np.nan)
            }
            individual_data.append(data_point)
    
    return individual_data

def analyze_icc_distributions(class_data, human_scores, ai_scores, score_columns):
    """
    Analyze distributions of ICC values across classes and dimensions.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        human_scores (dict): Dictionary with class as key and majority-vote dataframe as value
        ai_scores (dict): Dictionary with student-uuid as key and AI scores as value
        score_columns (list): List of score column names
        
    Returns:
        dict: Dictionary with analysis results
    """
    individual_data = collect_individual_icc_data(class_data, human_scores, ai_scores, score_columns)
    df = pd.DataFrame(individual_data)
    
    analysis_results = {}
    
    # Overall statistics
    analysis_results['overall_stats'] = {
        'human_human_icc_mean': df['human_human_icc'].mean(),
        'human_human_icc_std': df['human_human_icc'].std(),
        'human_ai_icc_mean': df['human_ai_icc'].mean(),
        'human_ai_icc_std': df['human_ai_icc'].std()
    }
    
    # Statistics by score dimension
    dimension_stats = {}
    for score_col in score_columns:
        dim_data = df[df['score_dimension'] == score_col]
        dimension_stats[score_col] = {
            'human_human_icc_mean': dim_data['human_human_icc'].mean(),
            'human_human_icc_std': dim_data['human_human_icc'].std(),
            'human_ai_icc_mean': dim_data['human_ai_icc'].mean(),
            'human_ai_icc_std': dim_data['human_ai_icc'].std()
        }
    analysis_results['dimension_stats'] = dimension_stats
    
    # Statistics by class
    class_stats = {}
    for class_name in human_scores.keys():
        class_data = df[df['class'] == class_name]
        class_stats[class_name] = {
            'human_human_icc_mean': class_data['human_human_icc'].mean(),
            'human_human_icc_std': class_data['human_human_icc'].std(),
            'human_ai_icc_mean': class_data['human_ai_icc'].mean(),
            'human_ai_icc_std': class_data['human_ai_icc'].std()
        }
    analysis_results['class_stats'] = class_stats
    
    return analysis_results

def validate_data_quality(class_data, human_scores, ai_scores, score_columns):
    """
    Validate data quality before ICC calculations.
    
    Args:
        class_data (dict): Dictionary with class as key and list of grader dataframes as value
        human_scores (dict): Dictionary with class as key and majority-vote dataframe as value
        ai_scores (dict): Dictionary with student-uuid as key and AI scores as value
        score_columns (list): List of score column names
        
    Returns:
        dict: Dictionary with validation results
    """
    validation_results = {}
    
    print("=== Data Quality Validation ===")
    
    # Check AI scores
    print(f"AI scores available for {len(ai_scores)} students")
    
    # Check human scores by class
    for class_name in human_scores.keys():
        print(f"\n{class_name}:")
        
        # Check majority vote data
        majority_df = human_scores[class_name]
        print(f"  Majority vote data: {len(majority_df)} students")
        
        # Check individual grader data
        if class_name in class_data:
            grader_dfs = class_data[class_name]
            print(f"  Individual graders: {len(grader_dfs)}")
            
            for i, df in enumerate(grader_dfs):
                print(f"    Grader {i+1}: {len(df)} students")
        
        # Check overlap with AI scores
        human_students = set(majority_df['student-uuid'].unique())
        ai_students = set(ai_scores.keys())
        common_students = human_students.intersection(ai_students)
        
        print(f"  Common students (human + AI): {len(common_students)}")
        
        # Check score ranges for each dimension
        for score_col in score_columns:
            human_scores_col = majority_df[score_col].dropna()
            ai_scores_col = [ai_scores[student][score_col] for student in common_students 
                           if student in ai_scores and not pd.isna(ai_scores[student][score_col])]
            
            if len(human_scores_col) > 0:
                print(f"    {score_col} - Human: {human_scores_col.min():.1f}-{human_scores_col.max():.1f} (n={len(human_scores_col)})")
            if len(ai_scores_col) > 0:
                print(f"    {score_col} - AI: {min(ai_scores_col):.1f}-{max(ai_scores_col):.1f} (n={len(ai_scores_col)})")
    
    return validation_results

def main():
    """
    Main function to calculate ICC (2,1) for all classes and dimensions.
    """
    print("Calculating ICC (2,1) for Human-Human and Human-AI reliability...")
    
    # File paths
    human_annotated_dir = "human_annotated"
    ai_file_path = "data/llm_output_used_by_human_raters.csv"
    
    try:
        # Load data
        print("Loading human grading files...")
        class_data = load_human_grading_files(human_annotated_dir)
        
        print("Calculating majority vote human scores...")
        human_scores = calculate_majority_vote_scores(class_data)
        
        print("Loading AI scores...")
        ai_scores = load_ai_scores(ai_file_path)
        
        # Get score columns
        score_columns = get_score_columns()
        
        # Validate data quality
        validate_data_quality(class_data, human_scores, ai_scores, score_columns)

        # Calculate ICC for each class
        all_results = []
        
        for class_name in human_scores.keys():
            print(f"\nAnalyzing {class_name}...")
            
            try:
                # Human-Human ICC
                human_human_icc = calculate_human_human_icc(class_data, score_columns, class_name)
                
                # Human-AI ICC
                human_ai_icc = calculate_human_ai_icc(human_scores, ai_scores, score_columns, class_name)
                
                # Store results
                for score_col in score_columns:
                    result = {
                        'class': class_name,
                        'score_dimension': score_col,
                        'human_human_icc': human_human_icc.get(score_col, np.nan),
                        'human_ai_icc': human_ai_icc.get(score_col, np.nan)
                    }
                    all_results.append(result)
                    
            except Exception as e:
                print(f"Error analyzing {class_name}: {e}")
                # Add empty results for this class
                for score_col in score_columns:
                    result = {
                        'class': class_name,
                        'score_dimension': score_col,
                        'human_human_icc': np.nan,
                        'human_ai_icc': np.nan
                    }
                    all_results.append(result)
        
        # Create results dataframe
        results_df = pd.DataFrame(all_results)
        
        # Save results
        results_df.to_csv('icc_results.csv', index=False)
        print(f"\nResults saved to icc_results.csv")
        
        # Print summary statistics
        print("\n=== ICC (2,1) Results Summary ===")
        print(f"Total comparisons: {len(results_df)}")
        
        # Filter out NaN values for statistics
        valid_human_human = results_df['human_human_icc'].dropna()
        valid_human_ai = results_df['human_ai_icc'].dropna()
        
        print(f"\nHuman-Human ICC Statistics (n={len(valid_human_human)}):")
        if len(valid_human_human) > 0:
            print(f"Mean: {valid_human_human.mean():.3f}")
            print(f"Std: {valid_human_human.std():.3f}")
            print(f"Min: {valid_human_human.min():.3f}")
            print(f"Max: {valid_human_human.max():.3f}")
        else:
            print("No valid Human-Human ICC values")
        
        print(f"\nHuman-AI ICC Statistics (n={len(valid_human_ai)}):")
        if len(valid_human_ai) > 0:
            print(f"Mean: {valid_human_ai.mean():.3f}")
            print(f"Std: {valid_human_ai.std():.3f}")
            print(f"Min: {valid_human_ai.min():.3f}")
            print(f"Max: {valid_human_ai.max():.3f}")
        else:
            print("No valid Human-AI ICC values")
        
        # Print results by dimension
        print("\n=== Results by Score Dimension ===")
        for score_col in score_columns:
            dim_data = results_df[results_df['score_dimension'] == score_col]
            valid_hh = dim_data['human_human_icc'].dropna()
            valid_ha = dim_data['human_ai_icc'].dropna()
            
            print(f"\n{score_col}:")
            if len(valid_hh) > 0:
                print(f"  Human-Human ICC: {valid_hh.mean():.3f} ± {valid_hh.std():.3f} (n={len(valid_hh)})")
            else:
                print(f"  Human-Human ICC: No valid data")
            if len(valid_ha) > 0:
                print(f"  Human-AI ICC: {valid_ha.mean():.3f} ± {valid_ha.std():.3f} (n={len(valid_ha)})")
            else:
                print(f"  Human-AI ICC: No valid data")
        
        # Collect and save individual data for detailed analysis
        print("\nCollecting individual ICC data...")
        try:
            individual_data = collect_individual_icc_data(class_data, human_scores, ai_scores, score_columns)
            individual_df = pd.DataFrame(individual_data)
            individual_df.to_csv('icc_individual_data.csv', index=False)
            print("Individual data saved to icc_individual_data.csv")
        except Exception as e:
            print(f"Error collecting individual data: {e}")
        
        # Analyze distributions
        print("\nAnalyzing ICC distributions...")
        try:
            analysis_results = analyze_icc_distributions(class_data, human_scores, ai_scores, score_columns)
            
            print("\n=== Distribution Analysis ===")
            print(f"Overall Human-Human ICC: {analysis_results['overall_stats']['human_human_icc_mean']:.3f} ± {analysis_results['overall_stats']['human_human_icc_std']:.3f}")
            print(f"Overall Human-AI ICC: {analysis_results['overall_stats']['human_ai_icc_mean']:.3f} ± {analysis_results['overall_stats']['human_ai_icc_std']:.3f}")
        except Exception as e:
            print(f"Error analyzing distributions: {e}")
        
        print("\nAnalysis complete!")
        
    except Exception as e:
        print(f"Error in main function: {e}")
        raise

if __name__ == "__main__":
    main() 