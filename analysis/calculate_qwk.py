import pandas as pd
import numpy as np
import os
import glob
from collections import defaultdict
import statistics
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

def calculate_quadratic_weighted_kappa(y_true, y_pred, num_classes=4):
    """
    Calculate Quadratic Weighted Kappa (QWK) score.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        num_classes (int): Number of classes (0-3 scale = 4 classes)
        
    Returns:
        float: QWK score
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove any NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return np.nan
    
    # Validate score ranges
    if np.any(y_true < 0) or np.any(y_true >= num_classes) or np.any(y_pred < 0) or np.any(y_pred >= num_classes):
        print(f"Warning: Scores outside expected range [0, {num_classes-1}]. True range: [{y_true.min()}, {y_true.max()}], Pred range: [{y_pred.min()}, {y_pred.max()}]")
    
    # Calculate confusion matrix
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        confusion_matrix[int(true), int(pred)] += 1
    
    # Calculate expected matrix under independence
    row_sums = confusion_matrix.sum(axis=1)
    col_sums = confusion_matrix.sum(axis=0)
    total = confusion_matrix.sum()
    
    # Handle edge case where total is 0
    if total == 0:
        return np.nan
    
    expected_matrix = np.outer(row_sums, col_sums) / total
    
    # Calculate quadratic weights
    weights = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            weights[i, j] = ((i - j) ** 2) / ((num_classes - 1) ** 2)
    
    # Calculate QWK
    weighted_observed = np.sum(weights * confusion_matrix)
    weighted_expected = np.sum(weights * expected_matrix)
    
    # Handle edge cases
    if weighted_expected == 0:
        if weighted_observed == 0:
            return 1.0  # Perfect agreement when no disagreement is expected
        else:
            return 0.0  # No agreement when some disagreement is observed
    
    qwk = 1 - (weighted_observed / weighted_expected)
    
    return qwk

def calculate_qwk_scores(human_scores, ai_scores, score_columns, class_name):
    """
    Calculate QWK scores for each dimension and overall.
    
    Args:
        human_scores (DataFrame): Human majority vote scores
        ai_scores (dict): AI model scores
        score_columns (list): List of score column names
        class_name (str): Class name for reporting
        
    Returns:
        dict: Dictionary with QWK scores for each dimension and overall
    """
    qwk_scores = {}
    
    # Calculate QWK for each dimension
    for col in score_columns:
        human_col_scores = []
        ai_col_scores = []
        
        for _, row in human_scores.iterrows():
            student_uuid = row['student-uuid']
            
            # Get human score
            human_score = row[col]
            
            # Get AI score
            if student_uuid in ai_scores:
                ai_score = ai_scores[student_uuid][col]
                
                # Only include if both scores are not NaN
                if not (pd.isna(human_score) or pd.isna(ai_score)):
                    # Validate score ranges
                    if human_score < 0 or human_score > 3:
                        print(f"Warning: Human score {human_score} for {student_uuid} in {col} is outside expected range [0,3]")
                        continue
                    if ai_score < 1 or ai_score > 3:
                        print(f"Warning: AI score {ai_score} for {student_uuid} in {col} is outside expected range [1,3]")
                        continue
                    
                    human_col_scores.append(human_score)
                    ai_col_scores.append(ai_score)
        
        # Calculate QWK for this dimension
        if len(human_col_scores) > 0:
            qwk_score = calculate_quadratic_weighted_kappa(
                np.array(human_col_scores), 
                np.array(ai_col_scores)
            )
            qwk_scores[col] = qwk_score
        else:
            qwk_scores[col] = np.nan
    
    # Calculate overall QWK using combined data across all dimensions
    all_human_scores = []
    all_ai_scores = []
    
    for _, row in human_scores.iterrows():
        student_uuid = row['student-uuid']
        
        if student_uuid in ai_scores:
            for col in score_columns:
                human_score = row[col]
                ai_score = ai_scores[student_uuid][col]
                
                # Only include if both scores are not NaN
                if not (pd.isna(human_score) or pd.isna(ai_score)):
                    all_human_scores.append(human_score)
                    all_ai_scores.append(ai_score)
    
    # Calculate overall QWK on combined data
    if len(all_human_scores) > 0:
        qwk_scores['overall'] = calculate_quadratic_weighted_kappa(
            np.array(all_human_scores), 
            np.array(all_ai_scores)
        )
    else:
        qwk_scores['overall'] = np.nan
    
    return qwk_scores

def collect_individual_qwk_data(human_scores, ai_scores, score_columns):
    """
    Collect individual QWK data for detailed analysis.
    
    Args:
        human_scores (DataFrame): Human majority vote scores
        ai_scores (dict): AI model scores
        score_columns (list): List of score column names
        
    Returns:
        list: List of dictionaries with individual QWK data
    """
    individual_data = []
    
    for _, row in human_scores.iterrows():
        student_uuid = row['student-uuid']
        
        if student_uuid in ai_scores:
            for col in score_columns:
                human_score = row[col]
                ai_score = ai_scores[student_uuid][col]
                
                # Only include if both scores are not NaN
                if not (pd.isna(human_score) or pd.isna(ai_score)):
                    individual_data.append({
                        'student-uuid': student_uuid,
                        'dimension': col,
                        'human_score': human_score,
                        'ai_score': ai_score,
                        'score_difference': abs(human_score - ai_score),
                        'squared_difference': (human_score - ai_score) ** 2
                    })
    
    return individual_data

def analyze_score_distributions(human_scores, ai_scores, score_columns):
    """
    Analyze the distribution of scores to identify potential biases.
    
    Args:
        human_scores (DataFrame): Human majority vote scores
        ai_scores (dict): AI model scores
        score_columns (list): List of score column names
        
    Returns:
        dict: Analysis results
    """
    analysis = {}
    
    for col in score_columns:
        human_col_scores = []
        ai_col_scores = []
        
        for _, row in human_scores.iterrows():
            student_uuid = row['student-uuid']
            human_score = row[col]
            
            if student_uuid in ai_scores and not pd.isna(human_score):
                ai_score = ai_scores[student_uuid][col]
                if not pd.isna(ai_score):
                    human_col_scores.append(human_score)
                    ai_col_scores.append(ai_score)
        
        if human_col_scores and ai_col_scores:
            analysis[col] = {
                'human_mean': np.mean(human_col_scores),
                'ai_mean': np.mean(ai_col_scores),
                'human_std': np.std(human_col_scores),
                'ai_std': np.std(ai_col_scores),
                'human_range': (min(human_col_scores), max(human_col_scores)),
                'ai_range': (min(ai_col_scores), max(ai_col_scores)),
                'human_distribution': {i: human_col_scores.count(i) for i in range(4)},
                'ai_distribution': {i: ai_col_scores.count(i) for i in range(1, 4)}
            }
    
    return analysis

def main():
    """
    Main function to calculate QWK scores for all classes.
    """
    # Define paths
    human_annotated_dir = "human_annotated"
    ai_file_path = "data/llm_output_used_by_human_raters.csv"
    
    # Load human grading data
    print("Loading human grading files...")
    try:
        class_data = load_human_grading_files(human_annotated_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    if not class_data:
        print("No valid human grading data found.")
        return
    
    # Calculate majority vote scores
    print("Calculating majority vote scores...")
    majority_votes = calculate_majority_vote_scores(class_data)
    
    # Load AI scores
    print("Loading AI scores...")
    try:
        ai_scores = load_ai_scores(ai_file_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading AI scores: {e}")
        return
    
    # Define score columns
    score_columns = get_score_columns()
    
    # Calculate QWK scores for each class
    print("Calculating QWK scores...")
    qwk_results = []
    all_individual_data = []
    
    for class_name in sorted(majority_votes.keys()):
        print(f"Processing {class_name}...")
        
        human_scores = majority_votes[class_name]
        
        # Validate that we have data for this class
        if len(human_scores) == 0:
            print(f"Warning: No human scores found for {class_name}")
            continue
        
        # Calculate QWK scores
        qwk_scores = calculate_qwk_scores(human_scores, ai_scores, score_columns, class_name)
        
        # Add class name to results
        qwk_scores['class'] = class_name
        qwk_results.append(qwk_scores)
        
        # Collect individual data for detailed analysis
        individual_data = collect_individual_qwk_data(human_scores, ai_scores, score_columns)
        for item in individual_data:
            item['class'] = class_name
        all_individual_data.extend(individual_data)
    
    if not qwk_results:
        print("No QWK results calculated. Check your data.")
        return
    
    # Create results DataFrame
    results_df = pd.DataFrame(qwk_results)
    
    # Reorder columns to put 'class' first
    cols = ['class'] + [col for col in results_df.columns if col != 'class']
    results_df = results_df[cols]
    
    # Save results
    results_df.to_csv('qwk_results.csv', index=False)
    print(f"QWK results saved to qwk_results.csv")
    
    # Create detailed individual data DataFrame
    if all_individual_data:
        individual_df = pd.DataFrame(all_individual_data)
        individual_df.to_csv('qwk_individual_data.csv', index=False)
        print(f"Individual QWK data saved to qwk_individual_data.csv")
    
    # Print summary
    print("\nQWK Results Summary:")
    print("=" * 50)
    print(results_df.to_string(index=False))
    
    # Calculate overall statistics
    print("\nOverall Statistics:")
    print("=" * 30)
    for col in score_columns + ['overall']:
        # Convert to pandas Series and handle NaN values
        col_data = pd.Series(results_df[col])
        valid_scores = col_data.dropna()
        if len(valid_scores) > 0:
            mean_score = valid_scores.mean()
            std_score = valid_scores.std()
            print(f"{col}: Mean = {mean_score:.4f}, Std = {std_score:.4f}")
    
    # Analyze score distributions for the first class as an example
    if majority_votes:
        first_class = list(majority_votes.keys())[0]
        print(f"\nScore Distribution Analysis for {first_class}:")
        print("=" * 50)
        distribution_analysis = analyze_score_distributions(
            majority_votes[first_class], ai_scores, score_columns
        )
        
        for col, stats in distribution_analysis.items():
            print(f"\n{col}:")
            print(f"  Human: Mean={stats['human_mean']:.2f}, Std={stats['human_std']:.2f}, Range={stats['human_range']}")
            print(f"  AI:    Mean={stats['ai_mean']:.2f}, Std={stats['ai_std']:.2f}, Range={stats['ai_range']}")
            print(f"  Human distribution: {stats['human_distribution']}")
            print(f"  AI distribution:    {stats['ai_distribution']}")
    
    return results_df

if __name__ == "__main__":
    main() 