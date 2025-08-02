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

def calculate_human_average_score(human_scores, score_columns):
    """
    Calculate the average human score for each student across all score columns.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores
        score_columns (list): List of score column names
        
    Returns:
        pd.Series: Average scores for each student
    """
    average_scores = human_scores[score_columns].mean(axis=1)
    return average_scores

def split_by_ability_band(human_scores, ai_scores, score_columns):
    """
    Split students into low (≤1.5) and high (>1.5) ability bands based on human average scores.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores
        ai_scores (pd.DataFrame): AI-generated scores
        score_columns (list): List of score column names
        
    Returns:
        tuple: (low_band_data, high_band_data) where each contains (human_subset, ai_subset)
    """
    # Calculate average human scores
    human_scores = human_scores.copy()
    human_scores['average_score'] = calculate_human_average_score(human_scores, score_columns)
    
    # Split into ability bands based on average score
    # Low band: average score <= 1.5 (covers scores of 1 and below)
    # High band: average score > 1.5 (covers scores of 2 and above)
    low_band_mask = human_scores['average_score'] <= 1.5
    high_band_mask = human_scores['average_score'] > 1.5
    
    # Get student UUIDs for each band
    low_band_uuids = set(human_scores[low_band_mask]['student-uuid'])
    high_band_uuids = set(human_scores[high_band_mask]['student-uuid'])
    
    # Validate that we have students in both bands
    if len(low_band_uuids) == 0:
        print("Warning: No students in low ability band")
    if len(high_band_uuids) == 0:
        print("Warning: No students in high ability band")
    
    # Filter human and AI scores for each band
    low_human = human_scores[human_scores['student-uuid'].isin(low_band_uuids)].copy()
    high_human = human_scores[human_scores['student-uuid'].isin(high_band_uuids)].copy()
    
    low_ai = ai_scores[ai_scores['student-uuid'].isin(low_band_uuids)].copy()
    high_ai = ai_scores[ai_scores['student-uuid'].isin(high_band_uuids)].copy()
    
    return (low_human, low_ai), (high_human, high_ai)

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

def calculate_mae_for_band(human_scores, ai_scores, score_columns, band_name):
    """
    Calculate Mean Absolute Error for a specific ability band.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores for the band
        ai_scores (pd.DataFrame): AI-generated scores for the band
        score_columns (list): List of score column names
        band_name (str): Name of the ability band ("low" or "high")
        
    Returns:
        dict: Dictionary with MAE per category and overall for the band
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

def calculate_fairness_disparity(human_scores, ai_scores, score_columns, class_name):
    """
    Calculate Fairness Disparity (Δ-MAE) between low and high ability bands.
    
    Args:
        human_scores (pd.DataFrame): Human majority-vote scores
        ai_scores (pd.DataFrame): AI-generated scores
        score_columns (list): List of score column names
        class_name (str): Class name for matching
        
    Returns:
        dict: Dictionary with fairness disparity results
    """
    # Split into ability bands
    (low_human, low_ai), (high_human, high_ai) = split_by_ability_band(human_scores, ai_scores, score_columns)
    
    # Validate minimum sample sizes for meaningful analysis
    min_sample_size = 3  # Minimum students per band for reliable MAE calculation
    if len(low_human) < min_sample_size:
        print(f"Warning: Low ability band has only {len(low_human)} students (minimum {min_sample_size} recommended)")
    if len(high_human) < min_sample_size:
        print(f"Warning: High ability band has only {len(high_human)} students (minimum {min_sample_size} recommended)")
    
    # Calculate MAE for each band
    low_mae = calculate_mae_for_band(low_human, low_ai, score_columns, "low")
    high_mae = calculate_mae_for_band(high_human, high_ai, score_columns, "high")
    
    # Calculate fairness disparity (absolute difference between higher error band and lower error band)
    fairness_disparity = {}
    
    for col in score_columns + ['overall']:
        low_error = low_mae.get(col, np.nan)
        high_error = high_mae.get(col, np.nan)
        
        if pd.notna(low_error) and pd.notna(high_error):
            # Find which band has higher error
            if high_error > low_error:
                fairness_disparity[col] = high_error - low_error
                fairness_disparity[f"{col}_higher_error_band"] = "high"
            else:
                fairness_disparity[col] = low_error - high_error
                fairness_disparity[f"{col}_higher_error_band"] = "low"
        else:
            fairness_disparity[col] = np.nan
            fairness_disparity[f"{col}_higher_error_band"] = np.nan
    
    # Add band-specific MAE values to results
    for col in score_columns + ['overall']:
        fairness_disparity[f"{col}_low_band_mae"] = low_mae.get(col, np.nan)
        fairness_disparity[f"{col}_high_band_mae"] = high_mae.get(col, np.nan)
    
    # Add sample sizes
    fairness_disparity['low_band_sample_size'] = len(low_human)
    fairness_disparity['high_band_sample_size'] = len(high_human)
    
    return fairness_disparity

def main():
    """
    Main function to calculate Fairness Disparity (Δ-MAE) between ability bands.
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
    
    print("\n" + "="*80)
    print("FAIRNESS DISPARITY (Δ-MAE) ANALYSIS")
    print("="*80)
    print("Splitting dataset into ability bands:")
    print("- Low ability: Human average score ≤ 1.5")
    print("- High ability: Human average score > 1.5")
    print("="*80)
    
    # Calculate fairness disparity for each class
    class_fairness_results = {}
    
    for class_name in sorted(class_data.keys()):
        print(f"\nClass: {class_name}")
        print("-" * 50)
        
        if class_name in majority_votes and class_name in ai_scores_by_class:
            human_scores = majority_votes[class_name]
            ai_scores = ai_scores_by_class[class_name]
            
            print(f"Human scores: {len(human_scores)} students")
            print(f"AI scores: {len(ai_scores)} students")
            
            # Split into ability bands and show distribution
            (low_human, low_ai), (high_human, high_ai) = split_by_ability_band(human_scores, ai_scores, score_columns)
            
            print(f"Low ability band (≤1.5): {len(low_human)} students")
            print(f"High ability band (>1.5): {len(high_human)} students")
            
            # Calculate average score distribution
            average_scores = calculate_human_average_score(human_scores, score_columns)
            score_distribution = average_scores.value_counts().sort_index()
            print(f"Average score distribution: {dict(score_distribution)}")
            
            fairness_results = calculate_fairness_disparity(human_scores, ai_scores, score_columns, class_name)
            class_fairness_results[class_name] = fairness_results
            
            # Print results for this class
            print("\nFairness Disparity Results:")
            for col in score_columns:
                disparity = fairness_results[col]
                low_mae = fairness_results[f"{col}_low_band_mae"]
                high_mae = fairness_results[f"{col}_high_band_mae"]
                higher_band = fairness_results[f"{col}_higher_error_band"]
                
                if pd.notna(disparity):
                    print(f"{col.replace('_', ' ').title()}:")
                    print(f"  Low band MAE: {low_mae:.3f}")
                    print(f"  High band MAE: {high_mae:.3f}")
                    print(f"  Δ-MAE: {disparity:.3f} (higher error in {higher_band} band)")
                else:
                    print(f"{col.replace('_', ' ').title()}: Insufficient data")
            
            overall_disparity = fairness_results['overall']
            if pd.notna(overall_disparity):
                print(f"\nOverall Δ-MAE: {overall_disparity:.3f}")
            else:
                print("\nOverall Δ-MAE: Insufficient data")
        else:
            print("Missing data for this class")
    
    # Calculate overall fairness disparity across all classes (pooled approach)
    print(f"\n" + "="*80)
    print("OVERALL RESULTS (POOLED ACROSS ALL CLASSES)")
    print("="*80)
    
    # Collect all individual errors across all classes for each band
    all_low_errors = defaultdict(list)
    all_high_errors = defaultdict(list)
    
    for class_name in class_fairness_results.keys():
        if class_name in majority_votes and class_name in ai_scores_by_class:
            human_scores = majority_votes[class_name]
            ai_scores = ai_scores_by_class[class_name]
            
            # Split into ability bands
            (low_human, low_ai), (high_human, high_ai) = split_by_ability_band(human_scores, ai_scores, score_columns)
            
            # Collect errors for low band
            low_errors = collect_individual_errors(low_human, low_ai, score_columns)
            for col, errors in low_errors.items():
                all_low_errors[col].extend(errors)
            
            # Collect errors for high band
            high_errors = collect_individual_errors(high_human, high_ai, score_columns)
            for col, errors in high_errors.items():
                all_high_errors[col].extend(errors)
    
    # Calculate pooled MAE for each band and category
    print("\nPooled MAE by Ability Band:")
    for col in score_columns:
        low_mae = np.mean(all_low_errors[col]) if len(all_low_errors[col]) > 0 else np.nan
        high_mae = np.mean(all_high_errors[col]) if len(all_high_errors[col]) > 0 else np.nan
        
        if isinstance(low_mae, (int, float)) and isinstance(high_mae, (int, float)) and not np.isnan(low_mae) and not np.isnan(high_mae):
            disparity = abs(high_mae - low_mae)
            higher_band = "high" if high_mae > low_mae else "low"
            
            print(f"{col.replace('_', ' ').title()}:")
            print(f"  Low band MAE: {low_mae:.3f} (n={len(all_low_errors[col])})")
            print(f"  High band MAE: {high_mae:.3f} (n={len(all_high_errors[col])})")
            print(f"  Δ-MAE: {disparity:.3f} (higher error in {higher_band} band)")
        else:
            print(f"{col.replace('_', ' ').title()}: Insufficient data")
    
    # Calculate overall pooled disparity
    all_low_errors_combined = []
    all_high_errors_combined = []
    
    for errors in all_low_errors.values():
        all_low_errors_combined.extend(errors)
    for errors in all_high_errors.values():
        all_high_errors_combined.extend(errors)
    
    if len(all_low_errors_combined) > 0 and len(all_high_errors_combined) > 0:
        overall_low_mae = np.mean(all_low_errors_combined)
        overall_high_mae = np.mean(all_high_errors_combined)
        overall_disparity = abs(overall_high_mae - overall_low_mae)
        higher_band = "high" if overall_high_mae > overall_low_mae else "low"
        
        print(f"\nOverall Pooled Results:")
        print(f"  Low band MAE: {overall_low_mae:.3f} (n={len(all_low_errors_combined)})")
        print(f"  High band MAE: {overall_high_mae:.3f} (n={len(all_high_errors_combined)})")
        print(f"  Δ-MAE: {overall_disparity:.3f} (higher error in {higher_band} band)")
    else:
        print(f"\nOverall Pooled Results: Insufficient data")
    
    # Save results to CSV
    results_data = []
    for class_name, fairness_results in class_fairness_results.items():
        row = {'class': class_name}
        for col in score_columns + ['overall']:
            row[f"{col}_delta_mae"] = fairness_results.get(col, np.nan)
            row[f"{col}_higher_error_band"] = fairness_results.get(f"{col}_higher_error_band", np.nan)
            row[f"{col}_low_band_mae"] = fairness_results.get(f"{col}_low_band_mae", np.nan)
            row[f"{col}_high_band_mae"] = fairness_results.get(f"{col}_high_band_mae", np.nan)
        row['low_band_sample_size'] = fairness_results.get('low_band_sample_size', np.nan)
        row['high_band_sample_size'] = fairness_results.get('high_band_sample_size', np.nan)
        results_data.append(row)
    
    results_df = pd.DataFrame(results_data)
    results_df.to_csv('fairness_disparity_results.csv', index=False)
    print(f"\nResults saved to 'fairness_disparity_results.csv'")

if __name__ == "__main__":
    main() 