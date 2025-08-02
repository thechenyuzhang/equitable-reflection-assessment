#!/usr/bin/env python3
"""
Calculate Aggregate Feedback Usefulness Q(g)

This script calculates the overall pedagogical quality of AI's narrative feedback by:
1. For each piece of AI feedback, averaging the five dimension ratings (correctness, alignment, 
   actionability, depth, empathy) on the 1-5 scale per feedback sample
2. Averaging across annotators to yield one usefulness score per sample
3. Finally averaging across all samples for a single headline number

The five dimensions are:
- correctness_score
- alignment_score  
- actionability_score
- depth_of_insight_score
- empathy_and_tone_score
"""

import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path

def load_feedback_rating_files(data_dir):
    """
    Load all feedback-rating CSV files from the human_annotated directory.
    
    Args:
        data_dir (str): Path to the human_annotated directory
        
    Returns:
        list: List of pandas DataFrames, one for each file
    """
    # Find all files with 'feedback-rating' in the filename
    pattern = os.path.join(data_dir, "*feedback-rating*.csv")
    files = glob.glob(pattern)
    
    if not files:
        raise FileNotFoundError(f"No feedback-rating files found in {data_dir}")
    
    print(f"Found {len(files)} feedback-rating files:")
    for file in files:
        print(f"  - {os.path.basename(file)}")
    
    # Load each file into a DataFrame
    dataframes = []
    for file in files:
        try:
            df = pd.read_csv(file)
            # Add source file information
            df['source_file'] = os.path.basename(file)
            df['grader'] = os.path.basename(file).split('-')[0]
            df['class'] = os.path.basename(file).split('-')[-1].replace('.csv', '')
            dataframes.append(df)
            print(f"  Loaded {len(df)} rows from {os.path.basename(file)}")
        except Exception as e:
            print(f"  Error loading {file}: {e}")
    
    return dataframes

def calculate_sample_usefulness(df):
    """
    Calculate the usefulness score for each feedback sample by averaging the five dimensions.
    
    Args:
        df (pd.DataFrame): DataFrame containing the rating data
        
    Returns:
        pd.DataFrame: DataFrame with added 'usefulness_score' column
    """
    # Define the five rating columns
    rating_columns = [
        'correctness_score',
        'alignment_score', 
        'actionability_score',
        'depth_of_insight_score',
        'empathy_and_tone_score'
    ]
    
    # Check if all required columns exist
    missing_columns = [col for col in rating_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Calculate average of the five dimensions for each sample
    df['usefulness_score'] = df[rating_columns].mean(axis=1)
    
    return df

def calculate_annotator_averages(dataframes):
    """
    Average usefulness scores across annotators for each unique feedback sample.
    
    Args:
        dataframes (list): List of DataFrames from different annotators
        
    Returns:
        pd.DataFrame: DataFrame with averaged scores per unique sample
    """
    # Combine all dataframes
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    # Group by student-uuid and calculate mean usefulness score across annotators
    # This assumes the same student-uuid represents the same feedback sample
    annotator_averages = combined_df.groupby('student-uuid')['usefulness_score'].agg([
        'mean', 'std', 'count'
    ]).reset_index()
    
    annotator_averages.columns = ['student_uuid', 'avg_usefulness_score', 'std_usefulness_score', 'num_annotators']
    
    # Add class information back
    class_info = combined_df[['student-uuid', 'class']].drop_duplicates()
    annotator_averages = annotator_averages.merge(class_info, left_on='student_uuid', right_on='student-uuid')
    
    return annotator_averages

def calculate_overall_usefulness(annotator_averages):
    """
    Calculate the overall headline usefulness score by averaging across all samples.
    
    Args:
        annotator_averages (pd.DataFrame): DataFrame with averaged scores per sample
        
    Returns:
        dict: Dictionary containing overall statistics
    """
    overall_stats = {
        'overall_usefulness_score': annotator_averages['avg_usefulness_score'].mean(),
        'overall_std': annotator_averages['avg_usefulness_score'].std(),
        'total_samples': len(annotator_averages),
        'total_annotators': annotator_averages['num_annotators'].sum()
    }
    
    # Calculate class-wise statistics
    class_stats = annotator_averages.groupby('class').agg({
        'avg_usefulness_score': ['mean', 'std', 'count'],
        'num_annotators': 'sum'
    }).round(3)
    
    class_stats.columns = ['class_usefulness_score', 'class_std', 'class_sample_count', 'class_annotator_count']
    class_stats = class_stats.reset_index()
    
    return overall_stats, class_stats

def generate_detailed_report(dataframes, annotator_averages, overall_stats, class_stats):
    """
    Generate a detailed report of the analysis.
    
    Args:
        dataframes (list): List of DataFrames from different annotators
        annotator_averages (pd.DataFrame): DataFrame with averaged scores per sample
        overall_stats (dict): Overall statistics
        class_stats (pd.DataFrame): Class-wise statistics
        
    Returns:
        str: Detailed report
    """
    report = []
    report.append("=" * 80)
    report.append("AGGREGATE FEEDBACK USEFULNESS ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Data summary
    report.append("DATA SUMMARY:")
    report.append("-" * 40)
    total_files = len(dataframes)
    total_samples = sum(len(df) for df in dataframes)
    report.append(f"Total feedback-rating files processed: {total_files}")
    report.append(f"Total feedback samples across all files: {total_samples}")
    report.append(f"Unique feedback samples: {len(annotator_averages)}")
    report.append(f"Total annotations: {overall_stats['total_annotators']}")
    report.append("")
    
    # Overall results
    report.append("OVERALL RESULTS:")
    report.append("-" * 40)
    report.append(f"Aggregate Feedback Usefulness Q(g): {overall_stats['overall_usefulness_score']:.3f}")
    report.append(f"Standard Deviation: {overall_stats['overall_std']:.3f}")
    report.append(f"95% Confidence Interval: {overall_stats['overall_usefulness_score']:.3f} ± {1.96 * overall_stats['overall_std']:.3f}")
    report.append("")
    
    # Class-wise results
    report.append("CLASS-WISE RESULTS:")
    report.append("-" * 40)
    for _, row in class_stats.iterrows():
        report.append(f"Class {row['class']}:")
        report.append(f"  Usefulness Score: {row['class_usefulness_score']:.3f}")
        report.append(f"  Standard Deviation: {row['class_std']:.3f}")
        report.append(f"  Sample Count: {row['class_sample_count']}")
        report.append(f"  Annotator Count: {row['class_annotator_count']}")
        report.append("")
    
    # Dimension analysis
    report.append("DIMENSION ANALYSIS:")
    report.append("-" * 40)
    combined_df = pd.concat(dataframes, ignore_index=True)
    dimension_columns = [
        'correctness_score', 'alignment_score', 'actionability_score', 
        'depth_of_insight_score', 'empathy_and_tone_score'
    ]
    
    for col in dimension_columns:
        mean_score = combined_df[col].mean()
        std_score = combined_df[col].std()
        report.append(f"{col.replace('_', ' ').title()}: {mean_score:.3f} ± {std_score:.3f}")
    
    report.append("")
    report.append("=" * 80)
    
    return "\n".join(report)

def save_results(annotator_averages, overall_stats, class_stats, output_dir):
    """
    Save results to CSV files.
    
    Args:
        annotator_averages (pd.DataFrame): DataFrame with averaged scores per sample
        overall_stats (dict): Overall statistics
        class_stats (pd.DataFrame): Class-wise statistics
        output_dir (str): Directory to save output files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save individual sample results
    sample_file = os.path.join(output_dir, "feedback_usefulness_individual_data.csv")
    annotator_averages.to_csv(sample_file, index=False)
    print(f"Individual sample results saved to: {sample_file}")
    
    # Save class-wise results
    class_file = os.path.join(output_dir, "feedback_usefulness_class_results.csv")
    class_stats.to_csv(class_file, index=False)
    print(f"Class-wise results saved to: {class_file}")
    
    # Save overall results
    overall_file = os.path.join(output_dir, "feedback_usefulness_results.csv")
    overall_df = pd.DataFrame([overall_stats])
    overall_df.to_csv(overall_file, index=False)
    print(f"Overall results saved to: {overall_file}")

def main():
    """
    Main function to execute the feedback usefulness analysis.
    """
    print("Starting Aggregate Feedback Usefulness Analysis...")
    print("=" * 60)
    
    # Set up paths
    script_dir = Path(__file__).parent
    data_dir = script_dir / "human_annotated"
    output_dir = script_dir
    
    try:
        # Step 1: Load all feedback-rating files
        print("\nStep 1: Loading feedback-rating files...")
        dataframes = load_feedback_rating_files(data_dir)
        
        # Step 2: Calculate usefulness score for each sample
        print("\nStep 2: Calculating usefulness scores...")
        for i, df in enumerate(dataframes):
            dataframes[i] = calculate_sample_usefulness(df)
        
        # Step 3: Average across annotators
        print("\nStep 3: Averaging across annotators...")
        annotator_averages = calculate_annotator_averages(dataframes)
        
        # Step 4: Calculate overall usefulness
        print("\nStep 4: Calculating overall usefulness...")
        overall_stats, class_stats = calculate_overall_usefulness(annotator_averages)
        
        # Step 5: Generate and display report
        print("\nStep 5: Generating report...")
        report = generate_detailed_report(dataframes, annotator_averages, overall_stats, class_stats)
        print(report)
        
        # Step 6: Save results
        print("\nStep 6: Saving results...")
        save_results(annotator_averages, overall_stats, class_stats, output_dir)
        
        print("\n" + "=" * 60)
        print("Analysis completed successfully!")
        print(f"Overall Aggregate Feedback Usefulness Q(g): {overall_stats['overall_usefulness_score']:.3f}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        raise

if __name__ == "__main__":
    main() 