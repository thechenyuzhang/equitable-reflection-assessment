#!/usr/bin/env python3
"""
Process student reflections from CSV and generate AI feedback.
"""

import csv
import os
import json
from datetime import datetime
from hybrid_feedback_system import HybridFeedbackSystem

def create_logs_directory():
    """Create logs directory if it doesn't exist."""
    logs_dir = "feedback_logs"
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    return logs_dir

def save_individual_log(student_uuid, reflection, result, logs_dir):
    """Save individual feedback log for a student in text format."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{student_uuid}_{timestamp}.txt"
    log_path = os.path.join(logs_dir, log_filename)
    
    with open(log_path, 'w', encoding='utf-8') as f:
        # Write header
        f.write("=" * 80 + "\n")
        f.write(f"STUDENT REFLECTION FEEDBACK LOG\n")
        f.write("=" * 80 + "\n")
        f.write(f"Student UUID: {student_uuid}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        # Write original reflection
        f.write("ORIGINAL REFLECTION:\n")
        f.write("-" * 40 + "\n")
        f.write(reflection + "\n\n")
        
        # Write final feedback
        f.write("FINAL FEEDBACK:\n")
        f.write("-" * 40 + "\n")
        f.write(result.get('feedback', 'No feedback generated') + "\n\n")
        
        # Write scoring information
        scoring = result.get('scoring', {})
        f.write("SCORING ASSESSMENT:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Concept Understanding: {scoring.get('concept_understanding_score', 0)}/3\n")
        f.write(f"Real-World Application: {scoring.get('real_world_application_score', 0)}/3\n")
        f.write(f"Reflection & Open Questions: {scoring.get('reflection_questions_score', 0)}/3\n")
        f.write(f"Clarity & Communication: {scoring.get('clarity_communication_score', 0)}/3\n")
        f.write(f"Total Score: {scoring.get('total_score', 0)}/12 ({scoring.get('percentage', 0.0)}%)\n\n")
        
        areas_for_improvement = scoring.get('areas_for_improvement', [])
        if areas_for_improvement:
            f.write("AREAS FOR IMPROVEMENT:\n")
            f.write("-" * 40 + "\n")
            for i, area in enumerate(areas_for_improvement, 1):
                f.write(f"  {i}. {area}\n")
            f.write("\n")
        
        # Write confidence assessment
        f.write("CONFIDENCE ASSESSMENT:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Confidence: {result.get('confidence', 'UNKNOWN')}\n")
        f.write(f"Reason: {result.get('reason', 'No reason provided')}\n")
        
        suggestions = result.get('suggestions', [])
        if suggestions:
            f.write("Suggestions:\n")
            for i, suggestion in enumerate(suggestions, 1):
                f.write(f"  {i}. {suggestion}\n")
        f.write("\n")
        
        # Write intermediate feedbacks
        intermediate_feedbacks = result.get('intermediate_feedbacks', {})
        if intermediate_feedbacks:
            f.write("INTERMEDIATE FEEDBACKS:\n")
            f.write("=" * 80 + "\n\n")
            
            # Write all messages in chronological order
            all_messages = intermediate_feedbacks.get('all_messages', [])
            if all_messages:
                f.write("COMPLETE CONVERSATION FLOW:\n")
                f.write("-" * 40 + "\n")
                for i, msg in enumerate(all_messages, 1):
                    agent = msg.get('agent', 'unknown')
                    content = msg.get('content', '')
                    f.write(f"[{i}] {agent.upper()}:\n")
                    f.write(content + "\n")
                    f.write("-" * 40 + "\n\n")
            
            # Write agent-specific feedbacks
            for agent_name in ['evaluator', 'equity_monitor', 'metacognitive_coach', 'aggregator']:
                agent_feedbacks = intermediate_feedbacks.get(agent_name, [])
                if agent_feedbacks:
                    f.write(f"{agent_name.upper()} FEEDBACKS:\n")
                    f.write("-" * 40 + "\n")
                    for i, feedback in enumerate(agent_feedbacks, 1):
                        f.write(f"[{i}] {feedback}\n\n")
    
    print(f"Saved log: {log_path}")
    return log_path

def process_reflections(csv_file_path, rubric_context=""):
    """Process all reflections from CSV and generate feedback."""
    
    # Initialize the feedback system
    feedback_system = HybridFeedbackSystem()
    
    # Create logs directory
    logs_dir = create_logs_directory()
    
    # Read the CSV file
    results = []
    
    with open(csv_file_path, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        
        for row in reader:
            student_uuid = row['student-uuid']
            reflection = row['reflection']
            
            print(f"\nProcessing reflection for {student_uuid}...")
            print("-" * 50)
            
            try:
                # Generate feedback
                result = feedback_system.generate_feedback_with_reflexion(reflection, rubric_context)
                
                # Save individual log
                log_path = save_individual_log(student_uuid, reflection, result, logs_dir)
                
                # Store result for CSV update
                scoring = result.get('scoring', {})
                results.append({
                    'student-uuid': student_uuid,
                    'reflection': reflection,
                    'feedback': result['feedback'],
                    'confidence': result['confidence'],
                    'reason': result['reason'],
                    'suggestions': result.get('suggestions', ''),
                    'concept_understanding_score': scoring.get('concept_understanding_score', 0),
                    'real_world_application_score': scoring.get('real_world_application_score', 0),
                    'reflection_questions_score': scoring.get('reflection_questions_score', 0),
                    'clarity_communication_score': scoring.get('clarity_communication_score', 0),
                    'total_score': scoring.get('total_score', 0),
                    'percentage': scoring.get('percentage', 0.0),
                    'areas_for_improvement': '; '.join(scoring.get('areas_for_improvement', [])),
                    'log_file': log_path
                })
                
                print(f"✓ Generated feedback for {student_uuid}")
                print(f"Confidence: {result['confidence']}")
                print(f"Reason: {result['reason']}")
                
                # Display scoring information
                scoring = result.get('scoring', {})
                if scoring:
                    print(f"Score: {scoring.get('total_score', 0)}/12 ({scoring.get('percentage', 0.0)}%)")
                    print(f"  - Concept: {scoring.get('concept_understanding_score', 0)}/3")
                    print(f"  - Application: {scoring.get('real_world_application_score', 0)}/3")
                    print(f"  - Reflection: {scoring.get('reflection_questions_score', 0)}/3")
                    print(f"  - Clarity: {scoring.get('clarity_communication_score', 0)}/3")
                
            except Exception as e:
                print(f"✗ Error processing {student_uuid}: {e}")
                # Add error entry to results
                results.append({
                    'student-uuid': student_uuid,
                    'reflection': reflection,
                    'feedback': f"Error: {str(e)}",
                    'confidence': 'ERROR',
                    'reason': 'Processing failed',
                    'suggestions': '',
                    'concept_understanding_score': 0,
                    'real_world_application_score': 0,
                    'reflection_questions_score': 0,
                    'clarity_communication_score': 0,
                    'total_score': 0,
                    'percentage': 0.0,
                    'areas_for_improvement': '',
                    'log_file': ''
                })
    
    return results

def update_csv_with_feedback(original_csv_path, results, output_csv_path):
    """Update CSV with feedback results."""
    
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as file:
        fieldnames = [
            'student-uuid', 'reflection', 'feedback', 'confidence', 'reason', 'suggestions',
            'concept_understanding_score', 'real_world_application_score', 'reflection_questions_score',
            'clarity_communication_score', 'total_score', 'percentage', 'areas_for_improvement', 'log_file'
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        
        writer.writeheader()
        for result in results:
            writer.writerow(result)
    
    print(f"\nUpdated CSV saved to: {output_csv_path}")

def main():
    """Main function to process reflections."""
    
    # File paths
    input_csv = "student-reflections.csv"
    output_csv = "student-reflections-with-feedback.csv"
    
    # Actual rubric context
    rubric_context = """
    Assessment Rubric:
    
    Concept Understanding (25%)
    How well does the student explain the key technique covered in this session?
    3 – Excellent: Accurate, nuanced, in own words
    2 – Good: Mostly clear with minor gaps
    1 – Developing: Partial or confused explanation
    0 – Missing or off-topic
    
    Real-World Application (25%)
    How effectively does the student apply the concept to a real-world scenario?
    3 – Excellent: Specific, thoughtful application
    2 – Good: Reasonable, somewhat generic
    1 – Developing: Vague or unrealistic
    0 – No application
    
    Reflection & Open Questions (25%)
    Does the reflection raise meaningful questions, concerns, or insights?
    3 – Excellent: Insightful reflection or challenge
    2 – Good: Identifies a challenge or question
    1 – Developing: Surface-level or unclear
    0 – No reflection or critical thinking shown
    
    Clarity & Communication (25%)
    Is the writing clear, well-structured, and coherent?
    3 – Excellent: Clear, logical, polished
    2 – Good: Minor grammar or organization issues
    1 – Developing: Hard to follow
    0 – Incoherent or unreadable
    """
    
    print("=== Student Reflection Feedback Processing System ===\n")
    print(f"Input CSV: {input_csv}")
    print(f"Output CSV: {output_csv}")
    print(f"Logs directory: feedback_logs/")
    print("-" * 60)
    
    try:
        # Process all reflections
        results = process_reflections(input_csv, rubric_context)
        
        # Update CSV with results
        update_csv_with_feedback(input_csv, results, output_csv)
        
        # Summary
        total_reflections = len(results)
        successful = sum(1 for r in results if r['confidence'] != 'ERROR')
        failed = total_reflections - successful
        
        # Calculate scoring statistics
        successful_results = [r for r in results if r['confidence'] != 'ERROR']
        if successful_results:
            avg_total_score = sum(r['total_score'] for r in successful_results) / len(successful_results)
            avg_percentage = sum(r['percentage'] for r in successful_results) / len(successful_results)
            avg_concept = sum(r['concept_understanding_score'] for r in successful_results) / len(successful_results)
            avg_application = sum(r['real_world_application_score'] for r in successful_results) / len(successful_results)
            avg_reflection = sum(r['reflection_questions_score'] for r in successful_results) / len(successful_results)
            avg_clarity = sum(r['clarity_communication_score'] for r in successful_results) / len(successful_results)
        else:
            avg_total_score = avg_percentage = avg_concept = avg_application = avg_reflection = avg_clarity = 0
        
        print("\n" + "=" * 60)
        print("PROCESSING SUMMARY")
        print("=" * 60)
        print(f"Total reflections processed: {total_reflections}")
        print(f"Successful feedback generated: {successful}")
        print(f"Failed: {failed}")
        print(f"Individual logs saved in: feedback_logs/")
        print(f"Updated CSV: {output_csv}")
        
        if successful_results:
            print("\n" + "=" * 60)
            print("SCORING STATISTICS")
            print("=" * 60)
            print(f"Average Total Score: {avg_total_score:.1f}/12")
            print(f"Average Percentage: {avg_percentage:.1f}%")
            print(f"Average Concept Understanding: {avg_concept:.1f}/3")
            print(f"Average Real-World Application: {avg_application:.1f}/3")
            print(f"Average Reflection & Questions: {avg_reflection:.1f}/3")
            print(f"Average Clarity & Communication: {avg_clarity:.1f}/3")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your OPENAI_API_KEY is set in your .env file.")

if __name__ == "__main__":
    main() 