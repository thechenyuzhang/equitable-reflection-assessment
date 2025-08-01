#!/usr/bin/env python3
"""
Process a mock student reflection with token tracking.
"""

import csv
import os
import json
import tiktoken
import time
from datetime import datetime
from hybrid_feedback_system import HybridFeedbackSystem

def count_tokens(text, model="gpt-4o-mini"):
    """Count tokens in text using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except:
        # Fallback for models not in tiktoken
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

def create_mock_student_reflection():
    """Create a realistic mock student reflection for testing."""
    return """I found the concept of prompt engineering really fascinating in today's session. The idea that we can control AI behavior through carefully crafted instructions makes so much sense now. 

I think this could be really useful in my future work. For example, if I'm working on a project that needs to analyze customer feedback, I could use prompt engineering to make sure the AI focuses on specific aspects like sentiment analysis or identifying common themes. This would save a lot of time compared to manually reading through hundreds of responses.

One thing I'm still wondering about is how to handle edge cases. What happens when the AI doesn't understand the prompt as intended? And how do we know if our prompts are actually working correctly? I'd like to learn more about testing and validating prompt effectiveness.

I also noticed that the examples we looked at seemed to work better when they were very specific and included examples. The more vague prompts tended to give less useful results. This makes me think that being precise in our instructions is really important.

Overall, I'm excited to practice this more and see how it can improve my workflow. I think this skill will become increasingly valuable as AI tools become more common in different industries."""

def process_mock_reflection_with_tokens():
    """Process a mock reflection and track token consumption."""
    
    # Initialize the feedback system
    feedback_system = HybridFeedbackSystem()
    
    # Create mock reflection
    mock_reflection = create_mock_student_reflection()
    student_uuid = "mock-student-001"
    
    # Rubric context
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
    
    print("=== Mock Student Reflection Feedback with Token Tracking ===\n")
    print(f"Student UUID: {student_uuid}")
    print(f"Input reflection length: {len(mock_reflection)} characters")
    print(f"Input reflection tokens: {count_tokens(mock_reflection)}")
    print("-" * 60)
    
    # Track token consumption
    total_input_tokens = 0
    total_output_tokens = 0
    
    # Count input tokens
    total_input_tokens += count_tokens(mock_reflection)
    total_input_tokens += count_tokens(rubric_context)
    
    # Count input tokens from the initial message sent to all agents
    initial_message = f"""Please evaluate this student reflection:

Student Reflection:
{mock_reflection}

Rubric Context:
{rubric_context}

Please provide comprehensive feedback following the evaluation process."""
    total_input_tokens += count_tokens(initial_message)
    
    print(f"Initial input tokens: {total_input_tokens}")
    print("\nGenerating feedback...")
    
    # Start timing
    start_time = time.time()
    
    try:
        # Generate feedback
        result = feedback_system.generate_feedback_with_reflexion(mock_reflection, rubric_context)
        
        # End timing
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Extract and count output tokens from all agents
        feedback = result.get('feedback', '')
        total_output_tokens += count_tokens(feedback)
        
        # Count tokens in intermediate feedbacks from all agents
        intermediate_feedbacks = result.get('intermediate_feedbacks', {})
        if intermediate_feedbacks:
            # Count tokens from all messages (all agents)
            all_messages = intermediate_feedbacks.get('all_messages', [])
            for msg in all_messages:
                content = msg.get('content', '')
                total_output_tokens += count_tokens(content)
            
            # Also count tokens from individual agent feedbacks
            for agent_name, agent_feedbacks in intermediate_feedbacks.items():
                if agent_name != 'all_messages' and isinstance(agent_feedbacks, list):
                    for agent_feedback in agent_feedbacks:
                        total_output_tokens += count_tokens(agent_feedback)
        
        # Count input tokens for reflexion agent (additional agent called separately)
        reflexion_input = f"Review this feedback:\n\n{feedback}"
        total_input_tokens += count_tokens(reflexion_input)
        
        # Display results
        print("\n" + "=" * 60)
        print("FEEDBACK GENERATED")
        print("=" * 60)
        print(f"Final Feedback:\n{feedback}\n")
        
        # Display scoring information
        scoring = result.get('scoring', {})
        if scoring:
            print("SCORING:")
            print(f"  Concept Understanding: {scoring.get('concept_understanding_score', 0)}/3")
            print(f"  Real-World Application: {scoring.get('real_world_application_score', 0)}/3")
            print(f"  Reflection & Questions: {scoring.get('reflection_questions_score', 0)}/3")
            print(f"  Clarity & Communication: {scoring.get('clarity_communication_score', 0)}/3")
            print(f"  Total Score: {scoring.get('total_score', 0)}/12 ({scoring.get('percentage', 0.0)}%)")
        
        print(f"\nConfidence: {result.get('confidence', 'UNKNOWN')}")
        print(f"Reason: {result.get('reason', 'No reason provided')}")
        
        # Calculate token breakdown by agent
        agent_token_breakdown = {}
        if intermediate_feedbacks:
            for agent_name, agent_feedbacks in intermediate_feedbacks.items():
                if agent_name != 'all_messages' and isinstance(agent_feedbacks, list):
                    agent_tokens = sum(count_tokens(feedback) for feedback in agent_feedbacks)
                    agent_token_breakdown[agent_name] = agent_tokens
        
        # Performance summary
        print("\n" + "=" * 60)
        print("PERFORMANCE SUMMARY")
        print("=" * 60)
        print(f"Processing time: {processing_time:.2f} seconds")
        print(f"Input tokens: {total_input_tokens}")
        print(f"Output tokens: {total_output_tokens}")
        print(f"Total tokens: {total_input_tokens + total_output_tokens}")
        print(f"Tokens per second: {(total_input_tokens + total_output_tokens) / processing_time:.1f}")
        
        # Token breakdown by agent
        if agent_token_breakdown:
            print(f"\nToken breakdown by agent:")
            for agent_name, tokens in agent_token_breakdown.items():
                print(f"  {agent_name}: {tokens} tokens")
        
        # Cost estimation (approximate for GPT-4o-mini)
        input_cost = (total_input_tokens / 1000000) * 0.15  # $0.15 per 1M input tokens
        output_cost = (total_output_tokens / 1000000) * 0.60  # $0.60 per 1M output tokens
        total_cost = input_cost + output_cost
        
        print(f"\nEstimated cost (GPT-4o-mini):")
        print(f"  Input cost: ${input_cost:.4f}")
        print(f"  Output cost: ${output_cost:.4f}")
        print(f"  Total cost: ${total_cost:.4f}")
        
        # Save detailed log
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"mock_student_{timestamp}.txt"
        log_path = os.path.join("feedback_logs", log_filename)
        
        # Ensure logs directory exists
        os.makedirs("feedback_logs", exist_ok=True)
        
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("MOCK STUDENT REFLECTION FEEDBACK LOG\n")
            f.write("=" * 80 + "\n")
            f.write(f"Student UUID: {student_uuid}\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("ORIGINAL REFLECTION:\n")
            f.write("-" * 40 + "\n")
            f.write(mock_reflection + "\n\n")
            
            f.write("FINAL FEEDBACK:\n")
            f.write("-" * 40 + "\n")
            f.write(feedback + "\n\n")
            
            f.write("SCORING ASSESSMENT:\n")
            f.write("-" * 40 + "\n")
            if scoring:
                f.write(f"Concept Understanding: {scoring.get('concept_understanding_score', 0)}/3\n")
                f.write(f"Real-World Application: {scoring.get('real_world_application_score', 0)}/3\n")
                f.write(f"Reflection & Open Questions: {scoring.get('reflection_questions_score', 0)}/3\n")
                f.write(f"Clarity & Communication: {scoring.get('clarity_communication_score', 0)}/3\n")
                f.write(f"Total Score: {scoring.get('total_score', 0)}/12 ({scoring.get('percentage', 0.0)}%)\n\n")
            
            f.write("PERFORMANCE METRICS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Processing time: {processing_time:.2f} seconds\n")
            f.write(f"Input tokens: {total_input_tokens}\n")
            f.write(f"Output tokens: {total_output_tokens}\n")
            f.write(f"Total tokens: {total_input_tokens + total_output_tokens}\n")
            f.write(f"Tokens per second: {(total_input_tokens + total_output_tokens) / processing_time:.1f}\n")
            f.write(f"Estimated cost: ${total_cost:.4f}\n\n")
            
            # Write token breakdown by agent
            if agent_token_breakdown:
                f.write("TOKEN BREAKDOWN BY AGENT:\n")
                f.write("-" * 40 + "\n")
                for agent_name, tokens in agent_token_breakdown.items():
                    f.write(f"{agent_name}: {tokens} tokens\n")
                f.write("\n")
            
            f.write("CONFIDENCE ASSESSMENT:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Confidence: {result.get('confidence', 'UNKNOWN')}\n")
            f.write(f"Reason: {result.get('reason', 'No reason provided')}\n")
        
        print(f"\nDetailed log saved to: {log_path}")
        
        return {
            'student_uuid': student_uuid,
            'processing_time': processing_time,
            'input_tokens': total_input_tokens,
            'output_tokens': total_output_tokens,
            'total_tokens': total_input_tokens + total_output_tokens,
            'tokens_per_second': (total_input_tokens + total_output_tokens) / processing_time,
            'estimated_cost': total_cost,
            'feedback': feedback,
            'scoring': scoring,
            'confidence': result.get('confidence'),
            'agent_token_breakdown': agent_token_breakdown,
            'log_file': log_path
        }
        
    except Exception as e:
        print(f"Error processing mock reflection: {e}")
        return None

def main():
    """Main function to process mock reflection with token tracking."""
    
    print("Starting mock reflection processing with token tracking...")
    print("Make sure your OPENAI_API_KEY is set in your environment.")
    print("-" * 60)
    
    try:
        result = process_mock_reflection_with_tokens()
        
        if result:
            print("\n" + "=" * 60)
            print("PROCESSING COMPLETED SUCCESSFULLY")
            print("=" * 60)
            print(f"Processing time: {result['processing_time']:.2f} seconds")
            print(f"Total tokens consumed: {result['total_tokens']}")
            print(f"Tokens per second: {result['tokens_per_second']:.1f}")
            print(f"Estimated cost: ${result['estimated_cost']:.4f}")
            
            # Display agent token breakdown
            agent_breakdown = result.get('agent_token_breakdown')
            if agent_breakdown and isinstance(agent_breakdown, dict):
                print(f"\nToken breakdown by agent:")
                for agent_name, tokens in agent_breakdown.items():
                    print(f"  {agent_name}: {tokens} tokens")
            
            print(f"Log file: {result['log_file']}")
        else:
            print("Processing failed.")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your OPENAI_API_KEY is set in your .env file.")

if __name__ == "__main__":
    main() 