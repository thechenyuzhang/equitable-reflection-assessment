import os
import time
import json
import csv
from typing import Dict, List, Any
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class DirectScoringSystem:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.3, max_tokens: int = 800):
        """Initialize the direct scoring system using OpenAI API."""
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Evaluator prompt (same as in hybrid_feedback_system.py)
        self.evaluator_prompt = """You are an evaluator providing comprehensive assessment and feedback on student reflections. 

For each reflection, you must:
1. Score each rubric category (0-3 points):
   - Concept Understanding (25%): How well does the student explain the key technique?
   - Real-World Application (25%): How effectively does the student apply the concept?
   - Reflection & Open Questions (25%): Does the reflection raise meaningful questions/insights?
   - Clarity & Communication (25%): Is the writing clear and well-structured?

2. Calculate the total score (out of 12 points) and percentage

3. Provide detailed reasoning for each score

4. Identify specific areas for improvement

5. Give constructive feedback with specific strengths and actionable suggestions

Format your response as:
SCORING:
- Concept Understanding: X/3 (reasoning)
- Real-World Application: X/3 (reasoning)
- Reflection & Open Questions: X/3 (reasoning)
- Clarity & Communication: X/3 (reasoning)
Total Score: X/12 (X%)

AREAS FOR IMPROVEMENT:
(list specific areas)

FEEDBACK:
(constructive feedback with strengths and suggestions)

Keep your response under 300 words and be encouraging."""

    def generate_single_score(self, student_text: str, rubric_context: str = "") -> Dict[str, Any]:
        """Generate a single score for a student reflection."""
        start_time = time.time()
        
        # Prepare the message
        rubric_part = f"Rubric Context:\n{rubric_context}" if rubric_context else ""
        user_message = f"""Please evaluate this student reflection:

Student Reflection:
{student_text}

{rubric_part}

Please provide comprehensive feedback following the evaluation process."""
        
        try:
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.evaluator_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            return {
                "success": True,
                "score": response.choices[0].message.content,
                "duration": duration,
                "model": self.model,
                "student_text": student_text,
                "rubric_context": rubric_context
            }
            
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            
            return {
                "success": False,
                "error": str(e),
                "duration": duration,
                "model": self.model,
                "student_text": student_text,
                "rubric_context": rubric_context
            }

    def generate_multiple_scores(self, student_texts: List[str], rubric_context: str = "") -> Dict[str, Any]:
        """Generate scores for multiple student reflections."""
        start_time = time.time()
        results = []
        
        for i, student_text in enumerate(student_texts):
            print(f"Generating score {i+1}/{len(student_texts)}...")
            result = self.generate_single_score(student_text, rubric_context)
            results.append(result)
        
        end_time = time.time()
        total_duration = end_time - start_time
        
        return {
            "results": results,
            "total_duration": total_duration,
            "average_duration": total_duration / len(student_texts),
            "count": len(student_texts)
        }

    def save_results_to_json(self, results: Dict[str, Any], filename: str = "scoring_results.json"):
        """Save results to a JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {filename}")

    def save_results_to_csv(self, results: Dict[str, Any], filename: str = "scoring_results.csv"):
        """Save results to a CSV file."""
        if "results" in results:
            # Multiple results
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['index', 'success', 'duration', 'model', 'student_text', 'score', 'error']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for i, result in enumerate(results["results"]):
                    row = {
                        "index": i,
                        "success": result.get("success", False),
                        "duration": result.get("duration", 0),
                        "model": result.get("model", ""),
                        "student_text": result.get("student_text", "")[:200] + "..." if len(result.get("student_text", "")) > 200 else result.get("student_text", ""),
                        "score": result.get("score", ""),
                        "error": result.get("error", "")
                    }
                    writer.writerow(row)
            print(f"Results saved to {filename}")
        else:
            # Single result
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['success', 'duration', 'model', 'student_text', 'score', 'error']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                row = {
                    "success": results.get("success", False),
                    "duration": results.get("duration", 0),
                    "model": results.get("model", ""),
                    "student_text": results.get("student_text", "")[:200] + "..." if len(results.get("student_text", "")) > 200 else results.get("student_text", ""),
                    "score": results.get("score", ""),
                    "error": results.get("error", "")
                }
                writer.writerow(row)
            print(f"Results saved to {filename}")

def main():
    """Main function to demonstrate the scoring system."""
    # Initialize the scoring system
    scoring_system = DirectScoringSystem()
    
    # Sample student reflections for testing
    sample_reflections = [
        """I learned about the importance of active listening in communication. 
        This technique involves fully concentrating on what the speaker is saying, 
        understanding their message, and responding thoughtfully. I tried this 
        with my roommate when they were stressed about exams, and it really 
        helped them feel heard and supported. I wonder how this skill could 
        be applied in professional settings and what barriers might exist.""",
        
        """The concept of cognitive load theory was fascinating. It explains 
        how our working memory has limited capacity and how we can optimize 
        learning by managing this load. I applied this by breaking down my 
        study sessions into smaller chunks and using visual aids. This made 
        complex topics much easier to understand. I'm curious about how 
        different learning styles affect cognitive load and what strategies 
        work best for different people.""",
        
        """Reflection on feedback loops in systems thinking has been eye-opening. 
        I now see how small changes can create larger impacts over time. I 
        applied this to my daily routine by tracking my productivity and 
        adjusting my schedule based on what I learned. The results were 
        surprising - small tweaks led to significant improvements. I wonder 
        how this principle applies to organizational change and what factors 
        influence the success of feedback loops."""
    ]
    
    print("=== Direct Scoring System Test ===\n")
    
    # Test 1: Generate single score
    print("1. Testing single score generation...")
    single_result = scoring_system.generate_single_score(sample_reflections[0])
    
    if single_result["success"]:
        print(f"✓ Single score generated successfully in {single_result['duration']:.2f} seconds")
        print(f"Score: {single_result['score'][:200]}...")
    else:
        print(f"✗ Error generating single score: {single_result['error']}")
    
    print()
    
    # Test 2: Generate multiple scores (3 scores)
    print("2. Testing multiple score generation (3 scores)...")
    multiple_results = scoring_system.generate_multiple_scores(sample_reflections)
    
    print(f"✓ Generated {multiple_results.get('count', 0)} scores")
    print(f"Total time: {multiple_results.get('total_duration', 0):.2f} seconds")
    print(f"Average time per score: {multiple_results.get('average_duration', 0):.2f} seconds")
    
    # Check for errors
    errors = [r for r in multiple_results.get("results", []) if not r.get("success", False)]
    if errors:
        print(f"✗ {len(errors)} errors occurred during scoring")
    else:
        print("✓ All scores generated successfully")
    
    print()
    
    # Save results
    print("3. Saving results...")
    scoring_system.save_results_to_json(single_result, "single_score_result.json")
    scoring_system.save_results_to_csv(single_result, "single_score_result.csv")
    
    scoring_system.save_results_to_json(multiple_results, "multiple_scores_result.json")
    scoring_system.save_results_to_csv(multiple_results, "multiple_scores_result.csv")
    
    print("\n=== Test Complete ===")
    print(f"Single score generation: {single_result.get('duration', 0):.2f} seconds")
    print(f"Multiple scores generation: {multiple_results.get('total_duration', 0):.2f} seconds")
    print(f"Average time per score: {multiple_results.get('average_duration', 0):.2f} seconds")

if __name__ == "__main__":
    main() 