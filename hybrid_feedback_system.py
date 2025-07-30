"""
Simplified Hybrid Feedback System for AutoGen 0.9.0

This is a simplified version that works with the current AutoGen API.
"""

import autogen
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
import json
import os
from typing import Dict, List, Optional, Any

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If dotenv is not available, try manual loading
    try:
        from config import load_env_file
        load_env_file()
    except ImportError:
        # If config is not available, continue without it
        pass

class HybridFeedbackSystem:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.3, max_tokens: int = 800):
        """Initialize the simplified feedback system."""
        
        # Get API key
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # LLM configuration
        self.llm_config = {
            "config_list": [{
                "model": model,
                "api_key": self.api_key
            }],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        self._create_agents()
    
    def _create_agents(self):
        """Create the specialized agents."""
        
        # Evaluator agent
        self.evaluator = AssistantAgent(
            name="evaluator",
            system_message="""You are an evaluator providing comprehensive assessment and feedback on student reflections. 
            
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
            
            Keep your response under 300 words and be encouraging.
            After providing feedback, wait for other agents to contribute.""",
            llm_config=self.llm_config
        )
        
        # Equity monitor agent
        self.equity_monitor = AssistantAgent(
            name="equity_monitor",
            system_message="""You are an equity monitor. Review feedback for:
            - Biased language or assumptions
            - Cultural insensitivity
            - Representation issues
            - Inclusive language opportunities
            Provide specific suggestions for improvement if needed.
            Keep your response focused and under 150 words.""",
            llm_config=self.llm_config
        )
        
        # Metacognitive coach agent
        self.metacognitive_coach = AssistantAgent(
            name="metacognitive_coach",
            system_message="""You are a metacognitive coach. Add 1-2 reflective questions 
            that encourage deeper thinking and self-assessment. 
            Questions should help students think about their learning process.
            Keep your response focused and under 100 words.""",
            llm_config=self.llm_config
        )
        
        # Aggregator agent
        self.aggregator = AssistantAgent(
            name="aggregator",
            system_message="""You are an aggregator. Combine all feedback into a coherent, 
            friendly paragraph under 220 words. Include:
            - Main feedback points
            - Equity considerations
            - Reflective questions
            Maintain an encouraging tone throughout.
            IMPORTANT: End your final message with the word "TERMINATE" to signal completion.""",
            llm_config=self.llm_config
        )
        
        # User proxy for initiating conversations
        self.user_proxy = UserProxyAgent(
            name="user_proxy",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=1,  # Only allow one auto-reply
            is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE"),
            code_execution_config=False,
            llm_config=self.llm_config
        )
    
    def generate_feedback(self, student_text: str, rubric_context: str = "") -> Dict[str, Any]:
        """Generate feedback using the simplified system and return all intermediate feedbacks."""
        
        # Prepare the initial message
        rubric_part = f"Rubric Context:\n{rubric_context}" if rubric_context else ""
        initial_message = f"""Please evaluate this student reflection:

Student Reflection:
{student_text}

{rubric_part}

Please provide comprehensive feedback following the evaluation process."""
        
        # Create group chat
        groupchat = GroupChat(
            agents=[self.user_proxy, self.evaluator, self.equity_monitor, 
                   self.metacognitive_coach, self.aggregator],
            messages=[],
            max_round=15  # Increased to allow for proper workflow completion
        )
        
        # Create manager
        manager = GroupChatManager(
            groupchat=groupchat,
            llm_config=self.llm_config
        )
        
        # Start the conversation
        try:
            # Initiate the conversation
            self.user_proxy.initiate_chat(
                manager,
                message=initial_message
            )
            
            # Get all messages and organize by agent
            messages = groupchat.messages
            intermediate_feedbacks = {
                "evaluator": [],
                "equity_monitor": [],
                "metacognitive_coach": [],
                "aggregator": [],
                "all_messages": []
            }
            
            final_feedback = "No feedback generated"
            
            if messages:
                # Organize messages by agent
                for msg in messages:
                    agent_name = msg.get("name", "unknown")
                    content = msg.get("content", "")
                    
                    # Store in all_messages
                    intermediate_feedbacks["all_messages"].append({
                        "agent": agent_name,
                        "content": content
                    })
                    
                    # Store in specific agent lists
                    if agent_name in intermediate_feedbacks:
                        intermediate_feedbacks[agent_name].append(content)
                    
                    # Track final aggregator message
                    if agent_name == "aggregator":
                        final_feedback = content
            
            return {
                "final_feedback": final_feedback,
                "intermediate_feedbacks": intermediate_feedbacks
            }
            
        except Exception as e:
            error_msg = f"Error generating feedback: {str(e)}"
            print(error_msg)
            return {
                "final_feedback": error_msg,
                "intermediate_feedbacks": {
                    "evaluator": [],
                    "equity_monitor": [],
                    "metacognitive_coach": [],
                    "aggregator": [],
                    "all_messages": []
                }
            }
    
    def generate_feedback_with_reflexion(self, student_text: str, rubric_context: str = "") -> Dict[str, Any]:
        """Generate feedback with confidence check."""
        
        # Generate initial feedback with all intermediate feedbacks
        feedback_result = self.generate_feedback(student_text, rubric_context)
        final_feedback = feedback_result["final_feedback"]
        intermediate_feedbacks = feedback_result["intermediate_feedbacks"]
        
        # Create reflexion agent
        reflexion_agent = AssistantAgent(
            name="reflexion_agent",
            system_message="""You are a final reviewer. Assess if the feedback is ready for delivery.
            Return JSON with:
            {
                "confidence": "CONFIDENT" or "REVISE",
                "reason": "Brief explanation",
                "suggestions": ["revision suggestions if needed"]
            }""",
            llm_config=self.llm_config
        )
        
        # Get reflexion assessment
        try:
            reflexion_result = reflexion_agent.generate_reply(
                messages=[{
                    "role": "user",
                    "content": f"Review this feedback:\n\n{final_feedback}"
                }]
            )
            
            # Parse result
            if reflexion_result:
                try:
                    if hasattr(reflexion_result, 'content'):
                        reflexion_data = json.loads(reflexion_result.content)
                    else:
                        reflexion_data = {"confidence": "CONFIDENT", "reason": "No content attribute", "suggestions": []}
                except json.JSONDecodeError:
                    reflexion_data = {"confidence": "CONFIDENT", "reason": "Unable to parse", "suggestions": []}
            else:
                reflexion_data = {"confidence": "CONFIDENT", "reason": "No reflexion result", "suggestions": []}
                
        except Exception as e:
            reflexion_data = {"confidence": "CONFIDENT", "reason": f"Error: {str(e)}", "suggestions": []}
        
        # Extract scoring information from evaluator feedback
        scoring_data = self._extract_scoring_data(intermediate_feedbacks.get("evaluator", []))
        
        return {
            "feedback": final_feedback,
            "confidence": reflexion_data.get("confidence", "CONFIDENT"),
            "reason": reflexion_data.get("reason", ""),
            "suggestions": reflexion_data.get("suggestions", []),
            "intermediate_feedbacks": intermediate_feedbacks,
            "scoring": scoring_data
        }

    def _extract_scoring_data(self, evaluator_feedbacks: List[str]) -> Dict[str, Any]:
        """Extract scoring information from evaluator feedback."""
        if not evaluator_feedbacks:
            return {
                "concept_understanding_score": 0,
                "real_world_application_score": 0,
                "reflection_questions_score": 0,
                "clarity_communication_score": 0,
                "total_score": 0,
                "percentage": 0,
                "reasoning": {},
                "areas_for_improvement": []
            }
        
        # Get the first evaluator feedback (most comprehensive)
        evaluator_text = evaluator_feedbacks[0] if evaluator_feedbacks else ""
        
        # Initialize default values
        scoring_data: Dict[str, Any] = {
            "concept_understanding_score": 0,
            "real_world_application_score": 0,
            "reflection_questions_score": 0,
            "clarity_communication_score": 0,
            "total_score": 0,
            "percentage": 0.0,
            "reasoning": {},
            "areas_for_improvement": []
        }
        
        try:
            # Extract scores using regex patterns
            import re
            
            # Extract individual scores
            concept_match = re.search(r'Concept Understanding:\s*(\d+)/3', evaluator_text)
            if concept_match:
                scoring_data["concept_understanding_score"] = int(concept_match.group(1))
            
            real_world_match = re.search(r'Real-World Application:\s*(\d+)/3', evaluator_text)
            if real_world_match:
                scoring_data["real_world_application_score"] = int(real_world_match.group(1))
            
            reflection_match = re.search(r'Reflection & Open Questions:\s*(\d+)/3', evaluator_text)
            if reflection_match:
                scoring_data["reflection_questions_score"] = int(reflection_match.group(1))
            
            clarity_match = re.search(r'Clarity & Communication:\s*(\d+)/3', evaluator_text)
            if clarity_match:
                scoring_data["clarity_communication_score"] = int(clarity_match.group(1))
            
            # Calculate total score
            scoring_data["total_score"] = (
                scoring_data["concept_understanding_score"] +
                scoring_data["real_world_application_score"] +
                scoring_data["reflection_questions_score"] +
                scoring_data["clarity_communication_score"]
            )
            
            # Calculate percentage
            scoring_data["percentage"] = round((scoring_data["total_score"] / 12) * 100, 1)
            
            # Extract reasoning (simplified - just capture the text after each score)
            # This is a basic extraction - could be enhanced with more sophisticated parsing
            
            # Extract areas for improvement
            areas_section = re.search(r'AREAS FOR IMPROVEMENT:(.*?)(?=FEEDBACK:|$)', evaluator_text, re.DOTALL)
            if areas_section:
                areas_text = areas_section.group(1).strip()
                # Split by common delimiters and clean up
                areas = [area.strip() for area in re.split(r'[-•\n]', areas_text) if area.strip()]
                scoring_data["areas_for_improvement"] = areas[:5]  # Limit to 5 areas
            
        except Exception as e:
            print(f"Error extracting scoring data: {e}")
        
        return scoring_data

def main():
    """Example usage."""
    try:
        # Initialize the system
        feedback_system = HybridFeedbackSystem()
        
        # Example student reflection
        student_reflection = """
        This week I learned about inclusive design in technology. I realized that many 
        products I use daily might not be accessible to people with disabilities. 
        This made me think about how I can contribute to making technology more equitable.
        """
        
        print("=== Hybrid Feedback System Demo ===\n")
        
        # Generate feedback
        feedback_result = feedback_system.generate_feedback(student_reflection)
        
        print("Generated Feedback:")
        print("-" * 50)
        print(feedback_result["final_feedback"])
        print("-" * 50)
        
        # Generate feedback with reflexion
        result = feedback_system.generate_feedback_with_reflexion(student_reflection)
        
        print(f"\nConfidence: {result['confidence']}")
        print(f"Reason: {result['reason']}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your OPENAI_API_KEY is set in your environment variables.")


if __name__ == "__main__":
    main() 