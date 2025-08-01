# Equitable Reflection Assessment

A hybrid "generate → critics → rewrite" feedback system using AutoGen for equitable student reflection assessment.

## Overview

Multi-agent system that generates comprehensive feedback through:

1. **Evaluator** - Produces rubric-aligned draft feedback
2. **Parallel Critics** - Equity monitor, ethical guardian, metacognitive coach, motivator
3. **Aggregator** - Merges feedback into coherent final response
4. **Optional Reflexion** - Final confidence check

## Quick Start

```bash
# Clone and setup
git clone <repository-url>
cd equitable-reflection-assessment

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install and configure
pip install -r requirements.txt
python setup_env.py  # Interactive API key setup

# Run demo
python demo.py
```

## Usage

### Basic Usage

```python
from hybrid_feedback_system import HybridFeedbackSystem

feedback_system = HybridFeedbackSystem()
feedback = feedback_system.generate_feedback("Student reflection text...")
print(feedback)
```

### With Rubric Context

```python
rubric = "Assessment: Depth (30%), Concepts (25%), Growth (25%), Clarity (20%)"
feedback = feedback_system.generate_feedback(student_text, rubric)
```

### With Confidence Check

```python
result = feedback_system.generate_feedback_with_reflexion(student_text, rubric)
print(f"Confidence: {result['confidence']}")
```

## Configuration

Create a `.env` file:

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.3
OPENAI_MAX_TOKENS=800
OPENAI_TIMEOUT=60
```

## Key Features

- **Parallel Processing**: Independent critics for diverse perspectives
- **Structured Output**: JSON-formatted responses for easy parsing
- **Token Budgeting**: Final feedback ≤220 words
- **Equity-First**: Built-in bias detection and inclusive language
- **Fail-Safe**: Graceful error handling and validation
- **Comprehensive Logging**: Text-based logs with all intermediate feedbacks

## Architecture

```
Student Reflection → Evaluator → [4 Parallel Critics] → Aggregator → Final Reviewer (optional)
```

## Project Structure

```
equitable-reflection-assessment/
├── hybrid_feedback_system.py    # Main feedback system implementation
├── config.py                    # Configuration management
├── demo.py                      # Demonstration scripts
├── batch_processor.py           # Batch processing utility
├── setup_env.py                 # Environment setup
├── measure_feedback_with_tokens.py      # Performance testing
├── measure_time_direct_scoring.py       # Benchmarking
├── requirements.txt             # Dependencies
├── analysis/                    # Evaluation and assessment tools
│   ├── calculate_mae.py         # MAE calculation script
│   ├── human_annotated/         # Human grading files
│   │   ├── grader1-grading-class1.csv
│   │   ├── grader2-grading-class1.csv
│   │   ├── grader3-grading-class1.csv
│   │   └── ... (similar for class6, class12)
│   └── data/                    # AI-generated scores
│       └── llm_output_used_by_human_raters.csv
└── feedback_logs/               # System output logs
```

## Logging Format

The system now saves comprehensive logs in text format (`feedback_logs/`) containing:

- **Original Reflection**: The student's input text
- **Final Feedback**: The aggregated feedback delivered to the student
- **Confidence Assessment**: Quality check results and suggestions
- **Complete Conversation Flow**: All messages exchanged between agents
- **Agent-Specific Feedbacks**: Individual contributions from each agent:
  - Evaluator: Initial assessment and feedback
  - Equity Monitor: Bias detection and inclusive language suggestions
  - Metacognitive Coach: Reflective questions for deeper thinking
  - Aggregator: Final coherent feedback synthesis

### Agent Roles

- **Evaluator**: Analyzes work, provides structured feedback
- **Equity Monitor**: Flags bias and representation issues
- **Ethical Guardian**: Reviews privacy and policy compliance
- **Metacognitive Coach**: Adds reflective questions
- **Motivator**: Ensures encouraging tone and growth mindset
- **Aggregator**: Merges feedback into coherent paragraph
- **Final Reviewer**: Confidence check ("CONFIDENT" or "REVISE")

## Available Scripts

- `python demo.py` - Full demonstration with examples
- `python demo.py --simple` - Quick test
- `python process_reflections.py` - Process CSV file with reflections
- `python setup_env.py` - Interactive environment setup
- `python measure_feedback_with_tokens.py` - Performance testing with token tracking and cost estimation
- `python measure_time_direct_scoring.py` - Benchmark direct scoring vs. hybrid system performance
- `python analysis/calculate_mae.py` - Calculate MAE between AI and human scores

## Virtual Environment

**Activate**: `source venv/bin/activate` (macOS/Linux) or `venv\Scripts\activate` (Windows)
**Deactivate**: `deactivate`
**Remove**: `rm -rf venv` (macOS/Linux) or `rmdir /s venv` (Windows)

## Troubleshooting

**Import errors**: Activate virtual environment and reinstall: `pip install -r requirements.txt`
**API key issues**: Run `python setup_env.py` to configure
**Virtual env problems**: Deactivate and reactivate: `deactivate && source venv/bin/activate`

## Research Context

Based on recent research showing:

- **Hybrid graphs** capture best of sequential and parallel approaches
- **Two-hop regeneration** halves hallucination and toxicity rates
- **Independent critics** provide diversity while maintaining coherence
- **Parallel processing** keeps latency under 3× sequential chains

## Files

- `hybrid_feedback_system.py` - Main implementation
- `config.py` - Configuration management
- `demo.py` - Demonstration scripts
- `batch_processor.py` - Batch processing utility
- `setup_env.py` - Environment setup
- `measure_feedback_with_tokens.py` - Performance testing with token tracking and cost estimation
- `measure_time_direct_scoring.py` - Benchmark direct scoring vs. hybrid system performance
- `requirements.txt` - Dependencies

## Analysis

The `analysis/` folder contains evaluation and assessment tools:

### Data Structure

- `analysis/human_annotated/` - Human-annotated grading files from 3 graders per class
  - Files follow pattern: `grader{1,2,3}-grading-class{1,6,12}.csv`
  - Contains scores for 4 rubric dimensions: concept understanding, real-world application, reflection questions, clarity/communication
- `analysis/data/` - AI-generated scores and outputs
  - `llm_output_used_by_human_raters.csv` - AI-generated scores for comparison

### MAE Calculation

- `analysis/calculate_mae.py` - Calculates Mean Absolute Error (MAE) between AI and human scores
  - Processes all grading files automatically
  - Calculates majority-vote human scores from 3 graders
  - Provides MAE per category and overall across all classes
  - Outputs results to console and saves to `mae_results.csv`

### Running Analysis

```bash
cd analysis
python calculate_mae.py
```

The script will:

1. Load all human grading files (3 graders × 3 classes)
2. Calculate majority-vote human scores for each reflection
3. Load AI-generated scores from the data file
4. Calculate MAE for each rubric dimension and overall
5. Display results by class and across all classes
6. Save detailed results to `mae_results.csv`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

[Add your license information here]

## Citation

```
@article{hybrid_feedback_2024,
  title={Hybrid Multi-Agent Feedback Systems for Equitable Assessment},
  author={[Your Name]},
  journal={arXiv preprint},
  year={2024}
}
```
