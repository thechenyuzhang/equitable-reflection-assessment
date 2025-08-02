# Equitable Reflection Assessment

A hybrid "generate → critics → rewrite" feedback system using AutoGen for equitable student reflection assessment.

## Overview

Multi-agent system that generates comprehensive feedback through:

1. **Evaluator** - Produces rubric-aligned draft feedback
2. **Parallel Critics** - Equity monitor, ethical guardian, metacognitive coach, motivator
3. **Aggregator** - Merges feedback into coherent final response
4. **Optional Reflexion** - Final confidence check

## Human-Annotated Student Reflections

The student reflections with human grader annotations can be found in the `analysis/human_annotated/` folder. This folder contains:

- **Grading files**: Individual grader scores for each class (classes 1, 6, and 12)

  - `grader1-grading-class{1,6,12}.csv` - Grader 1's scores
  - `grader2-grading-class{1,6,12}.csv` - Grader 2's scores
  - `grader3-grading-class{1,6,12}.csv` - Grader 3's scores

- **Feedback rating files**: Human grader evaluations of feedback quality
  - `grader1-feedback-rating-class{1,6,12}.csv` - Grader 1's feedback ratings
  - `grader2-feedback-rating-class{1,6,12}.csv` - Grader 2's feedback ratings
  - `grader3-feedback-rating-class{1,6,12}.csv` - Grader 3's feedback ratings

These files provide the ground truth data for evaluating the performance of the AI feedback system against human expert assessments.

## Quick Start

```bash
# Clone and setup
git clone <repository-url>
cd equitable-reflection-assessment

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
# Create a .env file with your OpenAI API key
echo "OPENAI_API_KEY=your_api_key_here" > .env

# Unzip data folders (required before running scripts)
# The analysis/data and analysis/human_annotated folders are zipped for submission purposes
unzip analysis/data.zip -d data/
unzip analysis/human_annotated.zip -d human_annotated/
```

## Project Structure

```
equitable-reflection-assessment/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── .gitignore                         # Git ignore rules
├── .env                               # Environment variables (create this)
│
├── Core System Files
├── hybrid_feedback_system.py          # Main feedback system implementation
├── process_reflections.py             # Process CSV files with reflections
├── measure_feedback_with_tokens.py    # Performance testing with token tracking
├── measure_time_direct_scoring.py     # Benchmarking direct vs hybrid scoring
│
├── Student Data Processing
├── extract_unique_student_uuids.py    # Extract unique student identifiers
├── process_student_ids.py             # Process student ID data
├── print_student_ids.py               # Print student ID information
├── check_student_uuids.py             # Validate student UUIDs
│
├── Data Files
├── student-reflections.csv            # Raw student reflection data
├── student-reflections-scores-only.csv # Student reflections with scores
├── student-reflections-with-feedback.csv # Student reflections with feedback
├── multiple_scores_result.csv         # Multiple scoring results
├── multiple_scores_result.json        # Multiple scoring results (JSON)
├── single_score_result.csv            # Single scoring results
├── single_score_result.json           # Single scoring results (JSON)
│
├── analysis/                          # Evaluation and assessment tools
│   ├── calculate_mae.py               # Mean Absolute Error calculation
│   ├── calculate_icc.py               # Intraclass Correlation Coefficient
│   ├── calculate_qwk.py               # Quadratic Weighted Kappa
│   ├── calculate_fairness_disparity.py # Fairness and disparity analysis
│   ├── calculate_feedback_usefulness.py # Feedback usefulness evaluation
│   ├── grading_helpers.py             # Helper functions for grading
│   │
│   ├── Results Files
│   ├── mae_results.csv                # MAE calculation results
│   ├── icc_results.csv                # ICC calculation results
│   ├── qwk_results.csv                # QWK calculation results
│   ├── fairness_disparity_results.csv # Fairness analysis results
│   ├── feedback_usefulness_results.csv # Feedback usefulness results
│   ├── feedback_usefulness_class_results.csv # Class-level feedback results
│   ├── feedback_usefulness_individual_data.csv # Individual feedback data
│   │
│   ├── human_annotated/               # Human grading files
│   │   ├── grader1-grading-class1.csv # Grader 1 scores for class 1
│   │   ├── grader2-grading-class1.csv # Grader 2 scores for class 1
│   │   ├── grader3-grading-class1.csv # Grader 3 scores for class 1
│   │   ├── grader1-grading-class6.csv # Grader 1 scores for class 6
│   │   ├── grader2-grading-class6.csv # Grader 2 scores for class 6
│   │   ├── grader3-grading-class6.csv # Grader 3 scores for class 6
│   │   ├── grader1-grading-class12.csv # Grader 1 scores for class 12
│   │   ├── grader2-grading-class12.csv # Grader 2 scores for class 12
│   │   ├── grader3-grading-class12.csv # Grader 3 scores for class 12
│   │   ├── grader1-feedback-rating-class1.csv # Grader 1 feedback ratings
│   │   ├── grader2-feedback-rating-class1.csv # Grader 2 feedback ratings
│   │   ├── grader3-feedback-rating-class1.csv # Grader 3 feedback ratings
│   │   ├── grader1-feedback-rating-class6.csv # Grader 1 feedback ratings
│   │   ├── grader2-feedback-rating-class6.csv # Grader 2 feedback ratings
│   │   ├── grader3-feedback-rating-class6.csv # Grader 3 feedback ratings
│   │   ├── grader1-feedback-rating-class12.csv # Grader 1 feedback ratings
│   │   ├── grader2-feedback-rating-class12.csv # Grader 2 feedback ratings
│   │   └── grader3-feedback-rating-class12.csv # Grader 3 feedback ratings
│   │
│   ├── data/                          # AI-generated data
│   │   └── llm_output_used_by_human_raters.csv # AI-generated scores for comparison
│   │
│   ├── raw_human_annotated/           # Raw human annotation data
│   └── human_annotated/               # Processed human annotation data
│
├── feedback_logs/                     # System output logs
│   ├── class1-student1_20250729_115715.txt # Feedback logs for each student
│   ├── class1-student2_20250729_115742.txt # (90 total log files)
│   ├── class1-student3_20250729_115805.txt # Format: class{1,6,12}-student{1-30}_timestamp.txt
│   ├── ...                            # Additional student feedback logs
│   ├── class6-student1_20250729_120842.txt
│   ├── ...                            # Class 6 student logs
│   ├── class12-student1_20250729_122044.txt
│   └── ...                            # Class 12 student logs
│
└── venv/                              # Python virtual environment
```

## How to Run

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd equitable-reflection-assessment

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file in the root directory:

```bash
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.3
OPENAI_MAX_TOKENS=800
OPENAI_TIMEOUT=60
```

### 3. Available Scripts

#### Core System Scripts

```bash
# Process CSV files with student reflections
python process_reflections.py

# Performance testing with token tracking
python measure_feedback_with_tokens.py

# Benchmark direct vs hybrid scoring
python measure_time_direct_scoring.py
```

#### Student Data Processing Scripts

```bash
# Extract unique student UUIDs
python extract_unique_student_uuids.py

# Process student ID data
python process_student_ids.py

# Print student ID information
python print_student_ids.py

# Validate student UUIDs
python check_student_uuids.py
```

#### Analysis Scripts

```bash
cd analysis

# Calculate Mean Absolute Error between AI and human scores
python calculate_mae.py

# Calculate Intraclass Correlation Coefficient
python calculate_icc.py

# Calculate Quadratic Weighted Kappa
python calculate_qwk.py

# Analyze fairness and disparity
python calculate_fairness_disparity.py

# Evaluate feedback usefulness
python calculate_feedback_usefulness.py
```

### 5. Data Processing Workflow

1. **Load Student Data**: Use `student-reflections.csv` as input
2. **Generate Feedback**: Run `process_reflections.py` to generate feedback
3. **Analyze Results**: Use analysis scripts to evaluate performance
4. **Review Logs**: Check `feedback_logs/` for detailed system outputs

### 6. Virtual Environment Management

```bash
# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Deactivate virtual environment
deactivate

# Remove virtual environment (if needed)
rm -rf venv  # macOS/Linux
# rmdir /s venv  # Windows
```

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
@article{anonymous_submission,
  title={anonymous_submission},
  author={[Your Name]},
  journal={arXiv preprint},
  year={2025}
}
```
