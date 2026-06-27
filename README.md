# Uncertainty Quantification in Language Models

## 🧠 Objective
This project develops and evaluates methods to estimate **uncertainty** in language model outputs at both **token** and **sentence** levels.  
It focuses on understanding **when and how language models are confident or uncertain**, which is crucial for safety-critical or high-stakes applications.
Develop methods to estimate and evaluate uncertainty at both sentence and token levels in language model outputs, focusing on practical applications where knowing confidence is crucial.
Task Description
Language models often generate confident-sounding text even when uncertain. Your system should:
1. Implement uncertainty estimation techniques for an open-source LLM
2. Evaluate uncertainty quality across different types of tasks
3. Demonstrate practical applications of uncertainty-aware generation
Requirements
● Model Selection: Use smaller open-source models (e.g., Llama-7B, Mistral-7B, or smaller)
● Granularity: Implement both token-level and sentence-level uncertainty estimation
● Evaluation: Test on at least two different task types (e.g., factual QA, creative writing, summarization, math problems). It is up to you how you evaluate this system.
Deliverables
1. Code Implementation:
○ Uncertainty estimation methods
○ Evaluation framework with multiple metrics
○ Visualization tools for uncertainty analysis
2. Experimental Analysis:
○ Compare different uncertainty estimation methods
○ Analyze uncertainty patterns across different task types
○ Study the relationship between uncertainty and model performance
○ Calibration analysis with reliability diagrams
3. Discussion:
○ Which uncertainty methods work best for different scenarios?
○ How does computational cost scale with uncertainty quality?
○ What are the limitations of current approaches?
Dataset Suggestions
● Factual QA: Natural Questions, TriviaQA (for factual accuracy)
● Math: GSM8K, MATH (for reasoning tasks)
● Summarization: CNN/DailyMail, XSum (for abstractive tasks)
● Open-ended: Writing prompts, creative tasks (for subjective evaluation)
Evaluation Criteria:
● Provide working code implementation
● Include detailed analysis of your approach including motivation of the choice, design decisions, and any potential trade-offs
● Document experimental results with metrics and visualizations
● Discuss limitations and potential improvements
● We value creativity, rigorous analysis, and novel approaches over perfect solutions
---

## 📁 Project Structure

track_2/
│
├── uncertainty_quantification_code.ipynb # Main notebook (full implementation)
├── requirements.txt # Dependencies for reproducibility
├── README.md # Project documentation (this file)
└── results/ # (Optional) saved CSVs or visualizations

---

## ⚙️ Setup Instructions

Create a virtual environment:

python -m venv .venv
source .venv/bin/activate   # (Linux/Mac)
.venv\Scripts\activate      # (Windows)
Install dependencies:

pip install -r requirements.txt

Open and run uncertainty_quantification_code.ipynb.

🧰 Model and Data
Model
Uses lightweight open-source model: EleutherAI/gpt-neo-125M

Runs efficiently on CPU 

Datasets
Local (predefined) subsets used to avoid heavy downloads:

Type	Dataset	Examples	Description
Factual QA	Natural Questions	3	Short factual Q&A
Factual QA	TriviaQA	3	General knowledge
Math	GSM8K-like	3	Simple arithmetic
Summarization	CNN/DailyMail-like	2	Abstractive summaries
Creative Writing	Custom	3	Open-ended generation

🔍 Features Implemented
Token-Level Uncertainty

Uses entropy of token probabilities.

Sentence-Level Uncertainty

Aggregates token entropies (mean or max).

Monte Carlo Dropout (Epistemic Uncertainty)

Estimates uncertainty via stochastic dropout sampling.

Calibration & Reliability

Implements Expected Calibration Error (ECE) and reliability diagrams.

Visualization Tools

Reliability curves, uncertainty distributions.

Comparative Analysis

Across 5 task types (QA, math, summarization, creative writing).

📊 Outputs and Analysis
Generated Results
Each task produces a Pandas DataFrame containing:

prompt: input text

ref: reference/expected output

pred: model output

sent_entropy: sentence-level uncertainty

confidence: exp(-entropy)

correct: (for factual tasks)

Optional saving:

df_nq.to_csv("results_natural_questions.csv", index=False)
...
Visualizations
Reliability diagrams for calibration.

Comparative uncertainty plots per task.

🧩 Key Discussion Points
Uncertainty correlates with model correctness in factual tasks.

Creative writing shows naturally higher entropy (less confident).

Math tasks show structured low entropy but occasional wrong answers.

Smaller models (like GPT-Neo 125M) can still reflect meaningful uncertainty patterns.

⚠️ Limitations
CPU inference is slow for longer prompts.

Local datasets are small (for demonstration).

Uncertainty estimation via entropy may not capture all failure modes.

Does not include fine-tuning or temperature calibration.

Further analysis in uncertainty_analysis_report.pdf
