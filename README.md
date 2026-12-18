# student_study_habits_ai_impact

# Student Academic Performance & AI Usage Analysis

## Project Overview
This Exploratory Data Analysis (EDA) project investigates the relationship between students' study habits, attendance, AI tool usage, sleep patterns, previous GPA, and final exam performance.

The goal is to identify patterns that may help understand factors associated with academic performance.

## Dataset
- Total Records: 5,000 students
- Original Features: 8
- Additional Feature: Study_Group

## Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Data Cleaning
- Checked and handled missing values.
- Checked duplicate records.
- Reviewed data types.
- Investigated outliers using the IQR method.
- Created a Study_Group feature.

## Key Findings
1. Study hours showed the strongest positive correlation with final exam scores (0.81).
2. Previous GPA showed a positive relationship with final exam performance.
3. Attendance had a weak positive correlation (0.23).
4. AI usage hours had a weak positive correlation (0.14).
5. Students using AI for concept understanding had the highest average score (72.84).
6. Sleep hours showed a very weak positive correlation (0.09).
7. Students reporting zero study hours had a lower average score (44.04) than other students (69.77).

## Important Note
These findings describe associations in the dataset. Correlation does not prove causation.

## Project Structure
- `Student_Academic_Performance_EDA.ipynb` — Main analysis notebook
- `README.md` — Project documentation

## Conclusion
Study hours and previous GPA showed meaningful positive relationships with final exam performance. The analysis also identified differences across AI usage purposes and study groups.

This project demonstrates practical skills in data cleaning, exploratory data analysis, visualization, and interpreting analytical findings.
