import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df= pd.read_csv("student_study_habits_ai_impact.csv")
print("Libraries imported successfully")

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.dtypes)

print(df.dtypes)
print(df["AI_Usage_Purpose"].unique())

print(df.nunique())

print(df.duplicated().sum())
print(df.isnull().sum())

print((df.isnull().sum() / len(df)) * 100)
print(df.describe())
print(df["AI_Tools_Usage_Hours"].isnull().sum())

median_value = df["AI_Tools_Usage_Hours"].median()

df["AI_Tools_Usage_Hours"] = df["AI_Tools_Usage_Hours"].fillna(median_value)
print(df["AI_Tools_Usage_Hours"].isnull().sum())
print(df.isnull().sum())
print(df)
df["Study_Hours_Per_Day"] = df["Study_Hours_Per_Day"].fillna(
    df["Study_Hours_Per_Day"].mean()
)

df["Attendance_Percentage"] = df["Attendance_Percentage"].fillna(
    df["Attendance_Percentage"].mean()
)

df["Sleep_Hours_Per_Night"] = df["Sleep_Hours_Per_Night"].fillna(
    df["Sleep_Hours_Per_Night"].mean()
)

df["Previous_GPA"] = df["Previous_GPA"].fillna(
    df["Previous_GPA"].mean()
)

print(df.isnull().sum())

plt.figure(figsize=(12, 6))

sns.boxplot(data=df[
    ["Study_Hours_Per_Day",
     "Attendance_Percentage",
     "AI_Tools_Usage_Hours",
     "Sleep_Hours_Per_Night",
     "Previous_GPA",
     "Final_Exam_Score"]
])

plt.xticks(rotation=45)
plt.title("Outlier Detection")
plt.show()

# middle data to find out outlier
Q1 = df["Study_Hours_Per_Day"].quantile(0.25)
Q3 = df["Study_Hours_Per_Day"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["Study_Hours_Per_Day"] < lower) |
    (df["Study_Hours_Per_Day"] > upper)
]

print("Lower Limit:", lower)
print("Upper Limit:", upper)
print("Total Outliers:", len(outliers))

# columns middle data and upper & lower outlier find out
columns = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "Final_Exam_Score"
]

for col in columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"\nColumn: {col}")
    print("Lower Limit:", lower)
    print("Upper Limit:", upper)
    print("Outliers:", len(outliers))

    Q1 = df["AI_Tools_Usage_Hours"].quantile(0.25)
Q3 = df["AI_Tools_Usage_Hours"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

ai_outliers = df[
    (df["AI_Tools_Usage_Hours"] < lower) |
    (df["AI_Tools_Usage_Hours"] > upper)
]

print(ai_outliers["AI_Tools_Usage_Hours"].describe())

print(ai_outliers["AI_Usage_Purpose"].value_counts())

#AI Usage Hours vs Final Exam Score
plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="AI_Tools_Usage_Hours",
    y="Final_Exam_Score"
)

plt.title("AI Usage Hours vs Final Exam Score")
plt.xlabel("AI Usage Hours")
plt.ylabel("Final Exam Score")

plt.show()

correlation = df["AI_Tools_Usage_Hours"].corr(
    df["Final_Exam_Score"]
)

print("Correlation:", correlation)

correlation = df["Study_Hours_Per_Day"].corr(
    df["Final_Exam_Score"]
)

print("Study Hours Correlation:", correlation)

correlation = df["Attendance_Percentage"].corr(
    df["Final_Exam_Score"]
)

print("Attendance Correlation:", correlation)

correlation = df["Sleep_Hours_Per_Night"].corr(
    df["Final_Exam_Score"]
)

print("Sleep Correlation:", correlation)

correlation = df["Previous_GPA"].corr(
    df["Final_Exam_Score"]
)

print("Previous GPA Correlation:", correlation)

plt.figure(figsize=(10, 7))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation Heatmap")
plt.show()

print(df["AI_Usage_Purpose"].value_counts())

print(df.groupby("AI_Usage_Purpose")["Final_Exam_Score"].mean().sort_values(ascending=False))

purpose_scores = df.groupby("AI_Usage_Purpose")["Final_Exam_Score"].mean()

purpose_scores.plot(
    kind="bar",
    figsize=(9, 5),
    title="Average Exam Score by AI Usage Purpose",
    ylabel="Average Exam Score",
    xlabel="AI Usage Purpose",
    rot=30
)

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

plt.scatter(
    df["Study_Hours_Per_Day"],
    df["Final_Exam_Score"],
    alpha=0.5
)

plt.title("Study Hours vs Final Exam Score")
plt.xlabel("Study Hours Per Day")
plt.ylabel("Final Exam Score")

plt.tight_layout()
plt.show()

df[df["Study_Hours_Per_Day"] == 0][
    ["Study_Hours_Per_Day", "Final_Exam_Score"]
]

print((df["Study_Hours_Per_Day"] == 0).sum())

print(df[df["Study_Hours_Per_Day"] == 0]["Final_Exam_Score"].describe())

df["Study_Group"] = df["Study_Hours_Per_Day"].apply(
    lambda x: "Zero Study" if x == 0 else "Studying"
)

print(df.groupby("Study_Group")["Final_Exam_Score"].agg(
    ["count", "mean", "median"]
))

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Study_Group",
    y="Final_Exam_Score"
)

plt.title("Exam Score: Zero Study vs Studying")
plt.xlabel("Study Group")
plt.ylabel("Final Exam Score")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Attendance_Percentage",
    y="Final_Exam_Score",
    alpha=0.5
)

plt.title("Attendance vs Final Exam Score")
plt.xlabel("Attendance Percentage")
plt.ylabel("Final Exam Score")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Sleep_Hours_Per_Night",
    y="Final_Exam_Score",
    alpha=0.5
)

plt.title("Sleep Hours vs Final Exam Score")
plt.xlabel("Sleep Hours Per Night")
plt.ylabel("Final Exam Score")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Previous_GPA",
    y="Final_Exam_Score",
    alpha=0.5
)

plt.title("Previous GPA vs Final Exam Score")
plt.xlabel("Previous GPA")
plt.ylabel("Final Exam Score")

plt.tight_layout()
plt.show()

gpa_groups = pd.cut(
    df["Previous_GPA"],
    bins=[2, 2.5, 3, 3.5, 4],
    include_lowest=True
)

print(df.groupby(gpa_groups, observed=False)["Final_Exam_Score"].agg(
    ["count", "mean", "min", "max"]
).round(2))

print(gpa_groups)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.info())
print(df.shape)
'''
-----------------------------------------------------------------------------------------------------------------------
-----------------------------------------------------------------------------------------------------------------------

# Key Finding: Previous GPA vs Final Exam Score

## Key Findings – Student Academic Performance & AI Usage Analysis

1. **Study Hours:** Study hours show a strong positive correlation with final exam scores (0.81).

2. **Previous GPA:** Students with a higher previous GPA generally achieved higher average final exam scores.

3. **Attendance:** Attendance has a weak positive correlation with final exam scores (0.23).

4. **AI Usage:** AI tool usage hours have a weak positive correlation with final exam scores (0.14).

5. **AI Usage Purpose:** Students using AI for Concept Understanding achieved the highest average score (72.84).

6. **Sleep Hours:** Sleep hours show a very weak positive correlation with final exam scores (0.09).

7. **Zero Study Group:** Students reporting zero study hours had an average score of 44.04, compared with 69.77 for other students.

'''
