#Exploratory Data Analysis


import matplotlib.pyplot as plt
import seaborn as sns


def analyze_data(df):

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    # Statistical description
    print("\nStatistical Description:")
    print(df.describe())

    # Target distribution
    print("\nTarget Distribution:")
    print(df["target"].value_counts())

    # Target visualization
    sns.countplot(data=df, x="target")
    plt.title("Heart Disease Distribution")
    plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
    plt.ylabel("Number of Patients")
    plt.show()

    # Correlation matrix
    plt.figure(figsize=(12, 8))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Matrix")
    plt.show()
