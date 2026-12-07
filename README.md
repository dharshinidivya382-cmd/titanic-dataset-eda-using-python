
import pandas as pd
import seaborn as sns

# ----------------------------------
# 1. LOAD TITANIC DATASET
# ----------------------------------

df = sns.load_dataset("titanic")

print("TITANIC DATASET")
print(df.head())

# ----------------------------------
# 2. DATAFRAME INFORMATION
# ----------------------------------

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))

# ----------------------------------
# 3. CHECK MISSING VALUES
# ----------------------------------

print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

# ----------------------------------
# 4. HANDLE MISSING VALUES
# ----------------------------------

# Fill Age using median of same class and sex
# Reason: Similar groups give a relevant age estimate.

df["age"] = df["age"].fillna(
    df.groupby(["pclass", "sex"])["age"].transform("median")
)

# Fill remaining Age values with overall median
df["age"] = df["age"].fillna(df["age"].median())

# Fill Embarked using mode
# Reason: Mode gives the most common category.

df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

# Drop Deck because it contains many missing values
df.drop(columns=["deck"], inplace=True)

# ----------------------------------
# 5. CHECK MISSING VALUES AFTER CLEANING
# ----------------------------------

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

# ----------------------------------
# 6. CHECK DUPLICATES
# ----------------------------------

duplicate_count = df.duplicated().sum()

print("\nDUPLICATE ROWS:", duplicate_count)

# Do not delete duplicates blindly.
# Similar passenger details may not mean accidental duplicates.

# ----------------------------------
# 7. QUESTION 1
# SURVIVAL BY TRAVELLING ALONE
# ----------------------------------

print("\nQUESTION 1: SURVIVAL BY TRAVELLING ALONE")

alone = (
    df.groupby("alone", observed=True)["survived"].mean() * 100
)

print(alone.round(1))

print(
    f"Passengers travelling alone had a survival rate of "
    f"{alone[True]:.1f}%, while passengers travelling with "
    f"others had a survival rate of {alone[False]:.1f}%."
)

# ----------------------------------
# 8. QUESTION 2
# SURVIVAL BY TICKET FARE
# ----------------------------------

print("\nQUESTION 2: SURVIVAL BY TICKET FARE")

df["fare_group"] = pd.cut(
    df["fare"],
    bins=[-1, 20, 50, float("inf")],
    labels=["Low Fare", "Medium Fare", "High Fare"]
)

fare = (
    df.groupby("fare_group", observed=True)["survived"].mean() * 100
)

print(fare.round(1))

best_fare = fare.idxmax()

print(
    f"{best_fare} passengers had the highest survival rate "
    f"of {fare.max():.1f}%."
)

# ----------------------------------
# 9. QUESTION 3
# SURVIVAL BY EMBARKATION PORT
# ----------------------------------

print("\nQUESTION 3: SURVIVAL BY EMBARKATION PORT")

port = (
    df.groupby("embarked", observed=True)["survived"].mean() * 100
)

print(port.round(1))

best_port = port.idxmax()

print(
    f"Port {best_port} had the highest survival rate "
    f"of {port.max():.1f}%."
)

# ----------------------------------
# 10. FINAL SUMMARY
# ----------------------------------

print("\nFINAL PROJECT SUMMARY")

print(
    f"1. Travelling alone: {alone[True]:.1f}% survival rate."
)

print(
    f"2. Highest fare group: {best_fare} "
    f"({fare.max():.1f}%)."
)

print(
    f"3. Highest survival port: {best_port} "
    f"({port.max():.1f}%)."
)

print("\nCONCLUSION")

print(
    "Survival rates differed based on travelling alone, "
    "ticket fare group and embarkation port."
)

print(
    "These results show associations in the Titanic dataset. "
    "They do not prove that these factors caused survival."
)

print("\nPROJECT COMPLETED SUCCESSFULLY!")
