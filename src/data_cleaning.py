import pandas as pd 
#load and display dataset
df=pd.read_csv("data/hotel_bookings.csv")
print("dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

#finding missing values
print("\nAll column Names:")
print(df.columns.tolist())

#dataset information
print("\nDataset Information:")
df.info()

#calculation missing values 
print("\nMissing Values:")
print(df.isnull().sum())

#calculation missing percentage
missing_values = df.isnull().sum()
missing_percentage=(missing_values/len(df))*100
missing_summary=pd.DataFrame({
    "Missing Values":missing_values,
    "Missing Percentage":missing_percentage
})
print("\nMissing Value Summary:")
print(missing_summary[missing_summary["Missing Values"]>0])

#checking duplicates
duplicate_count=df.duplicated().sum()
print("\nDuplicate Records:",duplicate_count)

#inspecting duplicates
print("\nSample Duplicate Records:")
print(df[df.duplicated()].head())

#effect of removing duplicates
df_without_duplicates=df.drop_duplicates()
print("\nOriginal Dataset Rows:",len(df))
print("Rows After Removing Duplicates:",len(df_without_duplicates))
print("Removed Rows:",len(df) - len(df_without_duplicates))

#handling duplicates
df_cleaned=df.drop_duplicates().copy()
print("\ndataset after removing duplicates:")
print("Rows:",df_cleaned.shape[0])
print("Columns:",df_cleaned.shape[1])
print("\nRemaining Duplicate Records:")
print(df_cleaned.duplicated().sum())

#handling missing values of children
print("\nREcords with missing children values:")
print(df_cleaned[df_cleaned["children"].isnull()])

df_cleaned["children"]=df_cleaned["children"].fillna(0)
print("\nMissing Children Values After Cleaning:")
print(df_cleaned["children"].isnull().sum())

#finding missing values of country after removing duplicates
print("\nMissing Country Values:")
print(df_cleaned["country"].isnull().sum())
print("\nSample Records with Missing Country:")
print(df_cleaned[df_cleaned["country"].isnull()].head())
#488 to 452

#replace missing country values with unknown(categorial missing-value imputation)
df_cleaned["country"] = df_cleaned["country"].fillna("Unknown")
print("\nMissing country values after cleaning:")
print(df_cleaned["country"].isnull().sum())
print("Unknown Country Records:", (df_cleaned["country"] == "Unknown").sum())

#verification of country missing values
print("Dataset shape:",df.shape)
print("\nMissing values:")
print(df.isnull().sum().sum())
print("\nCountry value counts:")
print(df["country"].value_counts().head(10))

#missing values in every column
missing_values = df.isnull().sum()
missing_data=missing_values[missing_values>0]
print("columns with missing values:")
print(missing_data.sort_values(ascending=False))

print("Missing country:",df['country'].isnull().sum())
print("Unknown country:",
(df['country']=='Unkown Country').sum())
print("Missing children:",df['children'].isnull().sum())
print("\nChildren missing records:")
print(df[df['children'].isnull()])

#comparing both dataframes
print("Original Dataframe:")
print("Shape:",df.shape)
print("Missing country:",df['country'].isnull().sum())

print("\nCleaned Dataframe:")
print("Shape:",df_cleaned.shape)
print("Missing country:", df_cleaned['country'].isnull().sum())

#missing values in cleaned dataset set
print("cleaned dataset missing values")
print(df_cleaned.isnull().sum())
print("\ntotal missing values:")
print(df_cleaned.isnull().sum().sum())
print("\ncleaned dataset shape:")
print(df_cleaned.shape)

print("agent column")
print("unique values:",df_cleaned['agent'].nunique())
print("\ncompany ")
print("unique values:",df_cleaned['company'].nunique())
print(df_cleaned['company'].value_counts().head(10))

#handling agent and company missing values
df_cleaned['agent']=df_cleaned['agent'].fillna(0)
df_cleaned['company']=df_cleaned['company'].fillna(0)
print("missing values after cleaning:")
print(df_cleaned.isnull().sum())
print("\nTotal missing values:",df_cleaned.isnull().sum().sum())

#data type conversion
df_cleaned ['reservation_status_date']=pd.to_datetime(df_cleaned['reservation_status_date'])
df_cleaned['children']=df_cleaned['children'].astype(int)
df_cleaned['agent']=df_cleaned['agent'].astype(int)
df_cleaned['company']=df_cleaned['company'].astype(int)
print(df_cleaned.dtypes)

#verification
print("Original dataset:",df.shape)
print("cleaned dataset:",df_cleaned.shape)

print("\noriginal missing values:",df.isnull().sum().sum())
print("cleaned missing values:",df_cleaned.isnull().sum().sum())

print("\noriginal duplicates:",df.duplicated().sum())
print("cleaned duplicates:",df_cleaned.duplicated().sum())

print("\ncleaned data types:")
print(df_cleaned.dtypes)

# Save cleaned dataset for Streamlit dashboard
df_cleaned.to_csv(
    "data/hotel_bookings_cleaned.csv",
    index=False
)

print("Cleaned dataset saved successfully!")