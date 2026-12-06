
import pandas as pd

# Create sample customer data
data = {
    "Customer_ID": [101, 102, 103, 104, 105],
    "Monthly_Bill": [350, 500, 250, 600, 450],
    "Months_Subscribed": [12, 3, 24, 2, 18],
    "Complaints": [0, 3, 0, 4, 1],
    "Churn": [0, 1, 0, 1, 0]
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Display customer data
print("TATA PLAY CUSTOMER DATA")
print(df)

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display basic statistics
print("\nStatistical Summary:")
print(df.describe())
