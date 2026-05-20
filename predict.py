import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("advertising.csv")

# Show first 5 rows
print(data.head())

# Graph
sns.scatterplot(x='TV', y='Sales', data=data)
plt.show()

# Input and output
X = data[['TV']]
y = data['Sales']

# Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict sales
predictions = model.predict(X_test)

# Show predictions
print("Predicted Sales:")
print(predictions[:5])

# Graph of prediction
plt.scatter(X_test, y_test)
plt.plot(X_test, predictions)
plt.show()