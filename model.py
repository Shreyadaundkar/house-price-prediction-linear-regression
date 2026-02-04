import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("house_data.csv")

# Features and target
X = data[['Rooms', 'Area', 'Location_Score']]
y = data['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# Sample prediction
sample_house = [[3, 1100, 8]]
predicted_price = model.predict(sample_house)

print("Predicted Price for sample house:", predicted_price[0])
