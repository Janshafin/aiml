import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv('BostonHousing.csv')
y = df['MEDV']                    # output: house price
X1 = df[['RM']]                   # Simple LR: only 1 input (rooms)
X2 = df.drop('MEDV', axis=1)      # Multiple LR: all inputs

# Simple Linear Regression
X_train, X_test, y_train, y_test = train_test_split(X1, y, test_size=0.2, random_state=0)
m1 = LinearRegression().fit(X_train, y_train)
p1 = m1.predict(X_test)
print("Linear Regression   -> R2:", r2_score(y_test, p1), " MSE:", mean_squared_error(y_test, p1))

plt.scatter(X_test, y_test, color='blue')
plt.plot(X_test, p1, color='red')
plt.xlabel('Rooms (RM)'); plt.ylabel('Price (MEDV)'); plt.title('Simple Linear Regression')
plt.show()

# Multiple Linear Regression
X_train, X_test, y_train, y_test = train_test_split(X2, y, test_size=0.2, random_state=0)
m2 = LinearRegression().fit(X_train, y_train)
p2 = m2.predict(X_test)
print("Multiple Regression -> R2:", r2_score(y_test, p2), " MSE:", mean_squared_error(y_test, p2))

plt.scatter(y_test, p2, color='green')
plt.xlabel('Actual Price'); plt.ylabel('Predicted Price'); plt.title('Multiple Linear Regression')
plt.show()
