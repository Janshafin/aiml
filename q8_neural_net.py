import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

df = pd.read_csv('diabetes.csv')
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = Sequential()
model.add(Dense(12, activation='relu', input_dim=8))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=10)

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ---- BACKUP: use this only if the lab PC says "No module named 'tensorflow'" ----
# Replace the two tensorflow import lines with:
#   from sklearn.neural_network import MLPClassifier
#   from sklearn.metrics import accuracy_score
# Replace everything from "model = Sequential()" to the end with:
#   model = MLPClassifier(hidden_layer_sizes=(12, 8), max_iter=500).fit(X_train, y_train)
#   print("Neural Network Accuracy:", accuracy_score(y_test, model.predict(X_test)))
