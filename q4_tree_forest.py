import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

dt = DecisionTreeClassifier().fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100).fit(X_train, y_train)

a1 = accuracy_score(y_test, dt.predict(X_test))
a2 = accuracy_score(y_test, rf.predict(X_test))
print("Decision Tree Accuracy:", a1)
print("Random Forest Accuracy:", a2)

plt.figure(figsize=(12, 8))
plot_tree(dt, filled=True)
plt.title('Decision Tree')
plt.show()

plt.bar(['Decision Tree', 'Random Forest'], [a1, a2], color=['orange', 'green'])
plt.ylabel('Accuracy'); plt.title('Decision Tree vs Random Forest')
plt.show()
