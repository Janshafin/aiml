import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv('winequality-red.csv', sep=';')
X = df.drop('quality', axis=1)
y = df['quality']
X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
model = SVC(kernel='rbf').fit(X_train, y_train)
pred = model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, pred))

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title('SVM Confusion Matrix')
plt.show()
