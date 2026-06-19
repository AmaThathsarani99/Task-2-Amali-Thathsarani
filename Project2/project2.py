import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#load dataset
iris=load_iris()

x=iris.data
y=iris.target

print("Features Shape:", x.shape)
print("Lable Shape:",y.shape)

print("Feature Names:")
print(iris.feature_names)

print("Target Names:")
print(iris.target_names)

#splitting dataset 80% for training 20% for testing

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
print("Training Samples:",len(x_train))
print("Testing Samples:",len(x_test))

#create classification Model
model=KNeighborsClassifier(n_neighbors=5)

#Train the model
model.fit(x_train, y_train)
print("Model Training Completed")

#Make predctions
predictions=model.predict(x_test)
print(predictions)

#Calculate Accuracy
accuracy=accuracy_score(y_test,predictions)
print("Accuracy:",accuracy*100,"%")

print(classification_report(y_test,predictions))

#Generate Confusion matrix
print(confusion_matrix(y_test,predictions))

# User input for prediction

print("\nEnter flower details:")

sepal_length = float(input("Enter Sepal Length (cm): "))
sepal_width = float(input("Enter Sepal Width (cm): "))
petal_length = float(input("Enter Petal Length (cm): "))
petal_width = float(input("Enter Petal Width (cm): "))

sample = [[sepal_length, sepal_width, petal_length, petal_width]]

result = model.predict(sample)

print("\nPredicted Flower:", iris.target_names[result[0]])