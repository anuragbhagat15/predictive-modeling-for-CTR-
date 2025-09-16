import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.preprocessing import StandardScaler

# Data Frame on which the model is trained
data = pd.read_csv("advertising.csv")
data.isnull().sum() #to check for null values
data.duplicated().sum() #to check for duplicate values

# spliting the data into features and target variable
X = data[['Age','Area Income','Daily Internet Usage','Daily Time Spent on Site']]
y= data['Clicked on Ad']

# normalizing the data
scaler= StandardScaler()
X= scaler.fit_transform(X)

# spliting the data into train and test sets 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# creating the model
model = LogisticRegression()  

# training the model
model.fit(X_train, y_train)

# making predictions
y_pred = model.predict(X_test)
# evaluting the model
accuracy = accuracy_score(y_test,y_pred) #test the accuracy of the model
precision = precision_score(y_test,y_pred) #test the precision of the model
recall = recall_score(y_test,y_pred) #test the recall of the model
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

# Classification Report
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# business objective 
if precision > 0.75 and recall > 0.75 and accuracy > 0.75:
    print("The model is good for targeting ads to users.")
elif precision < 0.5 and recall < 0.5 and accuracy < 0.5: 
    print("The model could be used for targeting ads to users.")   
else:
    print("The model is not good for targeting ads to users.")