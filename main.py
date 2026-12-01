import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

#Reading the csv file and turning into a dataframe
data = pd.read_csv('titanic_data.csv')

#printing the dataframe infos
data.info()
print("-----------------------------------------------------")
#printing how many Nan/Nulls have every column
print(data.isnull().sum())

#Data cleaning and feature engineering
def preprocess_data(df):
    #Cleaning all my data: dropping the columns that i dont need
    df=df.drop(columns=['PassengerId','Name','Ticket','Cabin'])

    # df["Embarked"]=df['Embarked'].fillna('S')
    df=df.drop(columns=['Embarked'])
    #filling in the Nan values with numbers
    fill_missing_ages(df)

    #Convert gender to binary(1=male, 0=female)
    df["Sex"]=df["Sex"].map({"male":1,"female":0})

    #Feature engineering
    df["FamilySize"]=df["SibSp"]+df["Parch"]

    #Convert IsAlone column to binary (1=alone, 0=have family)
    df["IsAlone"]=np.where(df["FamilySize"]==0,1,0)

    df["FareBin"]=pd.qcut(df["Fare"],4,labels=False)
    df["AgeBin"]=pd.cut(df["Age"],bins=[0,12,20,40,60,120],labels=False)

    return df

#Fill in missing ages
def fill_missing_ages(df):
    #filling in the Nan ages with the median of the ages from every Pclass group
    age_fill_map={}
    for pclass in df["Pclass"].unique():
        if pclass not in age_fill_map:
            age_fill_map[pclass]=df[df["Pclass"]==pclass]["Age"].median()
    df["Age"]=df.apply(lambda row: age_fill_map[row["Pclass"]] if pd.isnull(row["Age"]) else row["Age"],axis=1)

data = preprocess_data(data)

#Creates Features / Target Variables (Make Flashcards)
X=data.drop(columns=["Survived"])
y=data["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=42)

# ML Preprocessing
#Scale all the features to [0,1]
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Hyperparameters Tuning -KNN

def tune_model(X_train,y_train):
    #Creating the dictionary with all the hyperparameters
    param_grid = {
        "n_neighbors":range(1,21),
        "metric":["euclidean","manhattan","minkowski"],
        "weights":["uniform","distance"],
    }
    #creating the model object
    model=KNeighborsClassifier()
    #Setting up GridSearchCV with model cv and hyperparameters
    grid_search=GridSearchCV(model,param_grid,cv=5,n_jobs=-1)
    #Running grid search on the training data
    grid_search.fit(X_train,y_train)
    #returning the best model
    return grid_search.best_estimator_

best_model = tune_model(X_train,y_train)


#Prediction and evaluate

def evaluate_model(model,X_test,y_test):
    #checking the accuracy of the best model
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test,predictions)
    #Compute confusion matrix
    matrix = confusion_matrix(y_test,predictions)
    return accuracy,matrix

accuracy,matrix = evaluate_model(best_model,X_test,y_test)

print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Confusion Matrix:\n{matrix}")

#Plot
def plot_model(matrix):
    #Creating the confusion matrix heatmap plot using matplotlib and seaborn
    plt.figure(figsize=(10,7))
    sns.heatmap(matrix,annot=True,fmt="d",xticklabels=["Not Survived","Survived"],yticklabels=["Not Survived","Survived"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Values")
    plt.ylabel("True Values")
    plt.show()

plot_model(matrix)
