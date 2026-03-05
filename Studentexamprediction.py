import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

print("-"*80)
print("STUDENT PASS/FAIL PREDICTION MODEL")
print("-"*80)

#generating student data

print("-"*80)
print("Generating Sample Dataset")
print("-"*80)

np.random.seed(42)
n=200
study_hours=np.random.uniform(0.5,12,n)
previous_score=np.random.uniform(40,95,n)
attendence_percentage=np.random.uniform(50,100,n)
sleep_hours=np.random.uniform(4,10,n)
nums_exams_practiced=np.random.randint(0,10,n)
pass_prob=( 
    0.05
    +0.08*(study_hours/12)
    +0.05*(previous_score-40)/55
    +0.03*(attendence_percentage-50)/50
    +0.02*(sleep_hours-4)/6
    +0.01*nums_exams_practiced
)
pass_prob=np.clip(pass_prob,0.02,0.98)
passed=(np.random.random(n)< pass_prob).astype(int)
data=pd.DataFrame({
    'study_hours': study_hours.round(2),
    'previous_score': previous_score.round(1),
    'attendance_percentage': attendence_percentage.round(1),
    'sleep_hours':sleep_hours.round(1),
    'num_exams_practised': nums_exams_practiced,
    'passed': passed 
})

print(f"Generated {n} student records")
print(f"Pass Rate: {passed.mean()*100:.1f}%")
print("/nSample Data:")
print(data.to_string())

#Prepare Features
print("-"*80)
print("Preparing Features")
print("-"*80)

feature_cols=['study_hours','previous_score','attendance_percentage','sleep_hours','num_exams_practised']
X=data[feature_cols]
y=data['passed']

print(f"Features: {feature_cols}")
print(f"Target: passed (0=Fail, 1=Pass)")

#Split data
print("-"*80)
print("Train/Test Split")
print("-"*80)
X_train,X_test,y_train,y_test= train_test_split(X,y, test_size=0.2, random_state=42)
print(f"Training: {len(X_train)} students")
print(f"Testing: {len(X_test)} students")

print("-"*80)
print("Training Logistic Regression Model")
print("-"*80)

model=LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

print("Model trained successfully")

#Evaluating model performance
print("-"*80)
print("Model Performance")
print("-"*80)

y_pred=model.predict(X_test)
y_pred_proba=model.predict_proba(X_test)[:,1]

accuracy=accuracy_score(y_test, y_pred)
precision=precision_score(y_test, y_pred)
recall= recall_score(y_test, y_pred)
f1=f1_score(y_test, y_pred)

print(f"\n{"Metric":<25} {"Value":>10}")
print("-"*80)
print(f"{"Accuracy":<25} {accuracy*100:>9.1f}%")
print(f"{"Precision":<25} {precision*100:>9.1f}%")
print(f"{"Recall":<25} {recall*100:>9.1f}%")
print(f"{"F1 Score":<25} {f1*100:>9.1f}%")

print(f"\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"              Predicted")
print(f"              Fail   Pass")
print(f"Actual Fail   {cm[0,0]:<5} {cm[0,1]:<5}")
print(f"       Pass   {cm[1,0]:<5} {cm[1,1]:<5}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass']))

#predicting student passing chances 
print("-"*80)
print("Predict for a new student")
print("-"*80)

new_student=pd.DataFrame({
    'study_hours':[6],
    'previous_score':[75],
    'attendance_percentage': [85],
    'sleep_hours': [7],
    'num_exams_practised': [5]
})
pass_probability=model.predict_proba(new_student)[0][1]
prediction=model.predict(new_student)[0]

print("New student data:")
print("-"*80)
for col,val in new_student.iloc[0].items():
    print(f" {col:<25}: {val}")
print("-"*80)
print(f"{'Pass Probability':<25}: {pass_probability*100:.1f}%")
print(f"{'Prediction':<25}:{'Pass' if prediction==1 else 'X Fail'}")
print("-"*80)