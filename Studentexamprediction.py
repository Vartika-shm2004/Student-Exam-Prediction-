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

print("\n" + "="*60)
print("STEP 8: Creating Visualizations")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Student Pass/Fail Prediction Analysis', fontsize=14, fontweight='bold')

# 1. Study Hours vs Pass Rate
ax1 = axes[0, 0]
pass_by_hours = data.groupby(pd.cut(data['study_hours'], bins=5))['passed'].mean() * 100
ax1.bar(range(len(pass_by_hours)), pass_by_hours.values, color='steelblue')
ax1.set_xticks(range(len(pass_by_hours)))
ax1.set_xticklabels([f'{i.left:.1f}-{i.right:.1f}' for i in pass_by_hours.index])
ax1.set_xlabel('Study Hours')
ax1.set_ylabel('Pass Rate (%)')
ax1.set_title('Pass Rate by Study Hours')

# 2. Confusion Matrix
ax2 = axes[0, 1]
ax2.imshow(cm, cmap='Blues')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Fail', 'Pass'])
ax2.set_yticklabels(['Fail', 'Pass'])
ax2.set_xlabel('Predicted')
ax2.set_ylabel('Actual')
ax2.set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax2.text(j, i, cm[i, j], ha='center', va='center', fontsize=16, color='white' if cm[i,j]>cm.max()/2 else 'black')

# 3. Feature Coefficients
ax3 = axes[1, 0]
colors = ['green' if c > 0 else 'red' for c in coefficients['Coefficient']]
ax3.barh(coefficients['Feature'], coefficients['Coefficient'], color=colors)
ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax3.set_xlabel('Coefficient Value')
ax3.set_title('Feature Impact on Passing')

# 4. Pass Probability by Study Hours
ax4 = axes[1, 1]
study_range = np.linspace(0, 12, 100)
prob_by_hours = []
for hours in study_range:
    test_data = pd.DataFrame({
        'study_hours': [hours],
        'previous_score': [70],
        'attendance_percent': [80],
        'sleep_hours': [7],
        'num_exams_practiced': [3]
    })
    prob_by_hours.append(model.predict_proba(test_data)[0][1])

ax4.plot(study_range, [p*100 for p in prob_by_hours], 'b-', linewidth=2)
ax4.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% Threshold')
ax4.set_xlabel('Study Hours')
ax4.set_ylabel('Pass Probability (%)')
ax4.set_title('Pass Probability vs Study Hours')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('student_prediction_analysis.png', dpi=150, bbox_inches='tight')
print("  ✓ Saved: student_prediction_analysis.png")
