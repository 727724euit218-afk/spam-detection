"""
INTERNSHIP TASK -4: Machine Learning Model Implementation
Spam Email Detection - Simple Console Output Version

This version runs without Unicode characters for better Windows console compatibility.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

print("\n" + "=" * 80)
print("  INTERNSHIP TASK -4: Machine Learning Model Implementation")
print("  Spam Email Detection using Scikit-Learn")
print("=" * 80 + "\n")

# Create dataset
print("Step 1: Creating dataset...")
data = {
    'email': [
        # Spam emails (20)
        'Congratulations! You have won a $1000 gift card. Click here to claim now!',
        'URGENT: Your account will be suspended. Verify your identity immediately.',
        'Make money fast! Work from home and earn $5000 per week!',
        'Free prize! You are the lucky winner. Call now to claim your reward.',
        'Get cheap medications online. No prescription needed. Order now!',
        'Lose weight fast with this amazing pill. Limited time offer!',
        'You have inherited $10 million. Contact us to claim your inheritance.',
        'Click here for free iPhone! Limited stock available.',
        'Earn extra cash working from home. No experience required!',
        'Your PayPal account has been compromised. Reset password immediately.',
        'Congratulations! You won the lottery. Send your details to claim.',
        'Get rich quick! Invest in cryptocurrency and double your money.',
        'Free vacation to Bahamas! Click to book your trip now.',
        'Your computer is infected with virus. Download antivirus now.',
        'Hot singles in your area want to meet you. Join now!',
        'Claim your free gift card worth $500. Limited time only.',
        'Make $10000 monthly working part time from home.',
        'Your package is waiting. Pay shipping fee to receive.',
        'Congratulations! You have been selected for a special offer.',
        'Get discount medications delivered to your door. Order now!',
        
        # Ham emails (30)
        'Hi, can we schedule a meeting for tomorrow at 3 PM?',
        'The project report is attached. Please review and provide feedback.',
        'Reminder: Team lunch on Friday at the new restaurant downtown.',
        'Your order #12345 has been shipped and will arrive in 3-5 days.',
        'Thank you for your purchase. Your receipt is attached.',
        'Meeting notes from today\'s discussion are available in the shared folder.',
        'Please find the updated presentation slides for Monday\'s meeting.',
        'Your subscription renewal is coming up next month.',
        'Welcome to our newsletter! Here are this week\'s updates.',
        'Your flight booking confirmation for trip to New York.',
        'The quarterly report has been finalized and is ready for review.',
        'Reminder: Your dentist appointment is scheduled for next Tuesday.',
        'Thank you for attending our webinar. The recording is now available.',
        'Your package has been delivered. Please confirm receipt.',
        'Team meeting rescheduled to Wednesday at 2 PM.',
        'Your monthly statement is now available in your account.',
        'Congratulations on completing the training program!',
        'Please review the attached contract and sign if you agree.',
        'Your reservation at the restaurant has been confirmed.',
        'The system maintenance is scheduled for this weekend.',
        'Your library books are due next week. Please return or renew.',
        'Thank you for your feedback. We appreciate your input.',
        'The conference agenda has been updated. Please check the website.',
        'Your password has been successfully changed.',
        'Reminder: Submit your timesheet by end of day Friday.',
        'Your application has been received and is under review.',
        'The new employee handbook is available on the intranet.',
        'Your insurance policy renewal notice is attached.',
        'Please complete the survey about your recent experience.',
        'The office will be closed on Monday for the holiday.'
    ],
    'label': ['spam'] * 20 + ['ham'] * 30
}

df = pd.DataFrame(data)
print("[OK] Dataset created with {} emails".format(len(df)))
print("  - Spam: {}".format((df['label'] == 'spam').sum()))
print("  - Ham: {}".format((df['label'] == 'ham').sum()))

# Preprocess
print("\nStep 2: Preprocessing data...")
X = df['email']
y = df['label']
vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
X_vectorized = vectorizer.fit_transform(X)
print("[OK] Text vectorized with {} features".format(X_vectorized.shape[1]))

# Split data
print("\nStep 3: Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42, stratify=y
)
print("[OK] Training set: {} emails".format(X_train.shape[0]))
print("[OK] Testing set: {} emails".format(X_test.shape[0]))

# Train models
print("\nStep 4: Training models...")
print("=" * 70)

models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Support Vector Machine': SVC(kernel='linear', random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label='spam')
    recall = recall_score(y_test, y_pred, pos_label='spam')
    f1 = f1_score(y_test, y_pred, pos_label='spam')
    
    results[name] = {
        'model': model,
        'predictions': y_pred,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    print("\n{}:".format(name))
    print("  Accuracy:  {:.4f} ({:.2f}%)".format(accuracy, accuracy*100))
    print("  Precision: {:.4f}".format(precision))
    print("  Recall:    {:.4f}".format(recall))
    print("  F1-Score:  {:.4f}".format(f1))

print("\n" + "=" * 70)

# Find best model
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1-Score': [results[m]['f1_score'] for m in results.keys()]
})

best_model_name = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
best_accuracy = comparison_df['Accuracy'].max()
print("\n[BEST MODEL] {} with {:.2f}% accuracy".format(best_model_name, best_accuracy*100))

# Classification report
print("\nStep 5: Classification Report")
print("=" * 60)
best_predictions = results[best_model_name]['predictions']
print(classification_report(y_test, best_predictions, target_names=['Ham', 'Spam']))

# Confusion matrix
cm = confusion_matrix(y_test, best_predictions, labels=['ham', 'spam'])
print("\nConfusion Matrix for {}:".format(best_model_name))
print("=" * 40)
print("True Negatives (Ham as Ham):   {}".format(cm[0][0]))
print("False Positives (Ham as Spam): {}".format(cm[0][1]))
print("False Negatives (Spam as Ham): {}".format(cm[1][0]))
print("True Positives (Spam as Spam): {}".format(cm[1][1]))

# Test with new emails
print("\n\nStep 6: Testing with New Emails")
print("=" * 80)

test_emails = [
    "Congratulations! You won a free iPhone. Click here to claim.",
    "Hi, let's meet for coffee tomorrow at 10 AM.",
    "URGENT: Your bank account needs verification. Act now!",
    "The meeting has been rescheduled to next Monday.",
    "Make money fast! No experience needed. Start today!"
]

best_model = results[best_model_name]['model']
test_vectorized = vectorizer.transform(test_emails)
predictions = best_model.predict(test_vectorized)

for i, (email, prediction) in enumerate(zip(test_emails, predictions), 1):
    status = "[SPAM]" if prediction == 'spam' else "[HAM]"
    print("\n{}. Email: {}".format(i, email))
    print("   Prediction: {}".format(status))

print("\n" + "=" * 80)

# Generate visualizations
print("\nStep 7: Generating visualizations...")

# Class distribution
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sns.countplot(data=df, x='label', palette='viridis')
plt.title('Email Class Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Email Type', fontsize=12)
plt.ylabel('Count', fontsize=12)

plt.subplot(1, 2, 2)
df['label'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'])
plt.title('Email Class Proportion', fontsize=14, fontweight='bold')
plt.ylabel('')

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: class_distribution.png")

# Model performance
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

for idx, (ax, metric, color) in enumerate(zip(axes.flat, metrics, colors)):
    ax.bar(comparison_df['Model'], comparison_df[metric], color=color, alpha=0.7)
    ax.set_title(metric, fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=10)
    ax.set_ylim([0, 1.1])
    ax.tick_params(axis='x', rotation=15)
    
    for i, v in enumerate(comparison_df[metric]):
        ax.text(i, v + 0.02, '{:.3f}'.format(v), ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: model_performance.png")

# Confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham', 'Spam'], 
            yticklabels=['Ham', 'Spam'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - {}'.format(best_model_name), fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: confusion_matrix.png")

# Final summary
print("\n\n" + "=" * 80)
print("  [TASK COMPLETED SUCCESSFULLY]")
print("=" * 80)
print("\nSummary:")
print("  * Total Models Trained: {}".format(len(results)))
print("  * Best Model: {}".format(best_model_name))
print("  * Best Accuracy: {:.2f}%".format(best_accuracy*100))
print("  * Total Emails: {}".format(len(df)))
print("  * Features: {}".format(X_vectorized.shape[1]))
print("\nOutput Files:")
print("  * class_distribution.png")
print("  * model_performance.png")
print("  * confusion_matrix.png")
print("\n" + "=" * 80 + "\n")
