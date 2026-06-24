import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import nltk
from nltk.corpus import stopwords

# Download NLTK resources
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Setting plot style
sns.set_theme(style="whitegrid")

def clean_text(text):
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', str(text).lower())
    # Remove stopwords
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

def run_classification_pipeline():
    print("--- Starting Support Ticket Classification Pipeline ---")

    # 1. Data Loading
    print("Step 1: Loading dataset...")
    df = pd.read_csv('customer_support_tickets.csv')

    # 2. Data Preprocessing
    print("Step 2: Preprocessing text data...")
    # Combine Subject and Description for better context
    df['Full_Text'] = df['Ticket Subject'].fillna('') + " " + df['Ticket Description'].fillna('')
    df['Cleaned_Text'] = df['Full_Text'].apply(clean_text)

    # 3. Exploratory Data Analysis
    print("Step 3: Generating EDA visualizations...")
    
    # Distribution of Ticket Types
    plt.figure(figsize=(12, 6))
    sns.countplot(data=df, x='Ticket Type', palette='viridis', hue='Ticket Type', legend=False)
    plt.title('Distribution of Support Ticket Types', fontsize=16)
    plt.xticks(rotation=45)
    plt.savefig('ticket_type_distribution.png', bbox_inches='tight')
    plt.close()

    # Distribution of Ticket Priorities
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Ticket Priority', palette='magma', hue='Ticket Priority', legend=False)
    plt.title('Distribution of Ticket Priorities', fontsize=16)
    plt.savefig('priority_distribution.png', bbox_inches='tight')
    plt.close()

    # 4. Model Training (Classification by Ticket Type)
    print("Step 4: Training Classification Model (Ticket Type)...")
    
    # Vectorization
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['Cleaned_Text'])
    y = df['Ticket Type']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # 5. Evaluation
    print("Step 5: Evaluating model...")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"   - Accuracy: {accuracy:.4f}")

    # Confusion Matrix Visualization
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clf.classes_, yticklabels=clf.classes_)
    plt.title('Confusion Matrix - Ticket Type Classification', fontsize=16)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('confusion_matrix_type.png', bbox_inches='tight')
    plt.close()

    # 6. Priority Classification (Secondary Model)
    print("Step 6: Training Priority Classification Model...")
    y_priority = df['Ticket Priority']
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y_priority, test_size=0.2, random_state=42)
    
    clf_p = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_p.fit(X_train_p, y_train_p)
    
    y_pred_p = clf_p.predict(X_test_p)
    accuracy_p = accuracy_score(y_test_p, y_pred_p)
    print(f"   - Priority Classification Accuracy: {accuracy_p:.4f}")

    # 7. Save Results
    with open('task_2_results.txt', 'w') as f:
        f.write("TASK 2: SUPPORT TICKET CLASSIFICATION RESULTS\n")
        f.write("============================================\n\n")
        f.write(f"1. Ticket Type Classification Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"2. Priority Classification Accuracy: {accuracy_p*100:.2f}%\n\n")
        f.write("3. Detailed Classification Report:\n")
        f.write(report)

    print("--- Task 2 execution complete ---")

if __name__ == "__main__":
    run_classification_pipeline()
