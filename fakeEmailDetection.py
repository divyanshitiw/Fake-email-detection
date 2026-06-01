import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Step 1: Sample Email Dataset (Tum apna CSV bhi use kar sakte ho)
data = {
    'text': [
        "Win a free iPhone now!",  # spam
        "Meeting scheduled at 3 PM.",  # ham
        "Congratulations! You've been selected!",  # spam
        "Don't forget the team lunch tomorrow.",  # ham
        "URGENT! Your account has been compromised.",  # spam
        "Can we reschedule our meeting?",  # ham
        "Limited time offer, act now!",  # spam
        "Here’s the report you asked for.",  # ham
    ],
    'label': [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = fake/spam, 0 = real/ham
}

df = pd.DataFrame(data)

# Step 2: Split data
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 3: Convert text to numerical format using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 4: Train logistic regression model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Step 5: Evaluate the model
y_pred = model.predict(X_test_vec)

print("📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

# Step 6: Predict on new email samples
new_emails = [
    "Claim your free gift card now!",
    "Please find the attached invoice for the last month."
]
new_emails_vec = vectorizer.transform(new_emails)
predictions = model.predict(new_emails_vec)

for email, pred in zip(new_emails, predictions):
    print(f"\n📧 '{email}' => {'Fake/Spam' if pred == 1 else 'Real'}")
