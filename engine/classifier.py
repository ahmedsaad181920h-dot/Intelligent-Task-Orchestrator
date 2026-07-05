import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import os

class TaskClassifier:
    """
    A simple NLP-based classifier for categorizing tasks.
    """
    def __init__(self):
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english')),
            ('clf', MultinomialNB()),
        ])
        self.categories = ['Development', 'Meeting', 'Design', 'Urgent', 'Administrative']

    def train_initial_model(self):
        """Trains the model with basic seed data."""
        data = {
            'text': [
                'fix bug in backend login', 'refactor database schema', 'write unit tests for api',
                'sync meeting with client', 'team weekly standup', 'project kickoff call',
                'design new logo', 'create ui wireframes', 'update css styles',
                'CRITICAL: server is down', 'URGENT: fix production crash', 'immediate security patch',
                'file expense reports', 'order office supplies', 'update employee handbook'
            ],
            'label': [
                'Development', 'Development', 'Development',
                'Meeting', 'Meeting', 'Meeting',
                'Design', 'Design', 'Design',
                'Urgent', 'Urgent', 'Urgent',
                'Administrative', 'Administrative', 'Administrative'
            ]
        }
        df = pd.DataFrame(data)
        self.model.fit(df['text'], df['label'])
        print("Initial model trained successfully.")

    def predict(self, task_description):
        """Predicts the category of a given task description."""
        return self.model.predict([task_description])[0]

    def save_model(self, path='models/task_model.pkl'):
        """Saves the trained model to a file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

if __name__ == "__main__":
    classifier = TaskClassifier()
    classifier.train_initial_model()
    
    test_task = "emergency fix for the payment gateway"
    prediction = classifier.predict(test_task)
    print(f"Task: '{test_task}' -> Category: {prediction}")
