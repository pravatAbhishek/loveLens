import numpy as np
from sklearn.ensemble import RandomForestClassifier
import random

X = []
y = []

def generate_sample():
    talk = random.randint(0, 2)
    reply = random.randint(0, 2)
    meet = random.randint(0, 1)
    initiate = random.randint(0, 2)
    interest = random.randint(0, 2)
    confidence = random.randint(1, 5)

    score = (
        talk +
        reply +
        meet * 2 +
        initiate +
        interest +
        confidence
    )

    if score >= 9:
        label = "Yes"
    elif score >= 6:
        label = "Maybe"
    else:
        label = "No"

    return [talk, reply, meet, initiate, interest, confidence], label

# Generate dataset
for _ in range(300):
    features, label = generate_sample()
    X.append(features)
    y.append(label)

X = np.array(X)
y = np.array(y)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X, y)

def predict_outcome(features):
    features = np.array(features).reshape(1, -1)

    probabilities = model.predict_proba(features)[0]
    classes = model.classes_

    probs = {
        cls: round(prob , 2)
        for cls, prob in zip(classes, probabilities)
    }

    prediction = max(probs, key=probs.get)

    return prediction, probs
