import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib

INPUT_CSV = Path("data/processed/lunge_labeled_features.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "lunge_mlp.pth"
SCALER_PATH = MODEL_DIR / "lunge_scaler.pkl"

df = pd.read_csv(INPUT_CSV)

feature_cols = [
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle",
    "torso_angle",
    "left_knee_ankle_x_diff",
    "right_knee_ankle_x_diff",
    "hip_width",
    "knee_width",
    "ankle_width",
    "left_leg_length",
    "right_leg_length",
]

X = df[feature_cols].values
y = df["label_id"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

joblib.dump(scaler, SCALER_PATH)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


class LungeMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.model(x)


model = LungeMLP(input_size=len(feature_cols), num_classes=3)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50

for epoch in range(epochs):
    model.train()

    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test)
            preds = torch.argmax(test_outputs, dim=1)
            acc = accuracy_score(y_test.numpy(), preds.numpy())

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {loss.item():.4f} Test Acc: {acc:.4f}")

torch.save(model.state_dict(), MODEL_PATH)

print()
print("모델 저장 완료")
print(f"모델 경로: {MODEL_PATH}")
print(f"스케일러 경로: {SCALER_PATH}")

model.eval()
with torch.no_grad():
    outputs = model(X_test)
    preds = torch.argmax(outputs, dim=1)

print()
print("최종 정확도:", accuracy_score(y_test.numpy(), preds.numpy()))
print()
print(classification_report(
    y_test.numpy(),
    preds.numpy(),
    target_names=["normal", "shallow", "torso_lean"]
))