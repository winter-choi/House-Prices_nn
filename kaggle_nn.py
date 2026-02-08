import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# --- [STEP 1] 데이터 로드 및 전처리 (기존과 동일) ---
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 타겟 로그 변환 및 특성 선택
y_log = np.log1p(train['SalePrice'].values.reshape(-1, 1)).astype(float)
numeric_features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']
categorical_features = ['MSZoning', 'Neighborhood']

# 인코딩 및 스케일링
all_data = pd.concat((train[numeric_features + categorical_features],
                      test[numeric_features + categorical_features]))
all_data = pd.get_dummies(all_data)
all_data = all_data.fillna(all_data.mean())

X_train_raw = all_data[:len(train)].values.astype(float)
X_test_raw = all_data[len(train):].values.astype(float)

X_min = X_train_raw.min(axis=0)
X_max = X_train_raw.max(axis=0)
X_train_scaled = (X_train_raw - X_min) / (X_max - X_min + 1e-9)
X_test_scaled = (X_test_raw - X_min) / (X_max - X_min + 1e-9)

n_features = X_train_scaled.shape[1]

# --- [STEP 2] 뉴럴 네트워크 모델 정의 및 학습 (여기 삽입!) ---
# 기존의 W, b 초기화 및 for 루프 코드는 이제 필요 없으므로 삭제하거나 주석 처리하세요.

model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(n_features,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# 실제 학습 시작
history = model.fit(X_train_scaled, y_log, 
                    epochs=100, 
                    batch_size=32, 
                    validation_split=0.2, 
                    verbose=1)

# --- [STEP 3] 예측 및 결과 저장 ---
test_pred_log = model.predict(X_test_scaled)
# 중요: 결과가 2차원 배열로 나오므로 flatten()을 써서 1차원으로 펴줍니다.
final_predictions = np.expm1(test_pred_log).flatten()

submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': final_predictions
})
submission.to_csv('my_submission_nn.csv', index=False)
print("딥러닝 모델 예측 완료!")