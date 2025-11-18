from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)

# Train model function
def train_model():
    np.random.seed(42)
    n_samples = 1000
    
    X = np.column_stack([
        np.random.uniform(800, 5000, n_samples),
        np.random.randint(1, 6, n_samples),
        np.random.randint(1, 5, n_samples),
        np.random.uniform(0, 50, n_samples),
        np.random.uniform(1, 10, n_samples)
    ])
    
    y = (X[:, 0] * 150 + 
         X[:, 1] * 20000 + 
         X[:, 2] * 15000 + 
         -X[:, 3] * 1000 + 
         X[:, 4] * 10000 + 
         np.random.normal(0, 20000, n_samples))
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    return model, scaler

model, scaler = train_model()

@app.route('/')
def home():
    return render_template('main.html')

@app.route('/predictor')
def predictor():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        features = np.array([[
            float(data['square_feet']),
            float(data['bedrooms']),
            float(data['bathrooms']),
            float(data['age']),
            float(data['location_score'])
        ]])
        
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        feature_names = ['Square Feet', 'Bedrooms', 'Bathrooms', 'Age', 'Location Score']
        importances = model.feature_importances_
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'feature_importances': {
                name: round(imp * 100, 1) 
                for name, imp in zip(feature_names, importances)
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)