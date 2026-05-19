# IceGuard AI: Machine Learning-Based Anchor Ice Risk Prediction for Hydropower Systems

IceGuard AI is a production-style machine learning system designed to predict the risk of anchor ice formation in hydropower river environments. It utilizes environmental and hydrological variables to provide real-time risk assessments.

## 🚀 Features

- **Synthetic Data Generation:** Physics-based simulation of environmental data.
- **XGBoost ML Model:** High-performance classification model trained on 10,000 samples.
- **Interactive Dashboard:** Built with Streamlit for inference, evaluation, and exploration.
- **What-If Simulator:** Dynamically test scenarios and observe risk changes.

## 📁 Project Structure

```
iceguard_ai/
├── data_generator.py   # Generates synthetic physics-based dataset
├── train_model.py      # ML pipeline (Train/Test, Evaluation, Saving)
├── app.py              # Streamlit dashboard
├── model.pkl           # Saved XGBoost model (generated after training)
├── utils.py            # Visualization and metric helpers
├── requirements.txt    # Python dependencies
├── .gitignore          # Git exclusion rules
├── LICENSE             # MIT License
├── CONTRIBUTING.md     # Contribution guidelines
└── README.md           # Project documentation
```

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/iceguard-ai.git
   cd iceguard-ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Data & Train Model:**
   ```bash
   python train_model.py
   ```
   This will create `anchor_ice_data.csv` and `model.pkl` (both are ignored by git).

4. **Launch the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

## ☁️ Deployment

This project is optimized for deployment on **Streamlit Cloud**:
1. Push this project to a public GitHub repository.
2. Login to [Streamlit Cloud](https://share.streamlit.io/).
3. Connect your repository and deploy `app.py`.
4. *Note: Ensure the training script is run or a pre-trained model is included if you want immediate inference.*

## 🧠 Model Information

The system uses an **XGBoost Classifier** to predict `anchor_ice_risk` (Binary).
- **Inputs:** Air/Water Temperature, Flow Rate, Wind Speed, Humidity, etc.
- **Physics Logic:** Lower temperatures and lower flow rates increase the probability of anchor ice formation.

## 📊 App Pages

1. **Prediction Interface:** Real-time inference with probability gauge.
2. **Model Performance:** Confusion matrix, feature importance, and classification report.
3. **Data Insights:** Seasonal trends and correlation analysis.
4. **What-If Simulator:** Interactive scenario testing.
