import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.decomposition import PCA

from data_utils import load_iris_data, preprocess_and_split
from custom_knn import CustomKNNClassifier

# Set page configuration with a premium theme
st.set_page_config(
    page_title="AI Data Classifier | DecodeLabs",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS (No purple or violet colors used - Teal/Emerald botanic theme)
st.markdown("""
    <style>
    /* Main body background and fonts */
    .stApp {
        background-color: #0b0f19;
        color: #f8fafc;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Metric Card styling */
    .metric-card {
        background-color: #1f2937;
        border: 1px solid #374151;
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #10b981; /* Emerald */
        margin-bottom: 5px;
    }
    .metric-label {
        font-size: 0.875rem;
        color: #9ca3af;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Headers and titles */
    h1, h2, h3 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }
    .main-title {
        background: linear-gradient(135deg, #10b981 0%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 800 !important;
        margin-bottom: 0px !important;
        padding-bottom: 10px !important;
    }
    .subtitle {
        color: #9ca3af;
        font-size: 1.15rem;
        margin-bottom: 40px;
    }
    
    /* Buttons and tabs styling */
    .stButton>button {
        background-color: #10b981 !important;
        color: white !important;
        border-radius: 8px !important;
        border: none !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background-color: #059669 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.2) !important;
    }
    </style>
""", unsafe_style_html=True)

# ----------------- DATA PREPARATION -----------------
# Load dataset and cache it
df = load_iris_data()
X_train_scaled, X_test_scaled, y_train, y_test, scaler = preprocess_and_split(df)
target_names = ["Setosa", "Versicolor", "Virginica"]

# Sidebar settings
st.sidebar.markdown("<h2 style='color:#10b981; margin-top:0;'>⚙️ Configurations</h2>", unsafe_style_html=True)

# Model selection toggle
model_option = st.sidebar.selectbox(
    "Choose Model Implementation",
    ("Custom KNN (NumPy from scratch)", "Scikit-Learn KNeighborsClassifier")
)

# K-Value slider
k_val = st.sidebar.slider(
    "Select Hyperparameter K (Neighbors)",
    min_value=1,
    max_value=25,
    value=5,
    step=1
)

st.sidebar.markdown("<hr style='border:1px solid #1f2937;'>", unsafe_style_html=True)
st.sidebar.markdown("<h3 style='color:#06b6d4;'>🌸 Input Measurements (cm)</h3>", unsafe_style_html=True)

# Sliders for feature input based on dataset ranges
sepal_len = st.sidebar.slider("Sepal Length", float(df["sepal_length"].min()), float(df["sepal_length"].max()), 5.8, 0.1)
sepal_wid = st.sidebar.slider("Sepal Width", float(df["sepal_width"].min()), float(df["sepal_width"].max()), 3.0, 0.1)
petal_len = st.sidebar.slider("Petal Length", float(df["petal_length"].min()), float(df["petal_length"].max()), 4.35, 0.1)
petal_wid = st.sidebar.slider("Petal Width", float(df["petal_width"].min()), float(df["petal_width"].max()), 1.3, 0.1)

# Main Page Header
st.markdown("<h1 class='main-title'>Iris Data Classification Using AI</h1>", unsafe_style_html=True)
st.markdown("<p class='subtitle'>DecodeLabs Industrial Training - KNN Supervised Learning Dashboard</p>", unsafe_style_html=True)

# Instantiate models
if "Custom" in model_option:
    model = CustomKNNClassifier(n_neighbors=k_val)
else:
    model = KNeighborsClassifier(n_neighbors=k_val, metric='euclidean')

# Train model
model.fit(X_train_scaled, y_train)

# Scale user input
raw_input = np.array([[sepal_len, sepal_wid, petal_len, petal_wid]])
standardized_input = scaler.transform(raw_input)

# Live prediction
prediction = model.predict(standardized_input)[0]
predicted_species = target_names[prediction]

# Species colors (Teal/Emerald/Cyan themed)
species_colors = {
    "Setosa": "#10b981",       # Emerald
    "Versicolor": "#06b6d4",   # Cyan
    "Virginica": "#3b82f6"     # Sky blue
}

# ----------------- SECTION 1: LIVE PREDICTION CARD -----------------
st.markdown("### 🔮 Real-Time Classifier Output")
pred_col1, pred_col2 = st.columns([2, 3])

with pred_col1:
    st.markdown(f"""
        <div style="background-color: #111827; border: 2px solid {species_colors[predicted_species]}; padding: 25px; border-radius: 16px; text-align: center; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);">
            <div style="font-size: 1.1rem; color: #9ca3af; font-weight: 600; text-transform: uppercase;">Predicted Species</div>
            <div style="font-size: 3.5rem; font-weight: 800; color: {species_colors[predicted_species]}; margin: 15px 0;">{predicted_species}</div>
            <div style="background-color: #1f2937; padding: 10px; border-radius: 8px; font-size: 0.9rem; color: #d1d5db;">
                Using <strong>{model_option.split(' ')[0]} model</strong> (K = {k_val})
            </div>
        </div>
    """, unsafe_style_html=True)

with pred_col2:
    # Feature scaling comparison plot
    features = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
    comparison_df = pd.DataFrame({
        "Feature": features,
        "Raw Input (cm)": raw_input[0],
        "Standard Scaled (Z-Score)": standardized_input[0]
    })
    
    # Plotly bar chart to visualize feature scaling effect
    fig_scale = go.Figure()
    fig_scale.add_trace(go.Bar(
        x=features, y=comparison_df["Raw Input (cm)"],
        name="Raw Input (cm)", marker_color="#06b6d4", opacity=0.8
    ))
    fig_scale.add_trace(go.Bar(
        x=features, y=comparison_df["Standard Scaled (Z-Score)"],
        name="Standardized (Z-Score)", marker_color="#10b981", opacity=0.8
    ))
    fig_scale.update_layout(
        title="<b>The Gatekeeper: Feature Scaling Comparison</b>",
        bgroupmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=250,
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937")
    )
    st.plotly_chart(fig_scale, use_container_width=True)

st.markdown("<hr style='border:1px solid #1f2937; margin: 40px 0;'>", unsafe_style_html=True)

# ----------------- SECTION 2: MODEL PERFORMANCE -----------------
st.markdown("### 📊 Model Evaluation Metrics")

# Evaluation on test set
test_preds = model.predict(X_test_scaled)
acc = accuracy_score(y_test, test_preds)
prec = precision_score(y_test, test_preds, average='macro', zero_division=0)
rec = recall_score(y_test, test_preds, average='macro', zero_division=0)
f1 = f1_score(y_test, test_preds, average='macro', zero_division=0)

m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{acc*100:.1f}%</div><div class="metric-label">Accuracy</div></div>', unsafe_style_html=True)
with m_col2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{prec*100:.1f}%</div><div class="metric-label">Precision (Macro)</div></div>', unsafe_style_html=True)
with m_col3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{rec*100:.1f}%</div><div class="metric-label">Recall (Macro)</div></div>', unsafe_style_html=True)
with m_col4:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{f1*100:.1f}%</div><div class="metric-label">F1-Score (Macro)</div></div>', unsafe_style_html=True)

st.markdown("<br>", unsafe_style_html=True)

plot_col1, plot_col2 = st.columns(2)

with plot_col1:
    # 1. Confusion Matrix Heatmap
    st.markdown("#### Confusion Matrix Heatmap")
    cm = confusion_matrix(y_test, test_preds)
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Samples"),
        x=target_names,
        y=target_names,
        color_continuous_scale="Viridis",
        text_auto=True
    )
    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc"),
        margin=dict(l=20, r=20, t=30, b=20),
        height=320
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with plot_col2:
    # 2. Elbow Curve for tuning K
    st.markdown("#### Tuning: Elbow Curve (Error Rate vs. K)")
    k_range = list(range(1, 20))
    errors = []
    
    # Calculate error rates for different K values using the selected implementation
    for k in k_range:
        if "Custom" in model_option:
            temp_model = CustomKNNClassifier(n_neighbors=k)
        else:
            temp_model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        
        temp_model.fit(X_train_scaled, y_train)
        preds = temp_model.predict(X_test_scaled)
        # Error rate is 1 - Accuracy
        errors.append(1.0 - accuracy_score(y_test, preds))
        
    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(
        x=k_range, y=errors,
        mode='lines+markers',
        line=dict(color='#10b981', width=3),
        marker=dict(size=8, color='#06b6d4'),
        name="Error Rate"
    ))
    # Highlight selected K
    fig_elbow.add_trace(go.Scatter(
        x=[k_val], y=[errors[k_val-1]],
        mode='markers',
        marker=dict(size=14, color='#ef4444', symbol='circle-open', line=dict(width=3)),
        name=f"Current K = {k_val}"
    ))
    fig_elbow.update_layout(
        xaxis_title="K Value (Neighbors)",
        yaxis_title="Error Rate (1 - Accuracy)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc"),
        margin=dict(l=20, r=20, t=30, b=20),
        height=320,
        xaxis=dict(gridcolor="#1f2937", tickmode='linear', tick0=1, dtick=2),
        yaxis=dict(gridcolor="#1f2937")
    )
    st.plotly_chart(fig_elbow, use_container_width=True)

st.markdown("<hr style='border:1px solid #1f2937; margin: 40px 0;'>", unsafe_style_html=True)

# ----------------- SECTION 3: DECISION BOUNDARY & SCATTER -----------------
st.markdown("### 🎨 Spatial Decision Boundaries")
boundary_col1, boundary_col2 = st.columns([3, 2])

with boundary_col1:
    st.markdown("#### Decision Boundary (Petal Length vs. Petal Width)")
    
    # Extract training data features for Petal Length (index 2) and Petal Width (index 3)
    # We train a 2D model strictly for boundary visualization in 2D
    X_train_2d = X_train_scaled[:, [2, 3]]
    
    if "Custom" in model_option:
        boundary_model = CustomKNNClassifier(n_neighbors=k_val)
    else:
        boundary_model = KNeighborsClassifier(n_neighbors=k_val, metric='euclidean')
        
    boundary_model.fit(X_train_2d, y_train)
    
    # Create boundary mesh grid
    x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
    y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))
                         
    # Predict mesh grid labels
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = boundary_model.predict(grid_points)
    Z = Z.reshape(xx.shape)
    
    # Plot using Matplotlib and Seaborn for detailed contour decision boundary
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor('#0b0f19')
    ax.set_facecolor('#111827')
    
    # Custom color map representing classes
    cmap = plt.cm.get_cmap('viridis', 3)
    
    # Draw contours
    contour = ax.contourf(xx, yy, Z, alpha=0.3, cmap=cmap)
    
    # Plot scatter training points
    scatter = ax.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train, 
                         cmap=cmap, edgecolor='#f8fafc', linewidth=0.5, s=40)
                         
    # Plot user current input point (petal features index 2 and 3)
    user_petal_scaled = standardized_input[0, [2, 3]]
    ax.scatter(user_petal_scaled[0], user_petal_scaled[1], color='#ef4444', 
               edgecolor='white', s=120, marker='*', label='Current Input')
               
    # Decorate axes
    ax.set_xlabel("Petal Length (Standardized)", color='#f8fafc', fontsize=9)
    ax.set_ylabel("Petal Width (Standardized)", color='#f8fafc', fontsize=9)
    ax.tick_params(colors='#9ca3af', labelsize=8)
    ax.spines['bottom'].set_color('#1f2937')
    ax.spines['left'].set_color('#1f2937')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(color='#1f2937', linestyle='--', linewidth=0.5)
    
    # Custom Legend
    handles, labels = scatter.legend_elements()
    legend_labels = ["Setosa", "Versicolor", "Virginica"]
    legend = ax.legend(handles, legend_labels, loc="upper left", 
                       facecolor='#1f2937', edgecolor='#374151')
    plt.setp(legend.get_texts(), color='#f8fafc', fontsize=8)
    ax.legend(loc="upper left", labelcolor='#f8fafc', facecolor='#1f2937', edgecolor='#374151')
    
    st.pyplot(fig)

with boundary_col2:
    st.markdown("#### Proximity & Math Principle")
    
    concept_explanation = """
    **How does K-Nearest Neighbors work?**
    
    KNN uses the **Proximity Principle**: *“Similar things exist in close proximity.”*
    
    1. **Lazy Learning**: The model does not derive formal logic rules during training. It simply memorizes the coordinate space of the training dataset.
    2. **Euclidean Distance Math**:
       When a new query point (like your slider inputs) is submitted, the model computes the distance to all $N$ training samples:
       $$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$
    3. **Majority Voting**:
       It selects the $K$ points closest to the query point and takes a vote. In this dashboard:
       - **K Selected**: **`""" + str(k_val) + """`**
       - **Prediction Result**: **`""" + predicted_species + """`**
    
    *Standard scaling is vital so that larger metric dimensions (like Sepal Length) do not overwhelm smaller ones (like Petal Width) during distance addition.*
    """
    st.markdown(concept_explanation)
    
st.markdown("<div style='text-align:center; padding: 20px; color:#9ca3af; font-size:0.8rem; border-top:1px solid #1f2937; margin-top:50px;'>DecodeLabs Industrial Training Project 2 - Powered by Antigravity Kit. All rights reserved.</div>", unsafe_style_html=True)
