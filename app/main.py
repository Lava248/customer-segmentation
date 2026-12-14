
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import joblib
import pandas as pd
import io
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from fastapi.responses import StreamingResponse
from app.schemas import CustomerInput

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

DATA_PATH = BASE_DIR / "data" / "customer_segmentation_dataset.csv"

# Load trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Create FastAPI application
app = FastAPI(title="Customer Segmentation API")

# Allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Customer Segmentation API is running!"
    }


# Predict new customer
@app.post("/predict")
def predict_customer(customer: CustomerInput):

    # Prepare customer data
    new_customer = pd.DataFrame(
        [[customer.annual_income, customer.spending_score]],
        columns=["AnnualIncome_k", "SpendingScore"]
    )

    # Scale customer data
    scaled_customer = scaler.transform(new_customer)

    # Predict cluster
    prediction = model.predict(scaled_customer)

    return {
        "predicted_cluster": int(prediction[0]),
        "customer_income": customer.annual_income,
        "spending_score": customer.spending_score
    }


# Generate customer cluster graph
@app.get("/cluster-graph")
def cluster_graph(income: float = None, spending: float = None):

    # Load original dataset
    df = pd.read_csv(DATA_PATH)

    # Select features
    X = df[["AnnualIncome_k", "SpendingScore"]]

    # Scale original data
    X_scaled = scaler.transform(X)

    # Get cluster labels
    labels = model.predict(X_scaled)

    # Create graph
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot existing customers
    ax.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="viridis",
        s=50,
        alpha=0.8,
        label="Existing Customers"
    )

    # Plot centroids
    centroids = model.cluster_centers_

    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        color="red",
        marker="X",
        s=200,
        label="Centroids"
    )

    # Plot new customer if provided
    if income is not None and spending is not None:

        new_customer = pd.DataFrame(
            [[income, spending]],
            columns=["AnnualIncome_k", "SpendingScore"]
        )

        # Scale new customer
        new_scaled = scaler.transform(new_customer)

        # Plot new customer position
        ax.scatter(
            new_scaled[:, 0],
            new_scaled[:, 1],
            color="white",
            edgecolors="black",
            marker="*",
            s=350,
            label="New Customer",
            zorder=5
        )

    ax.set_xlabel("Annual Income (Scaled)")
    ax.set_ylabel("Spending Score (Scaled)")
    ax.set_title("Customer Segmentation - K-Means")

    ax.legend()
    ax.grid(alpha=0.2)

    # Convert graph into PNG image
    image_buffer = io.BytesIO()

    fig.savefig(
        image_buffer,
        format="png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    image_buffer.seek(0)

    return StreamingResponse(
        image_buffer,
        media_type="image/png"
    )
