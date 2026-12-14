const API_URL = "https://customer-segmentation-wt48.onrender.com";
// Predict customer
async function predictCustomer() {

    const income = Number(document.getElementById("income").value);
    const spending = Number(document.getElementById("spending").value);

    const result = document.getElementById("predictionResult");

    if (!income || !spending) {
        result.textContent = "Please enter both values.";
        return;
    }

    if (income < 15 || income > 100 || spending < 1 || spending > 100) {
        result.textContent = "Income must be 15-100 and spending score 1-100.";
        return;
    }

    result.textContent = "Predicting customer...";

    try {

        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                annual_income: income,
                spending_score: spending
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed");
        }

        // Display prediction result
        result.innerHTML = `
            <h3>Prediction Successful!</h3>
            <p>Customer belongs to Cluster ${data.predicted_cluster}</p>
            <p>Annual Income: ${data.customer_income}k</p>
            <p>Spending Score: ${data.spending_score}</p>
        `;

        // Update graph with new customer position
        const graph = document.getElementById("clusterGraph");

        graph.src = `${API_URL}/cluster-graph?income=${income}&spending=${spending}&t=${Date.now()}`;

    } catch (error) {

        result.textContent = "Error: " + error.message;

    }
}
