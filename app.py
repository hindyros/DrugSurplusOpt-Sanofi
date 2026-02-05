"""
Pharmaceutical Inventory Optimization Prototype
================================================
A decision-support tool for optimizing pharmaceutical inventory allocation
across sell, donate, and destroy channels using ML-predicted risk scores.

Author: Data Science Team
Assumptions:
- Synthetic data represents realistic pharmaceutical inventory batches
- ML predictions are simulated using correlated random variables
- Optimization uses continuous relaxation (can be extended to integer)
- Social impact is monetized via lambda trade-off parameter
"""

import streamlit as st
import pandas as pd
import numpy as np
import cvxpy as cp
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =============================================================================
# CONFIGURATION
# =============================================================================

SEED = 42
N_BATCHES = 50
PRODUCTS = ["Aspirin 100mg", "Metformin 500mg", "Lisinopril 10mg", "Omeprazole 20mg", "Atorvastatin 40mg"]
MIN_SELL_DAYS = 15  # Minimum days to expiry for selling

# Confidence level thresholds based on prediction std deviation
CONFIDENCE_THRESHOLDS = {
    "high": 0.10,   # std < 0.10 → High confidence
    "medium": 0.20  # std < 0.20 → Medium, else Low
}


# =============================================================================
# DATA GENERATION
# =============================================================================

@st.cache_data
def generate_synthetic_data(n_batches: int = N_BATCHES, seed: int = SEED) -> pd.DataFrame:
    """
    Generate synthetic pharmaceutical inventory batch data.
    
    Each batch has quantity, expiry, eligibility flags, and cost/revenue parameters.
    Data distributions are designed to create interesting optimization trade-offs.
    """
    np.random.seed(seed)
    
    data = {
        "batch_id": [f"BATCH-{i:04d}" for i in range(1, n_batches + 1)],
        "product_name": np.random.choice(PRODUCTS, n_batches),
        "quantity": np.random.randint(100, 5001, n_batches),
        "days_to_expiry": np.random.randint(1, 181, n_batches),
        "donation_eligible": np.random.choice([True, False], n_batches, p=[0.7, 0.3]),
        "destruction_cost_per_unit": np.round(np.random.uniform(2, 10, n_batches), 2),
        "selling_price_per_unit": np.round(np.random.uniform(5, 20, n_batches), 2),
        "social_impact_score": np.round(np.random.uniform(1, 5, n_batches), 2),
    }
    
    return pd.DataFrame(data)


# =============================================================================
# ML PREDICTION SIMULATION
# =============================================================================

@st.cache_data
def simulate_ml_predictions(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """
    Simulate predictions from three ML models for destruction probability.
    
    Model behavior assumptions:
    - Model A (Logistic Regression): Conservative, based primarily on days_to_expiry
    - Model B (Gradient Boosting): More aggressive, incorporates quantity effects
    - Model C (Neural Network): Non-linear, adds noise for uncertainty
    
    Risk increases as days_to_expiry decreases (inverse relationship).
    """
    np.random.seed(seed)
    df = df.copy()
    
    # Normalize days_to_expiry to [0, 1] scale (inverted: fewer days = higher risk)
    max_days = 180
    normalized_expiry = 1 - (df["days_to_expiry"] / max_days)
    
    # Model A: Logistic Regression - primarily expiry-driven
    # Logistic transformation of normalized expiry with small noise
    base_risk_a = 1 / (1 + np.exp(-5 * (normalized_expiry - 0.5)))
    noise_a = np.random.normal(0, 0.05, len(df))
    df["pred_risk_model_A"] = np.clip(base_risk_a + noise_a, 0.01, 0.99)
    
    # Model B: Gradient Boosting - expiry + quantity interaction
    # Higher quantities with low expiry are riskier (harder to move)
    quantity_factor = np.log1p(df["quantity"]) / np.log1p(5000)
    base_risk_b = 0.6 * normalized_expiry + 0.3 * quantity_factor * normalized_expiry
    noise_b = np.random.normal(0, 0.08, len(df))
    df["pred_risk_model_B"] = np.clip(base_risk_b + noise_b, 0.01, 0.99)
    
    # Model C: Neural Network - non-linear with higher variance
    # Captures complex interactions with more uncertainty
    base_risk_c = np.power(normalized_expiry, 1.5) * 0.8 + 0.1
    noise_c = np.random.normal(0, 0.12, len(df))
    df["pred_risk_model_C"] = np.clip(base_risk_c + noise_c, 0.01, 0.99)
    
    # Ensemble statistics
    risk_columns = ["pred_risk_model_A", "pred_risk_model_B", "pred_risk_model_C"]
    df["mean_predicted_risk"] = df[risk_columns].mean(axis=1).round(3)
    df["std_predicted_risk"] = df[risk_columns].std(axis=1).round(3)
    
    # Confidence level based on model agreement (low std = high confidence)
    def get_confidence(std):
        if std < CONFIDENCE_THRESHOLDS["high"]:
            return "High"
        elif std < CONFIDENCE_THRESHOLDS["medium"]:
            return "Medium"
        return "Low"
    
    df["confidence_level"] = df["std_predicted_risk"].apply(get_confidence)
    
    return df


# =============================================================================
# OPTIMIZATION MODEL
# =============================================================================

@st.cache_data
def solve_optimization(
    df: pd.DataFrame,
    lambda_social: float = 2.0,
    donation_capacity_pct: float = 0.30
) -> pd.DataFrame:
    """
    Solve the inventory allocation optimization problem.
    
    Objective: Minimize total cost (destruction + opportunity cost) minus value generated
    
    min Σ_i [ c_destroy_i * x_destroy_i 
              - (1 - p_i) * r_sell_i * x_sell_i 
              - λ * s_donate_i * x_donate_i ]
    
    Where:
    - c_destroy * x_destroy: Direct cost of destruction (always applies)
    - (1-p) * r_sell * x_sell: Expected selling revenue, discounted by risk
      (high-risk items have lower expected value)
    - λ * s_donate * x_donate: Social value from donations
    
    Subject to:
    - x_sell + x_donate + x_destroy = quantity (inventory conservation)
    - x_donate ≤ δ_i * Q_i (donation eligibility)
    - Σ x_donate ≤ D_max (donation capacity)
    - x_sell = 0 if days_to_expiry < 15 (expiry constraint)
    - All variables ≥ 0
    
    Returns dataframe with optimal decisions.
    """
    df = df.copy()
    n = len(df)
    
    # Extract parameters
    Q = df["quantity"].values.astype(float)
    p = df["mean_predicted_risk"].values
    c_destroy = df["destruction_cost_per_unit"].values
    r_sell = df["selling_price_per_unit"].values
    s_donate = df["social_impact_score"].values
    delta = df["donation_eligible"].astype(float).values
    days_to_expiry = df["days_to_expiry"].values
    
    # Donation capacity as percentage of total inventory
    D_max = donation_capacity_pct * Q.sum()
    
    # Decision variables
    x_sell = cp.Variable(n, nonneg=True)
    x_donate = cp.Variable(n, nonneg=True)
    x_destroy = cp.Variable(n, nonneg=True)
    
    # Objective function
    # Key insight: destruction cost is NOT weighted by p (we always pay to destroy)
    # Selling revenue IS discounted by (1-p): high-risk items are harder to sell
    # This creates correct incentives:
    #   - Low-risk items: high selling value, should sell
    #   - High-risk items: low selling value, consider donate/destroy
    #   - Donations: always valuable (social impact)
    objective = cp.Minimize(
        cp.sum(cp.multiply(c_destroy, x_destroy))              # Destruction cost (always applies)
        - cp.sum(cp.multiply((1 - p) * r_sell, x_sell))        # Expected revenue (discounted by risk)
        - lambda_social * cp.sum(cp.multiply(s_donate, x_donate))  # Social impact value
    )
    
    # Constraints
    constraints = [
        # Inventory conservation: all quantity must be allocated
        x_sell + x_donate + x_destroy == Q,
        
        # Donation eligibility: can only donate if eligible
        x_donate <= cp.multiply(delta, Q),
        
        # Donation capacity: total donations limited
        cp.sum(x_donate) <= D_max,
    ]
    
    # Expiry constraint: cannot sell if too close to expiry
    # For batches with days_to_expiry < MIN_SELL_DAYS, force x_sell = 0
    sell_eligible = (days_to_expiry >= MIN_SELL_DAYS).astype(float)
    constraints.append(x_sell <= cp.multiply(sell_eligible, Q))
    
    # Solve the problem using SCS solver (installed with cvxpy)
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve(solver=cp.SCS, verbose=False)
        
        if problem.status in ["optimal", "optimal_inaccurate"]:
            df["x_sell"] = np.round(x_sell.value, 0).astype(int)
            df["x_donate"] = np.round(x_donate.value, 0).astype(int)
            df["x_destroy"] = np.round(x_destroy.value, 0).astype(int)
            
            # Ensure rounding doesn't violate conservation constraint
            # Adjust x_destroy to absorb rounding errors
            df["x_destroy"] = df["quantity"] - df["x_sell"] - df["x_donate"]
            df["x_destroy"] = df["x_destroy"].clip(lower=0)
            
            # Determine recommended action (argmax of allocations)
            def get_recommendation(row):
                actions = {"Sell": row["x_sell"], "Donate": row["x_donate"], "Destroy": row["x_destroy"]}
                return max(actions, key=actions.get)
            
            df["recommended_action"] = df.apply(get_recommendation, axis=1)
            df["optimization_status"] = "Optimal"
        else:
            df["x_sell"] = 0
            df["x_donate"] = 0
            df["x_destroy"] = df["quantity"]
            df["recommended_action"] = "Destroy"
            df["optimization_status"] = f"Failed: {problem.status}"
            
    except Exception as e:
        df["x_sell"] = 0
        df["x_donate"] = 0
        df["x_destroy"] = df["quantity"]
        df["recommended_action"] = "Destroy"
        df["optimization_status"] = f"Error: {str(e)}"
    
    return df


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_allocation_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create stacked bar chart showing quantity allocation by action."""
    
    # Aggregate by action
    allocation_data = pd.DataFrame({
        "Action": ["Sell", "Donate", "Destroy"],
        "Quantity": [df["x_sell"].sum(), df["x_donate"].sum(), df["x_destroy"].sum()]
    })
    
    colors = {"Sell": "#2ecc71", "Donate": "#3498db", "Destroy": "#e74c3c"}
    
    fig = px.bar(
        allocation_data,
        x="Action",
        y="Quantity",
        color="Action",
        color_discrete_map=colors,
        title="Total Quantity Allocation by Action",
        text="Quantity"
    )
    
    fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
    fig.update_layout(
        showlegend=False,
        yaxis_title="Units",
        xaxis_title="",
        height=400
    )
    
    return fig


def create_risk_scatter_plot(df: pd.DataFrame) -> go.Figure:
    """Create scatter plot of days to expiry vs predicted risk, colored by recommendation."""
    
    colors = {"Sell": "#2ecc71", "Donate": "#3498db", "Destroy": "#e74c3c"}
    
    fig = px.scatter(
        df,
        x="days_to_expiry",
        y="mean_predicted_risk",
        color="recommended_action",
        color_discrete_map=colors,
        size="quantity",
        hover_data=["batch_id", "product_name", "quantity", "confidence_level"],
        title="Days to Expiry vs Predicted Risk",
        labels={
            "days_to_expiry": "Days to Expiry",
            "mean_predicted_risk": "Mean Predicted Risk",
            "recommended_action": "Recommendation"
        }
    )
    
    # Add vertical line at sell threshold
    fig.add_vline(
        x=MIN_SELL_DAYS,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"Min Sell Days ({MIN_SELL_DAYS})",
        annotation_position="top"
    )
    
    fig.update_layout(height=500)
    
    return fig


def create_product_breakdown_chart(df: pd.DataFrame) -> go.Figure:
    """Create grouped bar chart showing allocation breakdown by product."""
    
    product_summary = df.groupby("product_name")[["x_sell", "x_donate", "x_destroy"]].sum().reset_index()
    product_summary = product_summary.melt(
        id_vars=["product_name"],
        value_vars=["x_sell", "x_donate", "x_destroy"],
        var_name="Action",
        value_name="Quantity"
    )
    product_summary["Action"] = product_summary["Action"].map({
        "x_sell": "Sell", "x_donate": "Donate", "x_destroy": "Destroy"
    })
    
    colors = {"Sell": "#2ecc71", "Donate": "#3498db", "Destroy": "#e74c3c"}
    
    fig = px.bar(
        product_summary,
        x="product_name",
        y="Quantity",
        color="Action",
        color_discrete_map=colors,
        barmode="group",
        title="Allocation by Product",
        labels={"product_name": "Product", "Quantity": "Units"}
    )
    
    fig.update_layout(height=400, xaxis_tickangle=-45)
    
    return fig


def create_confidence_pie_chart(df: pd.DataFrame) -> go.Figure:
    """Create pie chart showing distribution of confidence levels."""
    
    confidence_counts = df["confidence_level"].value_counts().reset_index()
    confidence_counts.columns = ["Confidence", "Count"]
    
    colors = {"High": "#27ae60", "Medium": "#f39c12", "Low": "#c0392b"}
    
    fig = px.pie(
        confidence_counts,
        values="Count",
        names="Confidence",
        title="Prediction Confidence Distribution",
        color="Confidence",
        color_discrete_map=colors
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=350)
    
    return fig


# =============================================================================
# STREAMLIT UI
# =============================================================================

def main():
    st.set_page_config(
        page_title="Drug Surplus Optimization",
        page_icon="💊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("💊 Pharmaceutical Inventory Optimization")
    st.markdown("""
    **Decision support tool** for allocating pharmaceutical inventory across sell, donate, 
    and destroy channels using ML-predicted destruction risk.
    """)
    
    # Sidebar controls
    st.sidebar.header("⚙️ Optimization Parameters")
    
    lambda_social = st.sidebar.slider(
        "Social Impact Weight (λ)",
        min_value=0.0,
        max_value=5.0,
        value=2.0,
        step=0.1,
        key="lambda_slider",
        help="Higher values prioritize donations over financial returns"
    )
    
    donation_capacity_pct = st.sidebar.slider(
        "Donation Capacity (% of total)",
        min_value=0.05,
        max_value=0.50,
        value=0.30,
        step=0.05,
        key="donation_slider",
        help="Maximum proportion of inventory that can be donated"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Constraints")
    st.sidebar.markdown(f"""
    - **Min days to sell:** {MIN_SELL_DAYS} days
    - **Donation eligibility:** Per-batch flag
    - **Conservation:** All inventory allocated
    """)
    
    # Generate data and predictions
    with st.spinner("Generating data and running predictions..."):
        df_base = generate_synthetic_data()
        df_predictions = simulate_ml_predictions(df_base)
    
    # Solve optimization
    with st.spinner("Solving optimization..."):
        df_results = solve_optimization(
            df_predictions,
            lambda_social=lambda_social,
            donation_capacity_pct=donation_capacity_pct
        )
    
    # Check optimization status
    status = df_results["optimization_status"].iloc[0]
    if status == "Optimal":
        st.success(f"✅ Optimization solved successfully")
    else:
        st.error(f"⚠️ {status}")
    
    # Key metrics
    st.markdown("### 📊 Key Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_qty = df_results["quantity"].sum()
    
    with col1:
        st.metric("Total Inventory", f"{total_qty:,} units")
    with col2:
        sell_qty = df_results["x_sell"].sum()
        st.metric("To Sell", f"{sell_qty:,}", f"{sell_qty/total_qty*100:.1f}%")
    with col3:
        donate_qty = df_results["x_donate"].sum()
        st.metric("To Donate", f"{donate_qty:,}", f"{donate_qty/total_qty*100:.1f}%")
    with col4:
        destroy_qty = df_results["x_destroy"].sum()
        st.metric("To Destroy", f"{destroy_qty:,}", f"{destroy_qty/total_qty*100:.1f}%")
    with col5:
        # Estimated value (revenue - destruction cost)
        revenue = (df_results["x_sell"] * df_results["selling_price_per_unit"]).sum()
        destroy_cost = (df_results["x_destroy"] * df_results["destruction_cost_per_unit"]).sum()
        net_value = revenue - destroy_cost
        st.metric("Est. Net Financial Impact", f"${net_value:,.0f}")
    
    # Visualizations
    st.markdown("---")
    st.markdown("### 📈 Visualizations")
    
    col_viz1, col_viz2 = st.columns(2)
    
    with col_viz1:
        fig_bar = create_allocation_bar_chart(df_results)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col_viz2:
        fig_confidence = create_confidence_pie_chart(df_results)
        st.plotly_chart(fig_confidence, use_container_width=True)
    
    # Full-width scatter plot
    fig_scatter = create_risk_scatter_plot(df_results)
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Product breakdown
    fig_product = create_product_breakdown_chart(df_results)
    st.plotly_chart(fig_product, use_container_width=True)
    
    # Results table
    st.markdown("---")
    st.markdown("### 📋 Batch-Level Results")
    
    # Prepare display table
    display_cols = [
        "batch_id", "product_name", "days_to_expiry", "quantity",
        "mean_predicted_risk", "confidence_level",
        "x_sell", "x_donate", "x_destroy", "recommended_action"
    ]
    
    df_display = df_results[display_cols].copy()
    df_display.columns = [
        "Batch ID", "Product", "Days to Expiry", "Quantity",
        "Predicted Risk", "Confidence",
        "Sell", "Donate", "Destroy", "Recommendation"
    ]
    
    # Highlight based on recommendation
    def highlight_recommendation(row):
        colors = {
            "Sell": "background-color: rgba(46, 204, 113, 0.3)",
            "Donate": "background-color: rgba(52, 152, 219, 0.3)",
            "Destroy": "background-color: rgba(231, 76, 60, 0.3)"
        }
        return [colors.get(row["Recommendation"], "")] * len(row)
    
    styled_df = df_display.style.apply(highlight_recommendation, axis=1)
    styled_df = styled_df.format({
        "Predicted Risk": "{:.1%}",
        "Quantity": "{:,}",
        "Sell": "{:,}",
        "Donate": "{:,}",
        "Destroy": "{:,}"
    })
    
    st.dataframe(styled_df, use_container_width=True, height=500)
    
    # Download results
    st.markdown("---")
    col_dl1, col_dl2 = st.columns([1, 4])
    with col_dl1:
        csv = df_results.to_csv(index=False)
        st.download_button(
            label="📥 Download Results (CSV)",
            data=csv,
            file_name="optimization_results.csv",
            mime="text/csv"
        )
    
    # Model details expander
    with st.expander("📖 Model Details"):
        st.markdown("""
        ### Optimization Formulation
        
        **Objective Function:**
        ```
        min Σᵢ [ cᵢᵈᵉˢᵗʳᵒʸ · xᵈᵉˢᵗʳᵒʸ - (1-pᵢ) · rᵢˢᵉˡˡ · xˢᵉˡˡ - λ · sᵢᵈᵒⁿᵃᵗᵉ · xᵈᵒⁿᵃᵗᵉ ]
        ```
        
        **Interpretation:**
        - **Destruction cost** `cᵈᵉˢᵗʳᵒʸ · xᵈᵉˢᵗʳᵒʸ`: Always incurred (no risk discount)
        - **Selling revenue** `(1-p) · rˢᵉˡˡ · xˢᵉˡˡ`: Expected value discounted by risk
          - Low-risk items (p ≈ 0) → Full selling price
          - High-risk items (p ≈ 1) → Near-zero expected value
        - **Social impact** `λ · sᵈᵒⁿᵃᵗᵉ · xᵈᵒⁿᵃᵗᵉ`: Donation value (weighted by λ)
        
        **Constraints:**
        - **Conservation:** xˢᵉˡˡ + xᵈᵒⁿᵃᵗᵉ + xᵈᵉˢᵗʳᵒʸ = Qᵢ ∀i
        - **Eligibility:** xᵈᵒⁿᵃᵗᵉ ≤ δᵢ · Qᵢ ∀i
        - **Capacity:** Σᵢ xᵈᵒⁿᵃᵗᵉ ≤ Dᵐᵃˣ
        - **Expiry:** xˢᵉˡˡ = 0 if days < 15
        
        ---
        
        ### ML Models (Simulated)
        
        | Model | Type | Characteristics |
        |-------|------|-----------------|
        | A | Logistic Regression | Conservative, expiry-driven |
        | B | Gradient Boosting | Incorporates quantity effects |
        | C | Neural Network | Non-linear, higher variance |
        
        **Confidence Levels:**
        - High: σ < 0.10 (models agree)
        - Medium: 0.10 ≤ σ < 0.20
        - Low: σ ≥ 0.20 (models disagree)
        """)


if __name__ == "__main__":
    main()
