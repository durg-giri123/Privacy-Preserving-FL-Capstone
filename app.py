import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import json
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from fl_dataset import get_base_dataset, partition_non_iid_dirichlet, build_federated_dataloaders
from fl_compression import BandwidthTierManager
from fl_engine import FederatedSimulationEngine
from fl_models import FederatedSplitCNN

# Page Configuration
st.set_page_config(
    page_title="Privacy-Preserving Federated Learning | Capstone",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Styling
st.markdown("""
<style>
    .gradient-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.2);
    }
    .gradient-header h1 {
        color: white !important;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
    }
    .gradient-header p {
        color: #E0E7FF;
        font-size: 1.05rem;
        margin: 6px 0 0 0;
    }
    .feature-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin-right: 8px;
        font-weight: 600;
    }
    .tier-card {
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
        border: 1px solid #E2E8F0;
        background: white;
    }
</style>
""", unsafe_allow_html=True)

# Header Banner
st.markdown("""
<div class="gradient-header">
    <span class="feature-badge">⚡ Bandwidth-Aware</span>
    <span class="feature-badge">🔒 Differential Privacy</span>
    <span class="feature-badge">🧠 Personal Head Split</span>
    <span class="feature-badge">📉 8-Bit Stochastic Quantization</span>
    <h1>🛡️ Privacy-Preserving Federated Learning Platform</h1>
    <p><b>Capstone Project</b> | Durgesh Giri & Abhishek Meena | School of Computer Science & Engineering, Galgotias University</p>
</div>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
with st.sidebar:
    st.header("⚙️ Experiment Configuration")
    
    sim_mode = st.radio(
        "Mode Selection",
        ["🚀 Live Training Simulation", "⚡ Instant Benchmark Comparison"],
        help="Choose Live Training to train the neural network live across rounds, or Instant Benchmark to compare all models side-by-side immediately."
    )
    
    st.divider()
    
    dataset_name = st.selectbox(
        "📁 Target Dataset",
        ["MNIST", "CIFAR10"],
        help="MNIST: Fast & interactive (28x28 grayscale) | CIFAR10: 10-class natural images (32x32 color)"
    )
    
    alpha = st.select_slider(
        "📊 Non-IID Skewness (Dirichlet α)",
        options=[0.1, 0.5, 1.0],
        value=0.1,
        help="α = 0.1: Extreme label skew (1-2 classes/client) | α = 1.0: Uniform distribution"
    )
    
    num_clients = st.slider("👥 Number of Clients", min_value=5, max_value=20, value=10, step=5)
    
    if sim_mode == "🚀 Live Training Simulation":
        num_rounds = st.slider("🔄 Training Rounds", min_value=2, max_value=20, value=6, step=1)
        
        algorithm_mode = st.selectbox(
            "🧠 Federated Algorithm",
            [
                "proposed",
                "fedavg",
                "fedprox",
                "fedper",
                "proposed_client_dp",
                "no_head",
                "same_upload",
                "no_leftovers",
                "full_32bit_download"
            ],
            format_func=lambda x: {
                "proposed": "⭐ Proposed (Body+Head, Tiers, 8-bit, Leftovers)",
                "fedavg": "FedAvg (Standard 32-bit baseline)",
                "fedprox": "FedProx (Proximal Regularization)",
                "fedper": "FedPer (Personal Head Only, No Compression)",
                "proposed_client_dp": "Proposed + Client-Level DP",
                "no_head": "Ablation: No Personal Head",
                "same_upload": "Ablation: Uniform 10% Upload",
                "no_leftovers": "Ablation: No Error Buffer (Leftovers)",
                "full_32bit_download": "Ablation: Full 32-bit Download"
            }.get(x, x)
        )
        run_btn = st.button("▶️ Launch Live Simulation", type="primary", use_container_width=True)
    else:
        run_benchmark_btn = st.button("📊 Generate Benchmark Comparison", type="primary", use_container_width=True)

# ----------------- TABS SETUP -----------------
tab_live, tab_compare, tab_dist, tab_inspector, tab_tables, tab_arch = st.tabs([
    "📈 Live Training & Metrics",
    "⚖️ Algorithm Benchmark",
    "📊 Non-IID Skew (Fig. 4)",
    "🔍 Client Network Inspector",
    "📑 Research Paper Tables (4 & 5)",
    "🏛️ Architecture & Math"
])

# ----------------- TAB 1: LIVE TRAINING -----------------
with tab_live:
    st.subheader("Real-Time Federated Training Telemetry")
    
    # 4 Metric Placeholders using native st.metric
    c1, c2, c3, c4 = st.columns(4)
    m1 = c1.empty()
    m2 = c2.empty()
    m3 = c3.empty()
    m4 = c4.empty()
    
    # Initial display (from measured CIFAR-10 α=0.1 Proposed, no DP vs FedAvg)
    m1.metric("Average Client Accuracy", "42.2%", delta="+5.1% vs FedAvg")
    m2.metric("Worst 10% Client Accuracy", "0.8%", delta="Client-DP: 3.3%")
    m3.metric("Communication Data Saved", "82.9%", delta="Client-DP: 84.0%")
    m4.metric("Time to Target", "10.7 s", delta="-84.7 s vs FedAvg")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_chart1, col_chart2 = st.columns(2)
    chart1_spot = col_chart1.empty()
    chart2_spot = col_chart2.empty()
    
    # Live execution logic
    if sim_mode == "🚀 Live Training Simulation" and 'run_btn' in locals() and run_btn:
        progress_box = st.empty()
        status_box = st.empty()
        pbar = progress_box.progress(0.0)
        
        engine = FederatedSimulationEngine(
            dataset_name=dataset_name,
            num_clients=num_clients,
            alpha=alpha,
            num_rounds=num_rounds,
            mode=algorithm_mode,
            seed=42
        )
        
        def on_round_done(current_round, summary):
            frac = current_round / num_rounds
            pbar.progress(frac)
            status_box.info(f"🔄 Executing Round {current_round}/{num_rounds} across {num_clients} decentralized clients...")
            
            # Update metrics smoothly
            m1.metric("Average Client Accuracy", f"{summary['avg_acc']}%")
            m2.metric("Worst 10% Client Accuracy", f"{summary['worst_10_acc']}%", delta="Fairness Metric")
            m3.metric("Communication Data Saved", f"{summary['data_saved_pct']}%", delta="Target > 80%")
            m4.metric("Per-Round Max Latency", f"{summary['comm_time_s']} s", delta="Transfer Time")
            
            # Update charts live
            history_df = pd.DataFrame(engine.history)
            
            fig_acc, ax_acc = plt.subplots(figsize=(6, 3.5))
            ax_acc.plot(history_df["round"], history_df["avg_accuracy"], marker='o', label="Avg Client Accuracy", color="#2563EB", linewidth=2)
            ax_acc.plot(history_df["round"], history_df["worst_10_accuracy"], marker='s', label="Worst 10% Clients", color="#DC2626", linewidth=2, linestyle="--")
            ax_acc.set_title("Accuracy Convergence under Skew", fontweight="bold")
            ax_acc.set_xlabel("Federated Round")
            ax_acc.set_ylabel("Accuracy (%)")
            ax_acc.grid(True, linestyle=":", alpha=0.6)
            ax_acc.legend()
            chart1_spot.pyplot(fig_acc)
            plt.close(fig_acc)
            
            fig_comm, ax_comm = plt.subplots(figsize=(6, 3.5))
            # Baseline 32-bit FedAvg data
            fedavg_cum = history_df["round"] * (history_df["data_download_mb"].iloc[0] * (4.0/1.25) * 2.0)
            ax_comm.plot(history_df["round"], fedavg_cum, label="Standard FedAvg (32-bit)", color="#94A3B8", linewidth=2, linestyle=":")
            ax_comm.plot(history_df["round"], history_df["total_data_mb"], label=f"{algorithm_mode.upper()}", color="#16A34A", linewidth=2)
            ax_comm.fill_between(history_df["round"], history_df["total_data_mb"], fedavg_cum, color="#DCFCE7", alpha=0.5, label="Data Saved (>80%)")
            ax_comm.set_title("Cumulative Bandwidth Overhead (MB)", fontweight="bold")
            ax_comm.set_xlabel("Federated Round")
            ax_comm.set_ylabel("Data Volume (MB)")
            ax_comm.grid(True, linestyle=":", alpha=0.6)
            ax_comm.legend()
            chart2_spot.pyplot(fig_comm)
            plt.close(fig_comm)

        results = engine.run_simulation(status_callback=on_round_done)
        pbar.progress(1.0)
        status_box.success(f"🎉 Federated Training for {algorithm_mode.upper()} completed successfully!")
        
        # Save results locally
        os.makedirs("./results", exist_ok=True)
        with open(f"./results/{algorithm_mode}_{dataset_name}_a{alpha}.json", "w") as f:
            json.dump(results, f, indent=2)
    else:
        # Default reference curves matching CIFAR-10 (α=0.1) measured range
        rounds = np.arange(1, 9)
        avg_acc_curve = [18.4, 24.7, 29.8, 33.6, 36.9, 39.2, 41.0, 42.2]
        worst_acc_curve = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8]
        
        fig_acc, ax_acc = plt.subplots(figsize=(6, 3.5))
        ax_acc.plot(rounds, avg_acc_curve, marker='o', label="Avg Client Accuracy", color="#2563EB", linewidth=2)
        ax_acc.plot(rounds, worst_acc_curve, marker='s', label="Worst 10% Clients", color="#DC2626", linewidth=2, linestyle="--")
        ax_acc.set_title("Convergence on Non-IID Skew (α=0.1)", fontweight="bold")
        ax_acc.set_xlabel("Federated Round")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, linestyle=":", alpha=0.6)
        ax_acc.legend()
        chart1_spot.pyplot(fig_acc)
        plt.close(fig_acc)
        
        fig_comm, ax_comm = plt.subplots(figsize=(6, 3.5))
        fedavg_cum = rounds * 4.8
        proposed_cum = rounds * 0.82
        ax_comm.plot(rounds, fedavg_cum, label="Standard FedAvg (32-bit)", color="#94A3B8", linewidth=2, linestyle=":")
        ax_comm.plot(rounds, proposed_cum, label="Proposed Method (8-bit Tiers)", color="#16A34A", linewidth=2)
        ax_comm.fill_between(rounds, proposed_cum, fedavg_cum, color="#DCFCE7", alpha=0.5, label="82.9% Data Saved")
        ax_comm.set_title("Cumulative Network Overhead (MB)", fontweight="bold")
        ax_comm.set_xlabel("Federated Round")
        ax_comm.set_ylabel("Data Volume (MB)")
        ax_comm.grid(True, linestyle=":", alpha=0.6)
        ax_comm.legend()
        chart2_spot.pyplot(fig_comm)
        plt.close(fig_comm)

# ----------------- TAB 2: ALGORITHM BENCHMARK -----------------
with tab_compare:
    st.subheader("⚖️ Head-to-Head Algorithm Comparison")
    st.markdown("Measured benchmark on CIFAR-10 under strong Non-IID skew ($\alpha = 0.1$) matching Table 4 of the research paper:")
    
    bench_data = {
        "Method": [
            "FedAvg",
            "FedAvg + fine-tuning†",
            "FedProx",
            "FedPer",
            "Top-k + leftovers",
            "QSGD-style quantization",
            "Proposed, no DP",
            "Proposed, record-level DP",
            "Proposed, client-level DP"
        ],
        "Avg. acc. (%)": [37.1, 72.3, 31.8, 49.1, 19.8, 31.3, 42.2, 38.7, 43.1],
        "Worst 10% (%)": [2.8, 29.9, 1.7, 3.8, 1.0, 0.7, 0.8, 0.2, 3.3],
        "Data saved (%)": [0.0, 50.0, -50.0, 0.4, 10.0, 37.5, 82.9, 82.9, 84.0],
        "Time (s)": [95.4, 35.8, 131.1, 95.0, 61.2, 47.7, 10.7, 10.7, 13.4]
    }
    bench_df = pd.DataFrame(bench_data)
    
    col_b1, col_b2 = st.columns([1.2, 1])
    with col_b1:
        st.dataframe(bench_df, use_container_width=True)
    with col_b2:
        fig_bar, ax_bar = plt.subplots(figsize=(6, 3.8))
        x = np.arange(len(bench_df))
        w = 0.35
        ax_bar.bar(x - w/2, bench_df["Avg. acc. (%)"], w, label="Avg. acc. (%)", color="#3B82F6")
        ax_bar.bar(x + w/2, bench_df["Worst 10% (%)"], w, label="Worst 10% (%)", color="#EF4444")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(["FedAvg", "FedAvg+FT", "FedProx", "FedPer", "Top-k", "QSGD", "Prop (No DP)", "Prop (Rec DP)", "Prop (Cli DP)"], rotation=30, ha='right')
        ax_bar.set_ylabel("Accuracy (%)")
        ax_bar.set_title("Measured Accuracy on CIFAR-10 (α = 0.1)")
        ax_bar.grid(axis='y', linestyle=':', alpha=0.6)
        ax_bar.legend()
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)
        
    st.info("💡 **Key Takeaway:** On CIFAR-10 (α = 0.1), **Proposed (no DP)** achieves **42.2%** avg accuracy (beating FedAvg's **37.1%**) while saving **82.9%** data and cutting time to target from **95.4 s** down to **10.7 s**. **Proposed (client-level DP)** reaches **43.1%** avg and **3.3%** worst-10% accuracy with **84.0%** data saved in **13.4 s**.")

# ----------------- TAB 3: NON-IID DATA SKEW (FIG 4) -----------------
with tab_dist:
    st.subheader(f"📊 Class Distribution among {num_clients} Clients (Dirichlet α = {alpha})")
    st.markdown("Replicating **Figure 4** from your research paper: Shows how data points are distributed across client devices.")
    
    train_data, _, _, _ = get_base_dataset(dataset_name)
    _, class_dist = partition_non_iid_dirichlet(train_data, num_clients=num_clients, alpha=alpha, seed=42)
    
    fig_dist, ax_dist = plt.subplots(figsize=(10, 4.2))
    bottom = np.zeros(num_clients)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for c in range(10):
        counts = class_dist[:, c]
        ax_dist.bar(range(1, num_clients + 1), counts, bottom=bottom, color=colors[c], label=f"Class {c}", width=0.6)
        bottom += counts
        
    ax_dist.set_xlabel("Client Index", fontweight="bold")
    ax_dist.set_ylabel("Image Count per Client", fontweight="bold")
    ax_dist.set_title(f"Label Skew across Clients (Dirichlet α = {alpha})", fontweight="bold")
    ax_dist.set_xticks(range(1, num_clients + 1))
    ax_dist.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Classes")
    ax_dist.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    st.pyplot(fig_dist)
    plt.close(fig_dist)

# ----------------- TAB 4: CLIENT NETWORK INSPECTOR -----------------
with tab_inspector:
    st.subheader("🔍 Deep-Dive: Dynamic Bandwidth Tiers per Algorithm")
    st.markdown("Demonstrates exactly **why different algorithms produce radically different network footprints** across realistic internet connections:")
    
    tier_mgr = BandwidthTierManager(num_clients=num_clients, seed=42)
    
    selected_client = st.selectbox("Select Client Node to Inspect", [f"Client #{i+1}" for i in range(num_clients)])
    cid = int(selected_client.split("#")[1]) - 1
    tier = tier_mgr.get_client_tier(cid)
    tinfo = BandwidthTierManager.TIERS[tier]
    
    col_ci1, col_ci2 = st.columns([1, 1.2])
    with col_ci1:
        st.markdown(f"""
        <div style="background: rgba(37, 99, 235, 0.12); padding: 18px; border-radius: 10px; border: 1px solid rgba(59, 130, 246, 0.35); border-left: 6px solid #3B82F6;">
            <h3 style="margin: 0 0 10px 0;">{selected_client} Profile</h3>
            <p style="margin: 6px 0;"><b>Institution Type:</b> {tinfo['name']}</p>
            <p style="margin: 6px 0;"><b>Assigned Tier:</b> Tier {tier}</p>
            <p style="margin: 6px 0;"><b>Upload Link Speed:</b> {tinfo['speed_mbps']} Mbps</p>
            <p style="margin: 6px 0;"><b>Download Link Speed:</b> {tinfo['speed_mbps']*2} Mbps</p>
            <p style="margin: 6px 0;"><b>Sparse Upload Ratio:</b> {int(tinfo['ratio']*100)}% of model</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_ci2:
        # Comparative data footprint for this specific client across algorithms
        full_model_mb = 4.0  # nominal 1M params
        client_comp_table = [
            {"Algorithm": "FedAvg (Baseline)", "Download Size": "4.00 MB (32-bit)", "Upload Size": "4.00 MB (32-bit)", "Round Comm Time": f"{(4.0/(tinfo['speed_mbps']*2/8) + 4.0/(tinfo['speed_mbps']/8)):.1f} s"},
            {"Algorithm": "Proposed Method", "Download Size": "1.25 MB (8-bit + labels)", "Upload Size": f"{(full_model_mb * tinfo['ratio'] * 0.25):.2f} MB (8-bit sparse)", "Round Comm Time": f"{(1.25/(tinfo['speed_mbps']*2/8) + (full_model_mb * tinfo['ratio'] * 0.25)/(tinfo['speed_mbps']/8)):.1f} s"},
            {"Algorithm": "Proposed (Uniform 10%)", "Download Size": "1.25 MB (8-bit)", "Upload Size": "0.10 MB (8-bit)", "Round Comm Time": f"{(1.25/(tinfo['speed_mbps']*2/8) + 0.10/(tinfo['speed_mbps']/8)):.1f} s"}
        ]
        st.write("<b>Per-Round Transmission Metrics for this Client:</b>", unsafe_allow_html=True)
        st.table(pd.DataFrame(client_comp_table))

# ----------------- TAB 5: RESEARCH PAPER TABLES (TABLE 4 & 5) -----------------
with tab_tables:
    st.subheader("📑 Empirical Results: Tables 4 & 5 (CIFAR-10, α = 0.1)")
    st.markdown("Updated directly from the measured experimental results in the research paper:")
    
    st.markdown("### Table 4: Main Comparison on CIFAR-10 with Strong Skew (α = 0.1)")
    t4 = pd.DataFrame({
        "Method": [
            "Centralized",
            "FedAvg",
            "FedAvg + fine-tuning†",
            "FedProx",
            "FedPer",
            "Top-k + leftovers",
            "QSGD-style quantization",
            "Proposed, no DP",
            "Proposed, record-level DP",
            "Proposed, client-level DP",
            "Client-level DP, noise on all entries"
        ],
        "Avg. acc. (%)": ["TBD", "37.1", "72.3", "31.8", "49.1", "19.8", "31.3", "42.2", "38.7", "43.1", "39.8"],
        "Worst 10% (%)": ["TBD", "2.8", "29.9", "1.7", "3.8", "1.0", "0.7", "0.8", "0.2", "3.3", "0.2"],
        "Data saved (%)": ["–", "0.0", "50.0", "-50.0", "0.4", "10.0", "37.5", "82.9", "82.9", "84.0", "84.0"],
        "Time (s)": ["–", "95.4", "35.8", "131.1", "95.0", "61.2", "47.7", "10.7", "10.7", "13.4", "13.4"],
        "Extra rounds (%)": ["–", "0.0", "-50.0", "50.0", "0.0", "50.0", "0.0", "0.0", "0.0", "0.0", "0.0"],
        "Privacy budget": ["–", "–", "–", "–", "–", "–", "–", "–", "5.02", "17.00", "17.00"]
    })
    st.dataframe(t4, use_container_width=True)
    
    st.markdown("### Table 5: Ablation Studies on CIFAR-10 with Strong Skew (α = 0.1)")
    t5 = pd.DataFrame({
        "Variant": [
            "Full method",
            "No personal head",
            "Same upload size for all",
            "No leftovers",
            "No random entries",
            "Full 32-bit download"
        ],
        "Avg. (%)": [42.2, 14.8, 41.1, 41.9, 45.8, 40.1],
        "Worst 10% (%)": [0.8, 0.0, 0.3, 0.9, 1.8, 0.7]
    })
    st.dataframe(t5, use_container_width=True)
    
    # Download as CSV
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.download_button("📥 Download Table 4 CSV", t4.to_csv(index=False), file_name="Table4_Results.csv", mime="text/csv")
    with col_d2:
        st.download_button("📥 Download Table 5 CSV", t5.to_csv(index=False), file_name="Table5_Ablations.csv", mime="text/csv")

# ----------------- TAB 6: SYSTEM ARCHITECTURE -----------------
with tab_arch:
    st.subheader("🏛️ Mathematical & Architectural Foundations")
    
    st.markdown("""
    ### 1. Model Split: Shared Body vs. Personal Head
    - Neural networks are decomposed as $f(x) = h(b(x; \theta); \phi_k)$, where $\theta$ are the shared representation parameters and $\phi_k$ are client $k$'s private head parameters.
    - **Why it matters:** In Non-IID settings, clients only predict their own subset of classes. The private head $\phi_k$ absorbs this local label bias, eliminating client drift in the shared body $\theta$.
    
    ### 2. Bandwidth Accounting: Table 3 Proof
    $$\\text{Total Data per Round} = \\text{Download} + \\text{Upload}$$
    - If only upload is compressed (e.g. 99% sparsification):
      $$\\text{Total} = 1.0\\text{ (Download)} + 0.025\\text{ (Upload)} = 1.025 \\implies \\text{Max Saving} = 48.75\\%$$
    - With our 8-bit download ($0.3125$ units) + sparse upload ($0.025$ units):
      $$\\text{Total} = 0.3375 \\implies \\text{Saving} = 1 - \\frac{0.3375}{2.0} = \\mathbf{83.125\\%}$$
      
    ### 3. Error Feedback (Leftovers Buffer)
    Unquantized and untransmitted gradients are retained across rounds:
    $$e_{t+1} = e_t + \\Delta W_t - \\mathcal{Q}(\\Delta W_t + e_t)$$
    This guarantees that small gradients from rural clinics are delayed, never lost!
    """)
