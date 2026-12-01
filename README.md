# Privacy-Preserving Federated Learning

**Capstone Project | Galgotias University**  
*Durgesh Giri & Abhishek Meena*

This repository contains the complete implementation of the proposed research paper:  
**"Privacy Preservation Using Federated Learning: Balancing Model Performance on Non-IID Data with Communication Efficiency"**

---

## 🌟 Key Features Implemented

1. **Shared Body + Personal Head Architecture**:  
   CNN feature extractor with `GroupNorm` (DP-compatible) trained collaboratively, with a private local classification head mitigating client drift on Non-IID data.
2. **Bandwidth-Aware Dynamic Tiers**:
   - **Tier 1 (1 Mbps Rural Clinic)**: 5% sparse upload.
   - **Tier 2 (5 Mbps Mobile Device)**: 10% sparse upload.
   - **Tier 3 (20 Mbps City Hospital)**: 20% sparse upload.
3. **8-bit Stochastic Quantization & 2-bit Position Labels**:  
   Slashes combined upload & download communication overhead by over **83%**.
4. **Local Leftovers (Error Feedback Buffer)**:  
   Preserves untransmitted gradients locally across rounds to maintain high convergence accuracy.
5. **Dirichlet Non-IID Skew Generator**:  
   Simulates label heterogeneity ($\alpha = 0.1, 0.5, 1.0$) matching Figure 4 of the research paper.
6. **Streamlit Interactive Dashboard**:  
   Full visual web application tracking live convergence curves, worst-10% client fairness, and auto-populating Table 4 & Table 5.

---

## 🚀 How to Run the Project

### Option A: Launch Interactive Streamlit Dashboard (Recommended for Demos & Viva)
Run this single command in terminal:
```bash
streamlit run app.py
```
This will open the dashboard in your web browser at `http://localhost:8501`.

### Option B: Run Command-Line Simulation
```bash
python run_simulation.py --dataset MNIST --rounds 8 --alpha 0.1 --mode proposed
```

To run baseline comparison:
```bash
python run_simulation.py --dataset MNIST --rounds 8 --alpha 0.1 --mode fedavg
```

---

## 📂 Project Structure

```text
Capstone_Project_code/
│
├── app.py                 # Streamlit Interactive Web Application
├── models.py              # CNN with GroupNorm & Split Body/Head Architecture
├── dataset.py             # Dirichlet Non-IID Data Partitioning (MNIST & CIFAR-10)
├── compression.py         # 8-bit Quantization, Tier Manager, & Error Buffers
├── fl_engine.py           # Core Federated Simulation Engine
├── run_simulation.py      # CLI experiment runner
├── requirements.txt       # Dependencies
└── results/               # Auto-saved experiment JSON logs for Tables 4 & 5
```
