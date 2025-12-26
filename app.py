import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
import json
import warnings

warnings.filterwarnings("ignore")

# 页面配置
st.set_page_config(page_title="Breast Cancer Bone Metastasis Prediction", layout="wide")
st.title("Breast Cancer Bone Metastasis Prediction Model")

# ==========================================
# 1. 定义新模型架构 (AutoInt)
# ==========================================

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        self.qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * (1.0 / np.sqrt(self.head_dim))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        x = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        x = self.proj(x)
        return x

class AutoInt(nn.Module):
    def __init__(self, num_cont, cat_dims, embed_dim=16, num_heads=2, num_layers=4, dropout=0.1):
        super().__init__()
        # 确保 embed_dim 能被 num_heads 整除
        if embed_dim % num_heads != 0:
            new_embed_dim = max(8, (embed_dim // num_heads) * num_heads)
            embed_dim = new_embed_dim
        
        self.cont_embed = nn.Linear(num_cont, embed_dim)
        self.cont_bn = nn.BatchNorm1d(num_cont)
        self.cat_embeds = nn.ModuleList([nn.Embedding(dim, embed_dim) for dim in cat_dims])
        self.interaction_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.interaction_layers.append(nn.Sequential(
                nn.LayerNorm(embed_dim),
                MultiHeadSelfAttention(embed_dim, num_heads, dropout)
            ))
        self.output = nn.Sequential(
            nn.Linear((len(cat_dims)+1)*embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        
    def forward(self, cat, cont):
        cont = self.cont_bn(cont)
        cont_embed = self.cont_embed(cont).unsqueeze(1)
        cat_embeds = [embed(cat[:,i]) for i, embed in enumerate(self.cat_embeds)]
        cat_embeds = torch.stack(cat_embeds, dim=1)
        x = torch.cat([cont_embed, cat_embeds], dim=1)
        for layer in self.interaction_layers:
            x = layer(x) + x
        x = x.flatten(start_dim=1)
        return self.output(x)

# ==========================================
# 2. 加载资源 (Load Resources)
# ==========================================

@st.cache_resource
def load_resources():
    # 1. 定义类别维度 (Category Dimensions)
    # 这些维度必须与您的训练数据完全一致。
    # 这里的列表基于您之前提供的代码 (17个分类变量)
    categories = [3, 4, 4, 2, 3, 4, 2, 4, 4, 4, 6, 6, 2, 2, 2, 2, 4]

    # 2. 加载标准化器 (Scaler)
    scaler = None
    try:
        # 请确保您已运行之前的保存代码，并生成了 scaler_new.joblib
        scaler = joblib.load('scaler_new.joblib')
    except Exception as e:
        st.error(f"Failed to load scaler: {e}. Make sure 'scaler_new.joblib' is in the folder.")
        return None, None

    # 3. 加载模型 (Model)
    # === 修正部分：使用 fold_results.json 中的正确参数 ===
    model = AutoInt(
        num_cont=3, 
        cat_dims=categories, 
        embed_dim=16,   # 修正为 16
        num_heads=2,    # 修正为 2
        num_layers=4,   # 修正为 4
        dropout=0.1
    )
    
    try:
        # 请确保您已将训练好的模型权重重命名为 model_new.pth 并放在同级目录
        model.load_state_dict(torch.load('model_new.pth', map_location=torch.device('cpu')))
        model.eval()
    except Exception as e:
        st.error(f"Failed to load model weights: {e}. Make sure 'model_new.pth' is in the folder.")
        return None, None

    return model, scaler

model, scaler = load_resources()

# ==========================================
# 3. 用户界面 (User Interface - English)
# ==========================================

st.sidebar.header("Patient Information")

st.sidebar.subheader("Continuous Variables")
age = st.sidebar.slider("Age", min_value=19, max_value=79, value=50, help="Range: 19-79 years")
tumor_size = st.sidebar.slider("Tumor Size (mm)", min_value=1, max_value=150, value=20, help="Max diameter in mm")
time_to_response = st.sidebar.slider("Time from Diagnosis to Treatment (Days)", min_value=0, max_value=731, value=30)

st.sidebar.subheader("Categorical Variables")

# Mappings (Value displayed to user -> Internal model value)

race = st.sidebar.selectbox(
    "Race",
    options=[1, 2, 3],
    format_func=lambda x: {1: "White", 2: "Black", 3: "Asian/Pacific Islander/Native American"}[x]
)

marital_status = st.sidebar.selectbox(
    "Marital Status",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "Married/Partnered", 2: "Divorced/Separated", 3: "Widowed", 4: "Never Married"}[x]
)

family_income = st.sidebar.selectbox(
    "Median Family Income ($)",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "0-60,000", 2: "60,000-80,000", 3: "80,000-100,000", 4: ">100,000"}[x]
)

laterality = st.sidebar.selectbox(
    "Laterality",
    options=[1, 2],
    format_func=lambda x: {1: "Left", 2: "Right"}[x]
)

histology = st.sidebar.selectbox(
    "Histology Type",
    options=[1, 2, 3],
    format_func=lambda x: {1: "Ductal (8500-8508)", 2: "Lobular (8520-8524)", 3: "Other"}[x]
)

grade = st.sidebar.selectbox(
    "Histological Grade",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "Well diff. (G1)", 2: "Moderately diff. (G2)", 3: "Poorly diff. (G3)", 4: "Undifferentiated (G4)"}[x]
)

pr_status = st.sidebar.selectbox(
    "PR Status",
    options=[0, 1],
    format_func=lambda x: {0: "Negative", 1: "Positive"}[x]
)

breast_subtype = st.sidebar.selectbox(
    "Breast Subtype",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "HR-/HER2-", 2: "HR-/HER2+", 3: "HR+/HER2-", 4: "HR+/HER2+"}[x]
)

t_stage = st.sidebar.selectbox(
    "T Stage",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "T1", 2: "T2", 3: "T3", 4: "T4"}[x]
)

n_stage = st.sidebar.selectbox(
    "N Stage",
    options=[1, 2, 3, 4],
    format_func=lambda x: {1: "N0", 2: "N1", 3: "N2", 4: "N3"}[x]
)

lymph_nodes_examined = st.sidebar.selectbox(
    "Regional Lymph Nodes Examined",
    options=[0, 1, 2, 3, 4, 5],
    format_func=lambda x: "5+" if x == 5 else str(x)
)

lymph_nodes_positive = st.sidebar.selectbox(
    "Regional Lymph Nodes Positive",
    options=[0, 1, 2, 3, 4, 5],
    format_func=lambda x: "5+" if x == 5 else str(x)
)

liver_metastasis = st.sidebar.selectbox(
    "Liver Metastasis",
    options=[0, 1],
    format_func=lambda x: {0: "No", 1: "Yes"}[x]
)

lung_metastasis = st.sidebar.selectbox(
    "Lung Metastasis",
    options=[0, 1],
    format_func=lambda x: {0: "No", 1: "Yes"}[x]
)

radiation = st.sidebar.selectbox(
    "Radiation Therapy",
    options=[0, 1],
    format_func=lambda x: {0: "No", 1: "Yes"}[x]
)

chemotherapy = st.sidebar.selectbox(
    "Chemotherapy",
    options=[0, 1],
    format_func=lambda x: {0: "No", 1: "Yes"}[x]
)

surgery = st.sidebar.selectbox(
    "Primary Site Surgery",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "No Surgery (00)", 
        2: "Local Tumor Destruction/Excision (20-30)", 
        3: "Mastectomy (40-59)", 
        4: "Other/Unknown (60-80)"
    }[x]
)

# Predict Button
predict_btn = st.sidebar.button("Predict")

# ==========================================
# 4. 预测逻辑 (Prediction Logic)
# ==========================================

st.write("### Model Description")
st.write("This model uses a Deep Learning architecture (AutoInt) to predict the risk of bone metastasis in breast cancer patients.")
st.write("Please enter the patient details in the sidebar and click 'Predict'.")

if predict_btn:
    if model is None or scaler is None:
        st.error("Model or Scaler not loaded correctly. Please check files.")
    else:
        # 1. 准备数据
        # 连续变量
        cont_input = np.array([[age, tumor_size, time_to_response]])
        
        # 分类变量
        # 注意: 用户输入的 1-based 索引需要减 1 转换为模型训练时的 0-based 索引
        cat_input = np.array([[
            race - 1,
            marital_status - 1,
            family_income - 1,
            laterality - 1,
            histology - 1,
            grade - 1,
            pr_status, # 已经是 0/1
            breast_subtype - 1,
            t_stage - 1,
            n_stage - 1,
            lymph_nodes_examined, # 0-5
            lymph_nodes_positive, # 0-5
            liver_metastasis, # 0/1
            lung_metastasis, # 0/1
            radiation, # 0/1
            chemotherapy, # 0/1
            surgery - 1
        ]])

        try:
            # 2. 标准化连续变量
            cont_scaled = scaler.transform(cont_input)
            
            # 3. 转换为 Tensor
            cat_tensor = torch.tensor(cat_input, dtype=torch.long)
            cont_tensor = torch.tensor(cont_scaled, dtype=torch.float)

            # 4. 预测
            with torch.no_grad():
                logits = model(cat_tensor, cont_tensor)
                prob = torch.sigmoid(logits).item()
                label = 1 if prob > 0.5 else 0

            # 5. 显示结果
            st.write("## Prediction Results")
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Probability of Bone Metastasis", f"{prob:.2%}")

            with col2:
                result_text = "High Risk (Positive)" if label == 1 else "Low Risk (Negative)"
                color = "red" if label == 1 else "green"
                st.markdown(f"### Prediction: :{color}[{result_text}]")

            # 解释
            st.write("### Interpretation")
            if label == 1:
                st.write("The model predicts a **high risk** of bone metastasis. Further clinical evaluation is recommended.")
            else:
                st.write("The model predicts a **low risk**, but please consider this alongside other clinical factors.")

            st.info("Note: This tool is for research/auxiliary purposes only and does not replace professional medical diagnosis.")

        except Exception as e:
            st.error(f"Error during prediction: {e}")
