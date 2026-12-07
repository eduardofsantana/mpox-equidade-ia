import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
import matplotlib.cm as cm

from database import inicializar_banco, registrar_interacao, listar_interacoes

# Configuração da página
st.set_page_config(
    page_title="Triagem Dermatológica Mpox — Equidade em Peles Escuras",
    page_icon="🔬",
    layout="wide"
)

inicializar_banco()

CLASSES = ["acne", "chickenpox", "monkeypox", "normal"]
NOMES_EXIBICAO = {
    "acne": "Acne",
    "chickenpox": "Varicela (Catapora)",
    "monkeypox": "Mpox (Monkeypox)",
    "normal": "Pele Saudável / Normal"
}
MODEL_PATH = os.path.join("models", "best_model_xception_P2.keras")

@st.cache_resource
def carregar_modelo():
    return tf.keras.models.load_model(MODEL_PATH)

def aplicar_cielab_clahe(img_rgb_255):
    """Mesmo pré-processamento óptico (CIELAB + CLAHE) utilizado no Protocolo 2."""
    img_uint8 = np.clip(img_rgb_255, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB).astype(np.float32)

def estimar_tom_ita(img_rgb_255):
    """Calcula o Ângulo de Tipologia Individual (ITA) no espaço CIELAB (padrão MCSI)."""
    img_uint8 = np.clip(img_rgb_255, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    b = lab[:, :, 2] - 128.0
    ita = np.arctan2((np.median(L) - 50.0), (np.median(b) + 1e-6)) * (180.0 / np.pi)
    tom = "Dark (Pele Escura)" if ita <= 10.0 else "Light (Pele Clara)"
    return tom, round(float(ita), 2)

def gerar_gradcam(img_cielab_batch, modelo, img_original_255):
    """Gera sobreposição Grad-CAM na última camada convolucional da Xception."""
    try:
        grad_model = tf.keras.models.Model(
            inputs=modelo.inputs,
            outputs=[modelo.get_layer("block14_sepconv2_act").output, modelo.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_cielab_batch)
            pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

        heatmap_uint8 = np.uint8(255 * heatmap.numpy())
        jet = cm.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[heatmap_uint8]

        jet_img = tf.keras.utils.array_to_img(jet_heatmap).resize((224, 224))
        jet_arr = tf.keras.utils.img_to_array(jet_img)
        sobreposta = np.clip(jet_arr * 0.45 + img_original_255, 0, 255).astype(np.uint8)
        return sobreposta
    except Exception:
        return img_original_255.astype(np.uint8)

# Cabeçalho
st.title("🔬 Classificador de Lesões Cutâneas (Mpox) com Foco em Equidade")
st.markdown(
    "**Projeto de Inteligência Artificial — IFPE** | Arquitetura `Xception` + Pré-processamento Óptico `CIELAB` + Reponderação por Tom de Pele (`MCSI v2`)"
)
st.warning(
    "⚠️ **Aviso Acadêmico:** Este sistema é um protótipo universitário de pré-triagem e apoio educacional. "
    "Não possui finalidade diagnóstica e não substitui avaliação médica nem exame laboratorial confirmatório (PCR)."
)

aba_classificar, aba_banco = st.tabs(["📸 Classificar Imagem", "🗄️ Histórico no Banco SQLite"])

with aba_classificar:
    col_esq, col_dir = st.columns([1, 1])

    with col_esq:
        fonte = st.radio("Escolha a entrada da imagem:", ["Enviar arquivo (Upload)", "Usar câmera"], horizontal=True)
        st.info(
            "Orientações de captura: fotografe apenas a região aproximada da lesão "
            "em foco e com boa iluminação. Evite enquadramentos distantes ou áreas "
            "extensas com pelos corporais, pois o realce CLAHE pode acentuar folículos "
            "como falsos positivos."
        )
        arquivo = (
            st.file_uploader("Selecione uma foto aproximada (close-up) da lesão:", type=["jpg", "jpeg", "png"])
            if fonte == "Enviar arquivo (Upload)"
            else st.camera_input("Capture uma foto nítida e bem iluminada da lesão")
        )

    if arquivo is not None:
        img_pil = Image.open(arquivo).convert("RGB").resize((224, 224))
        img_arr = np.array(img_pil, dtype=np.float32)

        modelo = carregar_modelo()
        img_cielab = aplicar_cielab_clahe(img_arr)
        lote = np.expand_dims(img_cielab, axis=0)

        probs = modelo.predict(lote, verbose=0)[0]
        idx_pred = int(np.argmax(probs))
        classe_pred = CLASSES[idx_pred]
        confianca = float(probs[idx_pred])
        tom_estimado, ita_valor = estimar_tom_ita(img_arr)

        # Grava no banco SQLite evitando duplicar o mesmo upload no rerun do Streamlit
        chave_sessao = f"{arquivo.name}_{arquivo.size}"
        if st.session_state.get("ultimo_registro") != chave_sessao:
            registrar_interacao(
                nome_arquivo=arquivo.name,
                tom_estimado=tom_estimado,
                ita_valor=ita_valor,
                classe_predita=NOMES_EXIBICAO[classe_pred],
                confianca=round(confianca * 100, 2),
                probs=[round(float(p) * 100, 2) for p in probs]
            )
            st.session_state["ultimo_registro"] = chave_sessao

        gradcam_img = gerar_gradcam(lote, modelo, img_arr)

        with col_esq:
            st.image(img_pil, caption=f"Imagem Analisada ({arquivo.name})", use_container_width=True)
            st.info(f"**Tom de Pele Estimado (CIELAB/ITA):** {tom_estimado} (ITA = {ita_valor}°)")

        with col_dir:
            st.subheader(f"Resultado Predito: {NOMES_EXIBICAO[classe_pred]}")
            st.metric("Confiança do Modelo", f"{confianca * 100:.2f}%")
            if classe_pred == "monkeypox" and confianca >= 0.90:
                st.warning(
                    "Atenção: o modelo foi treinado com recortes aproximados e sem pelos "
                    "(MCSI v2). Se a foto enviada mostrar pele saudável com pelos ou "
                    "enquadramento distante, desconsidere o alerta e repita a captura "
                    "aproximada da região de interesse."
                )

            df_probs = pd.DataFrame({
                "Classe": [NOMES_EXIBICAO[c] for c in CLASSES],
                "Probabilidade (%)": [round(float(p) * 100, 2) for p in probs]
            }).sort_values("Probabilidade (%)", ascending=False)

            st.bar_chart(df_probs.set_index("Classe"))
            st.image(gradcam_img, caption="Explicabilidade Visual (Grad-CAM — Região de Atenção da Rede)", use_container_width=True)
            st.success("Interação gravada com sucesso no banco de dados SQLite (`interacoes_mpox.db`).")

with aba_banco:
    st.subheader("Registros Armazenados em Banco de Dados (SQLite)")
    st.caption("Cada consulta realizada na aplicação é persistida automaticamente na tabela `interacoes`.")
    registros = listar_interacoes(limite=100)
    if registros:
        df_hist = pd.DataFrame(
            registros,
            columns=[
                "ID", "Data/Hora", "Arquivo", "Tom Estimado", "ITA (°)",
                "Classe Predita", "Confiança (%)", "Prob. Mpox (%)"
            ]
        )
        st.dataframe(df_hist, use_container_width=True)
    else:
        st.info("Nenhuma interação registrada ainda. Faça uma classificação na primeira aba!")
