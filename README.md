# Detecção de Mpox em Peles Escuras com Redes Neurais e Equidade Algorítmica

Projeto prático da disciplina de Inteligência Artificial do Instituto Federal de Pernambuco (IFPE), desenvolvido pela dupla **Eduardo Felipe** e **Gabriel Henrique**, com entrega e apresentação final em **7 de dezembro de 2026**.

O objetivo do trabalho é replicar os estudos de referência publicados sobre o dataset **MCSI v2** (*Mpox Close Skin Images*) e avaliar uma abordagem unificada com mitigação de viés capaz de melhorar o desempenho diagnóstico em **peles escuras** sem degradar a acurácia em **peles claras**, integrando explicabilidade visual (Grad-CAM) e uma aplicação web em nuvem com persistência em banco de dados relacional.

---

## Links Oficiais do Projeto

- **Aplicação Web (Streamlit Cloud):** https://mpox-equidade-ia.streamlit.app/
- **Notebook de Experimentos (Google Colab):** https://colab.research.google.com/drive/1OeRkX_oaKOxHNgohA2Vv2Pupr9NG_Ao8?usp=sharing
- **Dataset Oficial (Zenodo — MCSI v2):** https://zenodo.org/records/8360076

---

## Contexto Científico e Lacuna Investigada

Embora modelos baseados em Aprendizado Profundo reportem acurácias elevadas na classificação de lesões cutâneas por mpox, a maior parte dos conjuntos públicos apresenta forte desequilíbrio demográfico em favor de peles claras e ausência de descritores de fototipo. Em peles com maior concentração de melanina, a menor reflectância luminosa reduz o contraste óptico das fotografias e mascara o eritema (vermelhidão periférica), levando classificadores treinados predominantemente em peles claras a apresentarem queda de sensibilidade e maior taxa de falsos negativos em pacientes negros.

Para auditar e mitigar esse problema, este projeto utiliza o rótulo nativo de tom de pele do **MCSI v2** (`skin_tone_labels.csv`) e compara diretamente dois protocolos experimentais sobre as mesmas divisões de validação cruzada.

---

## Dataset e Prevenção de Vazamento de Dados

- **Base Utilizada:** **MCSI v2** (*Mpox Close Skin Images*), composta por **400 fotografias aproximadas (*close-up*) capturadas por smartphones**, balanceadas em 4 classes diagnósticas: **100 Mpox (`monkeypox`)**, **100 Varicela (`chickenpox`)**, **100 Acne (`acne`)** e **100 Pele Saudável (`normal`)**.
- **Distribuição por Tom de Pele (coluna `Type` do `skin_tone_labels.csv`):**
  - **Total Geral:** 277 imagens `light` (69,25%) e 123 imagens `dark` (30,75%).
  - **Mpox:** 57 `light` e 43 `dark`.
  - **Varicela:** 78 `light` e 22 `dark`.
  - **Acne:** 73 `light` e 27 `dark`.
  - **Pele Saudável:** 69 `light` e 31 `dark`.
  - *Nota metodológica:* A coluna `CLS` (8 categorias derivadas do Ângulo de Tipologia Individual — ITA) possui 1 valor ausente (`monkeypox_97.jpg`), motivo pelo qual a coluna binária completa `Type` foi adotada como rótulo principal de estratificação e auditoria.
- **Validação Cruzada Estratificada e Auditoria de Duplicatas:**
  - Divisão em **5 folds estratificados** pela combinação `doença + tom de pele` (8 estratos, 80 imagens por fold, `random_state=42`).
  - Varredura de similaridade visual com hash perceptual de 256 bits (`imagehash.phash`, `hash_size=16`), identificando **1 par duplicado** (`normal_8.jpg` e `normal_9.jpg`, distância 0), que foi realocado para o mesmo fold (fold 2) a fim de evitar vazamento entre treino e teste sem alterar o equilíbrio dos estratos.

---

## Artigos Base Replicados

| Autores e Ano | Dataset | Modelos e Validação | Métricas Reportadas | Resultados Principais | Limitações Identificadas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Campana et al. (2024)** (*Pervasive and Mobile Computing*, v. 98, 101874) | MCSI (400 imagens, 4 classes) | Transfer Learning com 5 CNNs (`VGG16`, `InceptionResNetV2`, `NASNetMobile`, `MobileNetV3Small` e `Large`); 10-fold CV estratificado + Grad-CAM | Acurácia e F1-score | `MobileNetV3Small`: **93,0%** (binário); `MobileNetV3Large`: **88,2%** acurácia e **0,879** F1 (multiclasse) | Escassez de dados públicos; aumento de dados sem ganho significativo; falha em estágio inicial; sem mitigação de viés por tom de pele |
| **Uzun e Talan (2025)** (*Acta Infologica*, v. 9, n. 2, p. 385–401) | MCSI (400 imagens, 4 classes) | Extração de atributos com `Xception` (204.800 features) + PCA (400) + mRMR (100) + SVM linear; 5-fold CV repetido 5x | Acurácia, Precisão, Sensibilidade, F1 e Especificidade | **89,70%** acurácia, **89,69%** precisão, **89,70%** sensibilidade, **89,66%** F1 e **96,57%** especificidade | Risco de vazamento se PCA/mRMR ocorreu fora dos folds; ausência de análise estratificada `Light` vs. `Dark` e de Grad-CAM |

---

## Metodologia Experimental

Todos os experimentos foram implementados em **Python** e **TensorFlow/Keras** no Google Colab (GPU T4), avaliando as arquiteturas `MobileNetV2`, `MobileNetV3Large` e `Xception` pré-treinadas na ImageNet:

1. **Protocolo 1 — Intra-Domínio Estratificado (Baseline):**
   Treinamento com *Transfer Learning* nos 5 folds estratificados do MCSI v2 sem intervenção de equidade, mensurando o desempenho global e a disparidade entre peles claras (`Light`) e escuras (`Dark`).
2. **Protocolo 2 — Modelo Unificado com Mitigação de Viés (Proposta):**
   Execução sobre exatamente os mesmos 5 folds do Protocolo 1, incorporando três mecanismos:
   - **Pré-processamento óptico no espaço CIELAB:** Aplicação de equalização adaptativa de histograma (CLAHE) exclusivamente no canal de luminância ($L^*$) para realçar bordas e relevo das lesões em peles ricas em melanina sem distorcer a cromaticidade ($a^*, b^*$).
   - **Reponderação consciente de subgrupo (`sample_weight`):** Atribuição de pesos inversamente proporcionais à frequência de cada estrato (`Type + doença`) no conjunto de treino.
   - **Aumento de dados fotométrico:** Perturbações controladas de espelhamento horizontal, brilho, contraste, saturação e matiz aplicadas exclusivamente durante o treinamento.
3. **Explicabilidade Visual (Grad-CAM):**
   Geração de mapas de ativação na última camada convolucional da `Xception` (`block14_sepconv2_act`) comparando o foco espacial entre o Protocolo 1 e o Protocolo 2 em amostras de pele escura e pele clara.

---

## Resultados Experimentais (Média e Desvio Padrão nos 5 Folds)

| Modelo | Protocolo | Acurácia Global | F1 Global | AUROC Global | MCC Global | Sensib. Light | F1 Light | Sensib. Dark | F1 Dark | EOD (Mpox) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 | Baseline (P1) | 51,25% (±9,96%) | 0,4460 | 0,8721 | 0,4170 | 0,5095 | 0,4507 | 0,4890 | 0,4061 | 0,0250 |
| MobileNetV2 | Proposta (P2) | 62,25% (±6,02%) | 0,5750 | 0,9176 | 0,5316 | 0,6136 | 0,5692 | 0,6171 | 0,5559 | 0,0917 |
| MobileNetV3Large | Baseline (P1) | 69,50% (±8,23%) | 0,6598 | 0,9292 | 0,6205 | 0,6888 | 0,6615 | 0,6970 | 0,6325 | 0,1667 |
| MobileNetV3Large | Proposta (P2) | 76,50% (±6,34%) | 0,7436 | 0,9605 | 0,7126 | 0,7627 | 0,7505 | 0,7624 | 0,7160 | 0,1220 |
| **Xception** | **Baseline (P1)** | **92,25% (±2,85%)** | **0,9225** | **0,9889** | **0,8974** | **0,9234** | **0,9261** | **0,8922** | **0,8994** | **0,1258** |
| **Xception** | **Proposta (P2)** | **92,25% (±3,79%)** | **0,9216** | **0,9887** | **0,8979** | **0,9238** | **0,9239** | **0,8878** | **0,8955** | **0,1646** |

### Síntese das Descobertas
- A arquitetura **`Xception`** atingiu **92,25% de acurácia global** e **0,9887 de AUROC**, superando os resultados multiclasse reportados por Campana et al. (2024) (88,2%) e Uzun e Talan (2025) (89,70%) sobre o mesmo dataset.
- Nas arquiteturas compactas (`MobileNetV2` e `MobileNetV3Large`), o pipeline proposto no Protocolo 2 elevou expressivamente o F1-score em peles escuras (de **0,4061 para 0,5559** na `MobileNetV2` e de **0,6325 para 0,7160** na `MobileNetV3Large`, reduzindo a *Equal Opportunity Difference* de 0,1667 para 0,1220).
- O melhor modelo exportado para produção na aplicação web foi a **`Xception` do Protocolo 2** (`best_model_xception_P2.keras`), que alcançou **F1-score de 0,9451 em peles escuras** no fold de melhor desempenho.

---

## Arquitetura da Aplicação Web e Persistência em Banco de Dados

A aplicação foi desenvolvida em **Streamlit** e implantada no **Streamlit Community Cloud**, integrando:
1. **Entrada de Imagem:** Upload de arquivo (`JPG`, `JPEG`, `PNG`) ou captura direta pela câmera do dispositivo.
2. **Pipeline de Inferência:** Redimensionamento para `224x224`, realce óptico `CIELAB + CLAHE` no canal de luminância e predição das 4 classes com a `Xception` (`best_model_xception_P2.keras`).
3. **Análise de Tom de Pele e Explicabilidade:** Cálculo automático do Ângulo de Tipologia Individual (ITA) no espaço CIELAB para estimar o grupo fenotípico (`Light` vs. `Dark`) e sobreposição do mapa de atenção **Grad-CAM**.
4. **Persistência Relacional (SQLite):** Cada consulta é gravada automaticamente na tabela `interacoes` do banco `interacoes_mpox.db` (`id`, `data_hora`, `nome_arquivo`, `tom_estimado`, `ita_valor`, `classe_predita`, `confianca`, `prob_acne`, `prob_chickenpox`, `prob_monkeypox`, `prob_normal`), com consulta em tempo real na aba de histórico da aplicação.

---

## Estrutura do Repositório

    .
    ├── app.py                              # Aplicação web Streamlit (inferência, CIELAB, ITA e Grad-CAM)
    ├── database.py                         # Módulo de criação e persistência no banco SQLite
    ├── requirements.txt                    # Dependências Python para execução e deploy
    ├── packages.txt                        # Dependências de sistema Linux (libgl1, libglib2.0-0)
    ├── models/
    │   └── best_model_xception_P2.keras    # Pesos do melhor modelo treinado no Protocolo 2
    └── notebooks/
        └── projeto_mpox_colab.ipynb        # Notebook completo dos experimentos no Google Colab

---

## Como Executar Localmente

1. Clone este repositório e acesse a pasta do projeto:

       git clone https://github.com/SEU-USUARIO/mpox-equidade-ia.git
       cd mpox-equidade-ia

2. Instale as dependências Python:

       pip install -r requirements.txt

3. Inicie o servidor local do Streamlit:

       streamlit run app.py

---

## Limitações Metodológicas e Aviso Acadêmico

- **Limitações dos Dados:** O MCSI v2 não dispõe de identificador único de paciente nos metadados; embora duplicatas visuais tenham sido isoladas por hash perceptual, múltiplas fotografias distintas de um mesmo indivíduo podem permanecer em folds diferentes. Além disso, o número reduzido de amostras `dark` por classe em cada fold de teste (4 a 6 imagens em varicela e acne) gera variância natural entre partições.
- **Aviso Regulatório e Ético:** Este software constitui exclusivamente um **protótipo acadêmico de pesquisa e apoio educacional à pré-triagem**. Não possui finalidade diagnóstica e não substitui a avaliação clínica presencial nem o exame laboratorial confirmatório (PCR).
