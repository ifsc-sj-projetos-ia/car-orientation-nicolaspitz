# 🚗 Car Orientation Classifier — Identificação de Orientação Veicular via Visão Computacional

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Web%20App-FF7C00?logo=gradio&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-Reprodut%C3%ADvel-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **Projeto Acadêmico — Instituto Federal de Santa Catarina (IFSC)**  
> **Curso:** Ciência de Dados / Análise e Desenvolvimento de Sistemas  
> **Status do Projeto:** ✅ Protótipo Funcional Concluído (`99,38%` de Acurácia | `F1-Macro: 0.9937`)

---

## 📌 1. Visão Geral e Motivação

O **Car Orientation Classifier** é uma aplicação web leve de Visão Computacional capaz de identificar, a partir de uma fotografia estática ou captura de webcam, a orientação espacial de um automóvel em relação à câmera observadora, classificando-a probabilisticamente em quatro categorias:

* **`Frente` (`front`)**
* **`Traseira` (`rear`)**
* **`Lateral Esquerda` (`left_side`)**
* **`Lateral Direita` (`right_side`)**

### 🌍 Aplicações no Mundo Real
1. **Pedágio Eletrônico (*Free Flow*) e Estacionamentos Inteligentes:** Validação prévia do enquadramento do veículo antes de acionar pipelines computacionalmente custosos de leitura de placas (OCR/ALPR).
2. **Auditoria Automatizada de Vistorias Veiculares (*Insurtechs*):** Verificação instantânea de conformidade em checklists fotográficos de seguradoras, garantindo que o usuário enviou os 4 ângulos obrigatórios do veículo.

---

## 📚 2. Documentação Técnica Completa

Toda a documentação de engenharia e ciência de dados do projeto encontra-se estruturada na pasta [`docs/`](./docs):

* 📄 **[Artefato A — Documento de Visão e Escopo](./docs/01_visao_e_escopo.md):** Resumo executivo, escopo do MVP, Requisitos Funcionais (RF01–RF06), Requisitos Não-Funcionais (RNF01–RNF05) e Arquitetura Conceitual.
* 📊 **[Artefato B — Plano de Dados e Estratégia de Modelagem](./docs/02_plano_dados_e_modelagem.md):** Especificação do dataset (`224x224`, divisão `70/15/15`), regras de integridade (proibição de *Horizontal Flip*) e evolução Baseline $\rightarrow$ *Fine-Tuning*.
* ⚖️ **[Artefato C — Análise Ética, Riscos e Limitações](./docs/03_analise_etica_e_limitacoes.md):** Vieses de dados (*Data Bias*), conformidade com a LGPD (Lei nº 13.709/2018) e diretrizes de *Human-in-the-Loop*.

---

## 🏗️ 3. Arquitetura da Solução

O sistema utiliza **Transfer Learning** sobre uma arquitetura de Rede Neural Convolucional (CNN) otimizada para baixa latência em CPU (`MobileNetV2`), integrada a uma interface interativa em **Gradio** com mecanismo de detecção de incerteza (*Confidence Thresholding*).

```mermaid
flowchart LR
    A["Entrada<br/>(Upload / Webcam)"] --> B["Pré-processamento<br/>(Resize 224x224 + Norm RGB)"]
    B --> C["Modelo CNN<br/>(MobileNetV2 Transfer Learning)"]
    C --> D["Pós-processamento<br/>(Softmax + Limiar >= 0.65)"]
    D --> E["Interface Web Gradio<br/>(Probabilidades + Alerta)"]
```

---

## 📂 4. Estrutura do Repositório

```text
car-orientation/
├── assets/                     # Prints da interface, matriz de confusão e gráficos
├── data/
│   ├── raw/                    # Dados brutos (ignorados no Git; baixados via script)
│   ├── processed/              # Divisão estratificada: train/ (70%), val/ (15%), test/ (15%)
│   └── examples/               # Imagens de exemplo para teste rápido no Gradio
├── docs/
│   ├── 01_visao_e_escopo.md            # Artefato A: Visão, Escopo e Requisitos
│   ├── 02_plano_dados_e_modelagem.md   # Artefato B: Plano de Dados e Modelagem
│   └── 03_analise_etica_e_limitacoes.md# Artefato C: Ética, LGPD e Limitações
├── models/                     # Pesos exportados (.pth / .onnx) - Baseline e Fine-Tuned
├── notebooks/
│   ├── 01_eda_and_split.ipynb          # Semana 1: Curadoria CFV-Dataset, auditoria visual e split sem vazamento
│   ├── 02_baseline_model.ipynb         # Semana 2: Treinamento do Baseline (MobileNetV2 congelada)
│   ├── 03_experiments_finetuning.ipynb # Semana 3: Data Augmentation seguro, Fine-Tuning e Spatial Pooling
│   └── 04_gradio_demo.ipynb            # Semana 4: Execução rápida da Demo Web Gradio no Colab (CPU)
├── src/
│   ├── preprocess.py           # Funções de transformação e integridade de imagem
│   ├── inference.py            # Carregamento do modelo, Softmax e regra de limiar
│   └── utils.py                # Fixação de seeds (SEED=42) e métricas
├── app.py                      # Aplicação Web interativa (Gradio)
├── requirements.txt            # Dependências com versões fixadas para reprodutibilidade
├── LICENSE                     # Licença MIT
└── README.md                   # Documentação principal do repositório
```

---

## 📊 5. Dataset e Regras de Integridade

* **Resolução Alvo:** `224x224` pixels (RGB, normalização padrão ImageNet).
* **Divisão Estratificada:** `70% Treino` | `15% Validação` | `15% Teste` (`random_seed = 42`).
* **⚠️ Regra Crítica de Domínio (Proibição de *Horizontal Flip*):**  
  Diferente de problemas genéricos de classificação de imagens, o espelhamento horizontal (`RandomHorizontalFlip`) é **estritamente proibido** neste pipeline, pois inverte a geometria espacial entre as classes `Lateral Esquerda` e `Lateral Direita`, introduzindo corrupção de rótulos. Apenas transformações preservadoras de lateralidade (variação fotométrica de brilho/contraste, rotação leve de $\pm 8^\circ$ e zoom conservador) são aplicadas.

---

## 🚀 6. Como Executar (Reprodutibilidade)

### Opção A: Execução na Nuvem via Google Colab (Pipeline Completo Reprodutível)
1. Abra e execute em sequência os notebooks da pasta [`notebooks/`](./notebooks) no Google Colab:
   * [`01_eda_and_split.ipynb`](./notebooks/01_eda_and_split.ipynb) — Download automático do `fort-cyber/CFV-Dataset`, auditoria visual, filtro de *bounding boxes* e divisão `70/15/15` sem vazamento de veículos (`GroupShuffleSplit`).
   * [`02_baseline_model.ipynb`](./notebooks/02_baseline_model.ipynb) — Treinamento e avaliação do Baseline (`MobileNetV2` congelada).
   * [`03_experiments_finetuning.ipynb`](./notebooks/03_experiments_finetuning.ipynb) — *Data Augmentation* seguro, *Fine-Tuning*, *Spatial Pooling*, exportação do campeão e validação do limiar de confiança (`65%`).
   * [`04_gradio_demo.ipynb`](./notebooks/04_gradio_demo.ipynb) — Execução instantânea da interface web Gradio em CPU com link público.
2. Execute todas as células sequencialmente (`Runtime -> Run all`). Todas as sementes aleatórias estão fixadas (`SEED = 42`).

### Opção B: Execução Local da Aplicação Web (Gradio)

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/ifsc-sj-projetos-ia/car-orientation-nicolaspitz.git
   cd car-orientation-nicolaspitz
   ```

2. **Crie um ambiente virtual e instale as dependências:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Inicie a interface web:**
   ```bash
   python app.py
   ```
4. Acesse no navegador o endereço local exibido no terminal (padrão: `http://127.0.0.1:7860`).

---

## 📈 7. Resultados e Experimentos

### 7.1 Comparativo de Desempenho (Conjunto de Teste — 160 Imagens Inéditas, Zero *Data Leakage*)

| Modelo / Experimento | Estratégia | Val F1-Macro | Teste Acc (%) | Teste F1-Macro | Latência CPU (ms) | Tamanho (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 01 — Baseline** | `MobileNetV2` (Backbone Congelado, sem Aug.) | `0.7619` | `78.12%` | `0.7773` | `27.1 ms` | `8.74 MB` |
| **Exp 02 — Aug. Seguro** | `MobileNetV2` (Congelado + Photometric/Rot Aug.) | `0.7850` | `76.25%` | `0.7521` | `31.0 ms` | `8.75 MB` |
| **🏆 Exp 03 — Fine-Tuning (Campeão)** | `MobileNetV2` (`features[10:]` descongelados, GAP `1x1` + Aug.) | **`1.0000`** | **`99.38%`** | **`0.9937`** | **`32.5 ms`** | **`8.74 MB`** |
| **Exp 04 — Fine-Tuning + Spatial 1x2** | `MobileNetV2` (`features[10:]` + Spatial Horizontal Pooling `1x2`) | `1.0000` | `98.75%` | `0.9875` | `32.7 ms` | `8.77 MB` |

> **Análise Crítica dos Resultados:**
> - **Diagnóstico do Baseline (`Exp 01` e `Exp 02`):** Com o backbone congelado, o modelo acertou `100%` em `Frente` e `95%` em `Traseira`, mas **94,3% de todos os erros (33 de 35)** foram confusões entre `Lateral Esquerda` e `Lateral Direita`, devido à invariância a espelhamento horizontal (*Horizontal Flip*) herdada do pré-treinamento no ImageNet. O `Exp 02` confirmou que apenas *Data Augmentation* não rompe essa invariância sem atualizar os filtros convolucionais.
> - **Salto com *Fine-Tuning* (`Exp 03` — Modelo Campeão):** Ao descongelar os blocos finais (`features[10:]`) com *Data Augmentation* preservador de lateralidade (sem *Horizontal Flip*), o modelo eliminou **100% das confusões laterais** (`40/40` em `Lateral Esquerda`, `40/40` em `Lateral Direita`, `40/40` em `Frente` e `39/40` em `Traseira`), saltando de **`78,12%`** para **`99,38%`** com apenas **`8,74 MB`** e **`32,5 ms`** em CPU (atendendo com folga os requisitos **RNF01 $\le 500\text{ ms}$** e **RNF02 $\le 50\text{ MB}$**).

### 7.2 Evidências Visuais (EDA, Comparativo, Matriz de Confusão e Validação de Confiança)

#### Comparativo entre Experimentos (Exp 01 $\rightarrow$ Exp 04)
![Comparativo dos Experimentos](./assets/experiments_comparison.png)

#### Matriz de Confusão: Baseline (`78,12%`) vs. Modelo Campeão (`99,38%`)
| Exp 01 — Baseline (Congelado) | 🏆 Exp 03 — Fine-Tuning (Campeão) |
| :---: | :---: |
| ![Matriz de Confusão Baseline](./assets/baseline_confusion_matrix.png) | ![Matriz de Confusão Campeão](./assets/confusion_matrix_test.png) |

#### Curvas de Aprendizado e Validação do Limiar de Confiança (`RF05`: $\tau = 65\%$)
| Curvas de Treinamento (Exp 03) | Validação em Ângulos Diagonais (`~45°`) |
| :---: | :---: |
| ![Curvas de Treinamento](./assets/training_curves.png) | ![Validação de Confiança](./assets/confidence_threshold_validation.png) |

#### Balanceamento Final do Dataset (`1.056` Imagens — Zero *Data Leakage*)
![Balanceamento das Classes](./assets/eda_class_balance.png)

### 7.3 Demonstração da Interface Web (Gradio)

> *Para testar a interface interativa, execute `python app.py` localmente ou rode o notebook [`04_gradio_demo.ipynb`](./notebooks/04_gradio_demo.ipynb) no Google Colab.*
> *(Opcional: salve um print da tela Gradio como `./assets/gradio_demo.png` para exibi-lo aqui).*

---

## ⚖️ 8. Ética, Privacidade (LGPD) e Limitações

* **Conformidade com a LGPD (Lei nº 13.709/2018):** A aplicação realiza processamento estritamente efêmero (*stateless*) em memória RAM, não armazenando imagens de usuários. Amostras locais de demonstração possuem placas e rostos anonimizados.
* **Limitações Operacionais:** O modelo assume a presença de um único veículo predominante no enquadramento e pode apresentar incerteza em ângulos diagonais exatos ($45^\circ$), iluminação noturna extrema com ofuscamento de faróis ou oclusão severa ($>40\%$).
* **Supervisão Humana (*Human-in-the-Loop*):** Quando a probabilidade máxima predita é inferior a **65% ($\tau < 0.65$)**, o sistema emite um alerta de baixa confiança, recomendando revisão humana ou nova captura.

---

## 🗓️ 9. Cronograma de Execução (4 Semanas)

| Semana | Fase | Entregáveis Principais | Status |
| :---: | :--- | :--- | :---: |
| **Semana 1** | **Escopo e Dados** | Definição de visão/escopo, curadoria do dataset, verificação de integridade de rótulos e *Stratified Split*. | ✅ Concluído |
| **Semana 2** | **Preparação e Baseline** | Pipeline de pré-processamento (`224x224`), treino do modelo Baseline (`MobileNetV2` congelada) e avaliação inicial. | ✅ Concluído |
| **Semana 3** | **Modelagem e Experimentos** | Aplicação de *Data Augmentation* seguro, *Fine-Tuning*, análise de Matriz de Confusão e F1-Score Macro (`99,38%`). | ✅ Concluído |
| **Semana 4** | **Finalização e Demo** | Integração do modelo campeão à interface web Gradio (`app.py` e `04_gradio_demo.ipynb`), documentação final e apresentação. | ✅ Concluído |

---

## 👥 10. Autor e Licença

* **Autor:** Nícolas Pitz
* **Instituição:** Instituto Federal de Santa Catarina (IFSC)
* **Disciplina:** Introdução à Ciência de Dados e Aprendizado de Máquina
* **Professor:** Ramon Mayor Martins

Distribuído sob a licença **MIT**. Consulte o arquivo [`LICENSE`](./LICENSE) para mais informações.
