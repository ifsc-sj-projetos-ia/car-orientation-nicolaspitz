# Documento de Visão e Escopo (Relatório Técnico — Item 2.2)

> **Projeto:** Classificador de Orientação Veicular via Visão Computacional  
> **Autor:** Nícolas Pitz  
> **Instituição:** Instituto Federal de Santa Catarina (IFSC)  
> **Disciplina:** Introdução à Ciência de Dados e Aprendizado de Máquina — Prof. Ramon Mayor Martins  
> **Artefato:** A — Visão, Escopo, Requisitos e Arquitetura Conceitual

---

## 1. Resumo Executivo e Justificativa

Sistemas modernos de transporte inteligente (*Intelligent Transportation Systems* — ITS), automação de estacionamentos e plataformas digitais de vistoria veicular (*Insurtechs*) dependem criticamente da qualidade e do enquadramento das imagens capturadas. Na prática operacional, grande parte das falhas em pipelines de Reconhecimento Automático de Placas (*ALPR/OCR*) ou em auditorias de sinistros ocorre porque a imagem de entrada captura o veículo em um ângulo inadequado (como uma vista puramente lateral quando se exige a placa frontal/traseira, ou uma foto repetida em um checklist de vistoria).

Este projeto propõe o desenvolvimento de um **protótipo funcional de Visão Computacional baseado em Redes Neurais Convolucionais (CNNs)** e *Transfer Learning*, disponibilizado através de uma aplicação web leve, capaz de classificar automaticamente a orientação espacial de um automóvel em quatro classes canônicas: **`Frente`**, **`Traseira`**, **`Lateral Esquerda`** e **`Lateral Direita`**.

### Impacto Prático no Mundo Real
1. **Pedágio Eletrônico (*Free Flow*) e Controle de Acesso:** Atua como um filtro inteligente de pré-processamento (*gating network*), acionando o motor de OCR de placas apenas quando a orientação `Frente` ou `Traseira` é confirmada com alta confiança, reduzindo custos computacionais e falsos positivos.
2. **Auditoria Fotográfica em Seguradoras:** Valida em tempo real, no momento do upload pelo cliente, se as 4 fotografias obrigatórias do veículo (`Frente`, `Traseira`, `Lateral Esquerda`, `Lateral Direita`) correspondem aos ângulos exigidos pela apólice, eliminando retrabalho humano na triagem de laudos.

---

## 2. Definição de Escopo (MVP de 4 Semanas)

### ✅ Dentro do Escopo (*In-Scope*)
* **Classificação Multiclasse de Imagem Única:** Identificação da orientação de um único veículo predominante na cena em 4 classes mutuamente exclusivas (`Frente`, `Traseira`, `Lateral Esquerda`, `Lateral Direita`).
* **Pipeline de *Transfer Learning* Leve:** Treinamento e avaliação comparativa entre um modelo *Baseline* (extrator congelado) e um modelo refinado (*Fine-Tuning*) utilizando arquiteturas eficientes (ex.: `MobileNetV2` ou `ResNet18`).
* **Inferência Probabilística com Tratamento de Incerteza:** Retorno das probabilidades (*Softmax*) para as 4 classes, acompanhado de um mecanismo de alerta para predições abaixo de um limiar de confiança (*Confidence Threshold*).
* **Interface Web Interativa (Gradio):** Aplicação web com suporte a upload de arquivos de imagem, captura instantânea via webcam e galeria de exemplos pré-carregados.
* **Ambiente 100% Reprodutível:** Notebooks estruturados para execução em Google Colab e scripts modularizados em repositório GitHub sob licença aberta (MIT).

### ❌ Fora do Escopo (*Out-of-Scope*)
* **Detecção e Recorte de Múltiplos Veículos (*Object Detection*):** O sistema assume que a imagem contém um veículo principal enquadrado; não serão treinados detectores de caixas delimitadoras (como YOLO ou Faster R-CNN) para múltiplos carros simultâneos.
* **Rastreamento em Vídeo Contínuo (*Multi-Object Tracking*):** Não haverá processamento de streams RTSP em alta taxa de quadros (30/60 FPS) nem rastreamento temporal de IDs (DeepSORT/ByteTrack).
* **Leitura Óptica de Placas (*OCR/ALPR*):** O sistema valida se o ângulo do veículo permite a visualização frontal/traseira, mas não realiza a transcrição alfanumérica da placa.
* **Estimação Contínua de Pose 3D ou Avarias:** Não será feita regressão contínua de ângulo em graus ($0^\circ\text{--}360^\circ$), identificação de marca/modelo ou detecção de danos na lataria.

---

## 3. Requisitos Funcionais (RF)

| ID | Requisito | Descrição Técnica | Prioridade |
| :--- | :--- | :--- | :---: |
| **RF01** | **Entrada via Upload de Imagem** | O sistema deve aceitar o envio de arquivos de imagem estática nos formatos `.jpg`, `.jpeg`, `.png` e `.webp` através da interface web. | Essencial |
| **RF02** | **Captura via Webcam** | O sistema deve permitir que o usuário capture um frame estático diretamente de sua webcam conectada ao navegador para classificação imediata. | Essencial |
| **RF03** | **Pré-processamento Padronizado** | O sistema deve converter automaticamente qualquer imagem recebida para o espaço de cores RGB, redimensioná-la para `224x224` pixels e aplicar a normalização estatística compatível com o backbone pré-treinado (ImageNet). | Essencial |
| **RF04** | **Classificação Probabilística** | O sistema deve executar a inferência no modelo CNN e exibir a distribuição percentual de probabilidade ($0\%$ a $100\%$) para as classes `Frente`, `Traseira`, `Lateral Esquerda` e `Lateral Direita`. | Essencial |
| **RF05** | **Alerta de Baixa Confiança** | Caso a maior probabilidade predita seja inferior ao limiar de segurança ($\tau < 0.65$), o sistema deve emitir um aviso visual de *"Baixa Confiança / Ângulo Ambíguo — Revisão Humana Recomendada"*. | Importante |
| **RF06** | **Galeria de Exemplos (*Quick Test*)** | A interface deve disponibilizar ao menos 4 imagens de exemplo pré-carregadas (uma de cada classe) para permitir teste imediato por avaliadores com apenas um clique. | Desejável |

---

## 4. Requisitos Não-Funcionais (RNF)

| ID | Categoria | Especificação e Critério de Aceite |
| :--- | :--- | :--- |
| **RNF01** | **Desempenho (Latência)** | O tempo total de resposta por imagem (pré-processamento + inferência + pós-processamento) deve ser **$\le 500\text{ ms}$ em CPU** padrão e **$\le 100\text{ ms}$ em GPU** (Google Colab T4). |
| **RNF02** | **Portabilidade e Leveza** | O artefato de pesos do modelo final exportado (`.pth`, `.keras` ou `.onnx`) deve ocupar **$\le 50\text{ MB}$** em disco, permitindo execução local em máquinas sem GPU dedicada. |
| **RNF03** | **Usabilidade** | A interface Gradio deve ser responsiva, exibir claramente os rótulos em português e exigir no máximo **2 interações** (selecionar imagem $\rightarrow$ submeter) para apresentar o diagnóstico completo. |
| **RNF04** | **Reprodutibilidade Científica** | Todo o pipeline deve fixar sementes pseudoaleatórias (`SEED = 42` em Python, NumPy e PyTorch/TensorFlow), documentar dependências exatas em `requirements.txt` e rodar sem erros no Google Colab. |
| **RNF05** | **Ciência Aberta e Manutenibilidade** | O repositório deve seguir boas práticas de código limpo (PEP 8), separar dados, notebooks e aplicação web, e ser licenciado sob **MIT License** ou **Apache-2.0**. |

---

## 5. Arquitetura Conceitual da Solução

A arquitetura segue o padrão de pipeline desacoplado em 5 estágios sequenciais. A imagem bruta capturada pela interface do usuário passa por transformações determinísticas de tensor antes de alimentar a rede neural convolucional (cujo backbone foi pré-treinado no ImageNet e adaptado via *Transfer Learning*). As ativações finais (*logits*) são convertidas em distribuição de probabilidade pela função *Softmax* e avaliadas por uma regra de negócio de limiar de confiança antes da renderização visual no Gradio.

### 5.1 Diagrama de Fluxo (Mermaid)

```mermaid
flowchart LR
    subgraph Entrada["1. Camada de Entrada"]
        A1["Upload de Imagem<br/>(JPG / PNG / WEBP)"]
        A2["Captura de Frame<br/>(Webcam Browser)"]
    end

    subgraph PreProc["2. Pré-processamento"]
        B1["Conversão RGB +<br/>Resize (224x224)"]
        B2["Normalização Tensor<br/>(Média/Desvio ImageNet)"]
    end

    subgraph Modelo["3. Inferência CNN (Transfer Learning)"]
        C1["Backbone Convolucional<br/>(MobileNetV2 Pré-treinada)"]
        C2["Cabeça Classificadora<br/>(GAP + Dropout + Linear 4)"]
    end

    subgraph PosProc["4. Pós-processamento"]
        D1["Ativação Softmax<br/>(Probabilidades P1..P4)"]
        D2{"Confiança Máx<br/>P_max >= 0.65?"}
        D3["Status: Classificação<br/>Confirmada"]
        D4["Status: Alerta de<br/>Baixa Confiança"]
    end

    subgraph UI["5. Interface Web (Gradio)"]
        E1["Gráfico de Barras Top-4 +<br/>Badge de Diagnóstico"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> C1
    C1 --> C2
    C2 --> D1
    D1 --> D2
    D2 -- "Sim" --> D3
    D2 -- "Não" --> D4
    D3 --> E1
    D4 --> E1
```

### 5.2 Diagrama em ASCII

```text
+-----------------------+     +---------------------------+     +------------------------------+
|   1. ENTRADA (WEB)    |     |  2. PRÉ-PROCESSAMENTO     |     | 3. MODELO CNN (TRANSFER L.)  |
|                       |     |                           |     |                              |
| [Upload JPG/PNG/WEBP] |---->| - Conversão para RGB      |---->| - Backbone: MobileNetV2      |
|          OU           |     | - Resize: 224x224 px      |     | - Global Average Pooling     |
| [Frame da Webcam]     |     | - Normalização (ImageNet) |     | - Dropout + Camada Densa (4) |
+-----------------------+     +---------------------------+     +--------------+---------------+
                                                                               |
                                                                               v
+-----------------------+     +---------------------------+     +------------------------------+
| 5. INTERFACE (GRADIO) |     |   4. PÓS-PROCESSAMENTO    |     |     SAÍDA BRUTA (LOGITS)     |
|                       |     |                           |     |                              |
| - Ranking de Classes  |<----| - Regra de Decisão:       |<----| - Função Softmax:            |
| - Barras de Probab.   |     |   Se P_max < 0.65:        |     |   P(Frente), P(Traseira),    |
| - Badge de Confiança  |     |   Exibir Alerta Visual    |     |   P(Lat. Esq), P(Lat. Dir)   |
+-----------------------+     +---------------------------+     +------------------------------+
```
