# Plano de Dados e Estratégia de Modelagem (Semanas 1 a 3)

> **Projeto:** Classificador de Orientação Veicular via Visão Computacional  
> **Autor:** Nícolas Pitz  
> **Instituição:** Instituto Federal de Santa Catarina (IFSC)  
> **Disciplina:** Introdução à Ciência de Dados e Aprendizado de Máquina — Prof. Ramon Mayor Martins  
> **Artefato:** B — Especificação de Dados, Regras de Integridade e Estratégia Experimental

---

## 1. Especificação do Dataset Ideal

Para garantir generalização estatística sem inviabilizar o tempo de treinamento em ambiente acadêmico (Google Colab), o dataset deverá obedecer aos seguintes parâmetros:

* **Volume Alvo e Balanceamento:**
  * **Mínimo Viável (MVP):** `200 a 300 imagens por classe` (**800 a 1.200 imagens no total**).
  * **Meta Ideal:** `400 a 500 imagens por classe` (**1.600 a 2.000 imagens no total**).
  * **Critério de Balanceamento:** As 4 classes devem manter proporção equilibrada (~25% cada, admitindo desvio máximo de $\pm 3\%$), evitando viés de classe majoritária.
* **Resolução e Padronização Espacial:**
  * Resolução de entrada na rede: **`224x224` pixels**, 3 canais (`RGB`), tipo `float32`.
* **Convenção Rigorosa de Rotulagem (Taxonomia das 4 Classes):**
  Para eliminar ambiguidade entre anotadores durante a Semana 1, adota-se a **perspectiva do observador/câmera**:
  1. `front` (**Frente**): Para-choque dianteiro, grade frontal, faróis e para-brisa visíveis em ângulo central ($\pm 25^\circ$).
  2. `rear` (**Traseira**): Para-choque traseiro, lanternas, porta-malas e vidro traseiro visíveis em ângulo central ($\pm 25^\circ$).
  3. `left_side` (**Lateral Esquerda**): Perfil lateral do veículo cuja **frente aponta para a esquerda da imagem** (ou, equivalentemente, exibe o flanco esquerdo/lado do motorista do veículo).
  4. `right_side` (**Lateral Direita**): Perfil lateral do veículo cuja **frente aponta para a direita da imagem** (exibindo o flanco direito/lado do passageiro do veículo).
* **Proporção de Divisão Estratificada (*Stratified Split*):**
  * **70% Treinamento** (ajuste dos pesos via *Backpropagation*).
  * **15% Validação** (ajuste de hiperparâmetros, *Early Stopping* e seleção de modelo).
  * **15% Teste (*Hold-out*)** (avaliação final cega, isolada desde a Semana 1).
* **Fontes Públicas Recomendadas:**
  1. **CompCars (*Comprehensive Cars Dataset*):** Possui anotações nativas de *viewpoint* (`Front`, `Rear`, `Side`).
  2. **Stanford Cars / Pascal3D+ (subconjunto `car`):** Excelente qualidade de recorte e diversidade de carrocerias.
  3. **Roboflow Universe / Kaggle Vehicle Orientation Datasets:** Datasets abertos pré-recortados sob licença Creative Commons / MIT.
  4. **Amostras Autorais Locais (Brasil):** 20 a 40 fotos capturadas pela equipe para teste de generalização em veículos nacionais (*Out-of-Distribution Test*).

---

## 2. Regras de Integridade dos Dados e *Data Augmentation*

### 🚫 Por que o Espelhamento Horizontal (*Horizontal Flip*) é ESTRITAMENTE PROIBIDO?

Em tarefas clássicas de classificação de objetos (ex.: distinguir *Gato* de *Cachorro*), a classe semântica é **invariante à reflexão horizontal**. Entretanto, no problema de **orientação veicular**, a lateralidade espacial é uma propriedade definidora da classe.

Matematicamente, dado um tensor de imagem $I(x, y)$ de largura $W$, a operação de espelhamento horizontal produz $I'(x, y) = I(W - 1 - x, y)$. Ao aplicar essa transformação a uma imagem da classe **`Lateral Esquerda`** (onde o capô do carro aponta para o eixo $x = 0$), o veículo passa visualmente a apontar para o eixo $x = W$, tornando-se indistinguível de uma imagem da classe **`Lateral Direita`**.

Se o `RandomHorizontalFlip(p=0.5)` for ativado durante o treinamento:
1. **Corrupção Direta de Rótulos (*Label Noise*):** 50% das amostras de `Lateral Esquerda` serão apresentadas à rede com a geometria de `Lateral Direita`, mas exigindo na função de perda (*Cross-Entropy*) que a rede preveja `Lateral Esquerda`.
2. **Colapso dos Gradientes de Lateralidade:** As camadas convolucionais serão forçadas a descartar características direcionais assimétricas (posição das rodas dianteiras vs. traseiras, inclinação da coluna A vs. coluna C, posição do retrovisor), resultando em uma matriz de confusão onde `Lateral Esquerda` e `Lateral Direita` se confundem mutuamente (~50% de acerto entre si, equivalente a um sorteio aleatório).

### ✅ Matriz de *Data Augmentation* (Seguras vs. Proibidas)

| Transformação | Status | Parâmetros Recomendados | Justificativa Técnica |
| :--- | :---: | :--- | :--- |
| **Color Jitter (Brilho/Contraste)** | ✅ **Segura** | `brightness=0.2, contrast=0.2, saturation=0.15` | Simula variações de insolação, sombra e sensores de câmera sem alterar a geometria. |
| **Rotação Leve (*Random Rotation*)** | ✅ **Segura** | `degrees=(-8, +8)` | Simula pequenos desalinhamentos de câmera ou inclinação de via sem cruzar a fronteira de classe. |
| **Zoom / Recorte Conservador** | ✅ **Segura** | `RandomResizedCrop(224, scale=(0.88, 1.0))` | Simula pequenas variações de distância câmera-veículo preservando para-choques e faróis. |
| **Desfoque Gaussiano (*Blur*)** | ✅ **Segura** | `kernel_size=3, p=0.15` | Aumenta a robustez contra desfoque de webcam ou movimento leve. |
| **Espelhamento Horizontal (*H-Flip*)** | ❌ **PROIBIDA** | `p=0.0` (Desativado) | **Inverte as classes `Lateral Esquerda` $\leftrightarrow$ `Lateral Direita`.** |
| **Espelhamento Vertical (*V-Flip*)** | ❌ **PROIBIDA** | `p=0.0` (Desativado) | Gera veículos invertidos (de cabeça para baixo), irreais no domínio da aplicação. |
| **Recorte Agressivo (*Heavy Crop*)** | ❌ **PROIBIDA** | `scale < 0.70` | Pode cortar os faróis/lanternas e o capô, tornando impossível distinguir frente, traseira ou direção lateral. |

---

## 3. Estratégia de Experimentação (Semanas 2 e 3)

A modelagem seguirá uma abordagem científica incremental baseada em controle de variáveis:

### Etapa 1: Modelo Baseline (Semana 2)
* **Arquitetura:** `MobileNetV2` (pré-treinada no ImageNet-1K), escolhida pelo excelente equilíbrio entre acurácia, baixa latência em CPU e tamanho reduzido (~14 MB).
* **Configuração:** Todas as camadas convolucionais do *backbone* permanecem **congeladas** (`freeze`). Apenas a nova cabeça classificadora (`GlobalAveragePooling2D -> Dropout(0.2) -> Linear(1280, 4)`) é treinada.
* **Hiperparâmetros Iniciais:** Otimizador `Adam` ($lr = 10^{-3}$), função de custo `CrossEntropyLoss`, `batch_size = 32`, `15 épocas`, sem *Data Augmentation* (apenas Resize e Normalização).
* **Objetivo:** Validar a integridade do pipeline ponta a ponta e estabelecer a linha de base (*benchmark* interno).

### Etapa 2: Experimentos e *Fine-Tuning* (Semana 3)
* **Experimento A (Baseline + Augmentation Seguro):** Mantém o backbone congelado e introduz o pipeline de *Data Augmentation* seguro no conjunto de treino para medir o ganho de generalização.
* **Experimento B (*Fine-Tuning* Parcial + Regularização):** Descongela os últimos blocos convolucionais da `MobileNetV2` (ex.: a partir do bloco `features.14`), reduzindo a taxa de aprendizado para $lr = 10^{-4}$ com agendador `ReduceLROnPlateau` ou `CosineAnnealingLR`, `Weight Decay = 1e-4` e *Early Stopping* (`patience = 5` monitorando `val_loss`).
* **Experimento C (Opcional — Comparação de Arquitetura):** Treinamento sob as mesmas condições com `ResNet18` ou `EfficientNet-B0` para análise crítica de *trade-off* entre latência (ms) e F1-Score.

### Métricas de Validação e Critérios de Sucesso
1. **Acurácia Global (*Accuracy*):** Percentual total de acertos no conjunto de Teste (Meta: **$\ge 85\%$**).
2. **F1-Score Macro (Métrica Principal de Decisão):** Média harmônica entre *Precision* e *Recall* calculada igualmente entre as 4 classes (Meta: **$\ge 0.85$**).
3. **Matriz de Confusão ($4 \times 4$):** Ferramenta obrigatória para análise crítica de erros no Relatório Técnico, focando na investigação de dois pares críticos:
   * Confusão `Frente` vs. `Traseira` (similaridade geométrica de silhueta).
   * Confusão `Lateral Esquerda` vs. `Lateral Direita` (verificação de ausência de ruído de lateralidade).
4. **Curvas de Aprendizado (*Train vs. Validation Loss/Accuracy*):** Diagnóstico visual de *Overfitting* ou *Underfitting*.
