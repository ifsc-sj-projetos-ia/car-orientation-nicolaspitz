# Análise Ética, Riscos e Limitações (Relatório Técnico — Item 2.2)

> **Projeto:** Classificador de Orientação Veicular via Visão Computacional  
> **Autor:** Nícolas Pitz  
> **Instituição:** Instituto Federal de Santa Catarina (IFSC)  
> **Disciplina:** Introdução à Ciência de Dados e Aprendizado de Máquina — Prof. Ramon Mayor Martins  
> **Artefato:** C — Vieses de Dados, Conformidade com a LGPD e Limitações Operacionais (10% da Nota)

---

## 1. Vieses de Dados (*Data Bias*) e Riscos de Generalização

Sistemas de Visão Computacional aprendem correlações estatísticas presentes nos dados de treinamento. A análise crítica do projeto identifica quatro vetores principais de viés:

1. **Viés Climático e Ambiental (*Clear-Weather Bias*):**
   Bases públicas de veículos são majoritariamente coletadas em condições climáticas ideais (dias claros e pista seca). Sob chuva forte, neblina intensa ou respingos na lente da câmera, a perda de bordas de alta frequência degrada a distinção entre grade frontal e traseira.
2. **Viés de Iluminação e Operação Noturna:**
   Em capturas noturnas, os faróis acesos geram saturação luminosa (*blooming/glare*) no sensor CMOS da câmera, ocultando completamente os contornos dianteiros do veículo. Sem imagens noturnas no treino, o modelo tende a apresentar queda acentuada de confiança à noite.
3. **Viés Morfológico de Carroceria e Frota Regional:**
   Datasets internacionais (como *Stanford Cars*) possuem forte predominância de sedãs, cupês esportivos e SUVs norte-americanos/europeus, sub-representando veículos compactos populares da frota brasileira, picapes com caçamba aberta, utilitários (furgões) ou veículos pesados (caminhões e ônibus). Veículos cujo design frontal e traseiro são fortemente simétricos também elevam a ambiguidade.
4. **Discretização de Ângulos Intermediários (Problema das Diagonais de $45^\circ$):**
   A orientação real de um veículo no espaço 2D é uma variável circular contínua ($\theta \in [0^\circ, 360^\circ)$). Ao discretizar o espaço em 4 classes ortogonais, veículos capturados em ângulos diagonais (ex.: visão $3/4$ a $45^\circ$) exibem simultaneamente o para-choque dianteiro e toda a porta lateral. Nessas regiões de fronteira, qualquer classificador discreto apresentará incerteza epistêmica natural (probabilidades divididas, ex.: `52% Frente` e `45% Lateral Esquerda`).

---

## 2. Privacidade, Proteção de Dados e Conformidade com a LGPD

Embora a silhueta de um automóvel não constitua, isoladamente, um dado pessoal, a coleta e o processamento de imagens de veículos em vias públicas ou estacionamentos envolvem riscos diretos sob a **Lei Geral de Proteção de Dados Pessoais (LGPD — Lei nº 13.709/2018)**:

* **Captura Acidental de Dados Pessoais:** Fotografias de veículos frequentemente contêm **placas de licenciamento legíveis** (que permitem a identificação indireta do proprietário — Art. 5º, I da LGPD) e **rostos de motoristas, passageiros ou pedestres** transeuntes ao fundo.
* **Diretrizes de *Privacy by Design* Adotadas no Projeto:**
  1. **Anonimização de Amostras Autorais:** Qualquer imagem coletada localmente pela equipe para compor o conjunto de testes ou documentação pública no GitHub deve passar por **ofuscação/desfoque (*blurring*) de placas e rostos** antes da publicação no repositório.
  2. **Minimização de Dados (Art. 6º, III da LGPD):** O redimensionamento imediato da imagem de entrada para a resolução reduzida de `224x224` pixels descarta informações biométricas finas e dificulta a leitura de caracteres pequenos, retendo apenas as características macroestruturais necessárias para inferir a orientação do veículo.
  3. **Inferência Efêmera (*Stateless Processing*):** A aplicação web em Gradio processa os frames de webcam e uploads exclusivamente em memória volátil (RAM) durante a requisição, **sem persistir imagens dos usuários em disco ou banco de dados**.

---

## 3. Limitações Conhecidas e Mitigações (*Human-in-the-Loop*)

Para garantir o uso ético e seguro do protótipo, estabelecem-se os seguintes limites operacionais:

| Limitação Conhecida | Risco Operacional | Estratégia de Mitigação Implementada / Recomendada |
| :--- | :--- | :--- |
| **Ausência de Detector Prévio (*Single-Object Assumption*)** | Se a imagem contiver vários carros em um estacionamento ou nenhum carro (apenas fundo), a rede ainda forçará uma saída entre as 4 classes. | Na aplicação prática, acoplar um detector prévio (ex.: YOLOv8) para recortar (*crop*) cada veículo individualmente antes de enviá-lo ao classificador de orientação. |
| **Oclusão Parcial Severa** | Pilares, cancelas de estacionamento ou pedestres cobrindo $>40\%$ do veículo podem induzir classificações incorretas. | Implementação do **Limiar de Confiança ($\tau = 0.65$)**: predições incertas disparam alerta visual exigindo nova captura ou revisão humana. |
| **Decisões Punitivas ou Financeiras Automatizadas** | Uso indevido do modelo isolado para aplicar multas ou recusar sinistros de seguro automaticamente. | **Proibição de uso autônomo sem supervisão (*Human-in-the-Loop*)** em decisões críticas: o sistema deve atuar apenas como ferramenta de **triagem e assistência**, cabendo a decisão final a um operador humano ou sistema secundário auditável. |
