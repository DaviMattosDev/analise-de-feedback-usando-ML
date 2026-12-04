# Análise de Feedback com Machine Learning

Protótipo em Python para classificar comentários em português como **positivos** ou **negativos**. O objetivo é transformar textos de feedback em uma contagem que ajude a priorizar a leitura dos comentários. O projeto demonstra classificação de sentimento, não identificação automática de temas ou causas.

## Como funciona

1. Lê frases rotuladas de dois CSVs e normaliza o texto: minúsculas, remoção de pontuação e de palavras comuns em português.
2. Separa 75% dos exemplos para treino e 25% para teste, com semente fixa.
3. Transforma o texto em atributos com **TF-IDF**, treina um **Naive Bayes multinomial** e exibe a acurácia no conjunto de teste.
4. Abre um terminal para classificar novas frases. Nesse modo, uma regra simples pode forçar o rótulo negativo quando detecta termos como “não” ou “péssimo”.

## Reproduza a demonstração

Na raiz do repositório, em um ambiente Python virtual ativado, instale as dependências:

```bash
python -m pip install pandas joblib nltk scikit-learn
```

Crie os dois arquivos abaixo na mesma pasta de `main.py`. Salve em UTF-8. Os exemplos são fictícios e servem apenas para rodar o fluxo.

**`positivo.csv`**
```csv
frase
Atendimento excelente e rápido
Equipe atenciosa e prestativa
Produto bom e bem embalado
Compra fácil e tranquila
Entrega rápida e cuidadosa
Experiência ótima com a loja
Fiquei feliz com o atendimento
Produto excelente e recomendo
```

**`negativo.csv`**
```csv
frase
Atraso péssimo na entrega
Atendimento ruim e demorado
Produto quebrado e mal embalado
Compra confusa e frustrante
Equipe não respondeu ao contato
Experiência horrível com a loja
Entrega atrasou muito
Detestei o atendimento
```

Rode `python main.py`. O NLTK pode baixar sua lista de palavras em português na primeira execução. Depois de mostrar a acurácia, o programa aceita frases no terminal. Digite `sair` para encerrar.

### Saída observada

Na execução com os 16 exemplos fictícios acima, o modelo acertou **1 de 4 frases** na amostra de teste (`Acurácia: 0.25`). Esse número registra a execução da demo, não o desempenho em dados reais.

| Entrada no terminal | Saída observada |
| --- | --- |
| Produto excelente e bem embalado | A frase é boa (positiva)! |
| Não gostei da entrega | A frase é ruim (negativa)! |

Se a rede bloquear o download automático do NLTK, instale o corpus `stopwords` localmente seguindo a [documentação do NLTK](https://www.nltk.org/data.html) e configure `NLTK_DATA` para apontar para a pasta que contém `corpora/`.

## Análise em lote

O script [`analysis_feedback.py`](analysis_feedback.py) lê um `feedbacks.csv` com cabeçalho `Comment`, classifica cada linha e abre um gráfico de barras com a contagem por sentimento. Nesse modo, as previsões vêm do modelo salvo, sem a regra extra do terminal.

Para usar esse script, instale `matplotlib` e `seaborn`. Em [`main.py`](main.py), descomente apenas a linha `joblib.dump(pipeline, 'modelo_feedback.pkl')`, rode o treino novamente e saia do terminal interativo. Com o CSV e o modelo gerado localmente na mesma pasta, execute `python analysis_feedback.py`. O repositório não inclui base rotulada nem modelo pré-treinado.

## Limitações

O classificador tem apenas dois rótulos e não foi validado para uso em produção. Comentários neutros, ambíguos ou irônicos ainda recebem um dos dois rótulos. A avaliação mede o modelo no conjunto de teste, sem a regra do terminal; com o exemplo pequeno acima, ela não estima desempenho em feedback real.

Licença: [MIT](LICENSE).
