# Detecção de phishing com aprendizado de máquina

Atividade prática de Segurança da Informação sobre seleção de atributos e
classificação de páginas de phishing utilizando o dataset PhiUSIIL.

O projeto identifica os cinco atributos mais relevantes, compara páginas
legítimas e fraudulentas e avalia sete algoritmos de classificação:

- baseline ingênua;
- Gaussian Naive Bayes;
- Regressão Logística;
- Árvore de Decisão;
- Random Forest;
- Extra Trees;
- HistGradientBoosting.

Também há testes de separação por domínio e ablação de atributos.

## Dataset

O projeto utiliza o
[PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset),
disponibilizado pelo UCI Machine Learning Repository.

O conjunto possui 235.795 registros:

| Classe | Registros | Percentual |
|---|---:|---:|
| Phishing — `label = 0` | 100.945 | 42,81% |
| Legítimo — `label = 1` | 134.850 | 57,19% |

O CSV não é versionado no repositório. Após baixá-lo, coloque-o em:

```text
data/PhiUSIIL_Phishing_URL_Dataset.csv
```

## Estrutura do projeto

```text
.
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv  # arquivo local, ignorado pelo Git
├── resultados/                            # gerado durante a execução
├── analise.py                             # experimento principal
├── validacao_dominio.py                   # teste sem domínios compartilhados
├── experimento_ablacao.py                 # dependência do URLSimilarityIndex
├── requirements.txt
├── .gitignore
└── README.md
```

## Preparação do ambiente

Requer Python 3.11 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No Windows PowerShell, ative o ambiente com:

```powershell
.venv\Scripts\Activate.ps1
```

## Execução

Com o CSV no diretório `data/`, execute a análise principal:

```bash
python analise.py
```

Para executar também a avaliação sem sobreposição de domínios:

```bash
python validacao_dominio.py
```

Para comparar cenários com e sem o atributo dominante:

```bash
python experimento_ablacao.py
```

Os CSVs e gráficos serão gravados automaticamente em `resultados/`.

## Metodologia

O experimento principal:

1. carrega e verifica o dataset;
2. utiliza somente os 50 atributos numéricos;
3. separa 80% dos dados para treino e 20% para teste de forma estratificada;
4. calcula Mutual Information somente no conjunto de treino;
5. seleciona os cinco atributos mais relevantes;
6. compara os sete modelos com validação cruzada de cinco dobras;
7. realiza a avaliação final no conjunto de teste não utilizado no ajuste.

Nas métricas, phishing é tratado explicitamente como a classe positiva, embora
possua o rótulo numérico zero.

O segundo script usa separação por domínio. Assim, nenhum domínio ou URL do
treino aparece no teste, oferecendo uma verificação adicional contra
memorização.

O experimento de ablação mantém o Random Forest fixo e compara:

- somente `URLSimilarityIndex`;
- os cinco melhores atributos;
- os quatro restantes após remover `URLSimilarityIndex`;
- todos os 50 atributos numéricos.

Essa comparação mede quanto o resultado depende do atributo dominante e se mais
variáveis realmente trazem ganho.

## Resultados obtidos

Os cinco atributos selecionados por Mutual Information foram:

| Posição | Atributo | Mutual Information |
|---:|---|---:|
| 1 | `URLSimilarityIndex` | 0,677496 |
| 2 | `LineOfCode` | 0,600989 |
| 3 | `NoOfExternalRef` | 0,560673 |
| 4 | `NoOfImage` | 0,544708 |
| 5 | `NoOfSelfRef` | 0,527011 |

Desempenho no conjunto de teste:

| Modelo | Acurácia | Precisão phishing | Recall phishing | F1 phishing |
|---|---:|---:|---:|---:|
| Random Forest | 99,9915% | 100,0000% | 99,9802% | 99,9901% |
| HistGradientBoosting | 99,9873% | 100,0000% | 99,9703% | 99,9851% |
| Árvore de Decisão | 99,9830% | 99,9752% | 99,9851% | 99,9802% |
| Extra Trees | 99,9788% | 100,0000% | 99,9505% | 99,9752% |
| Regressão Logística | 99,6268% | 100,0000% | 99,1282% | 99,5622% |
| Gaussian Naive Bayes | 98,8613% | 97,4091% | 100,0000% | 98,6875% |
| Baseline ingênua | 57,1895% | 0,0000% | 0,0000% | 0,0000% |

O Random Forest obteve o maior F1 e deixou de detectar quatro páginas de
phishing, sem bloquear páginas legítimas. O HistGradientBoosting ficou muito
próximo, perdeu seis ataques e foi mais rápido no ajuste final. O Gaussian
Naive Bayes detectou todos os ataques, mas bloqueou 537 páginas legítimas.

Resultado da ablação com Random Forest:

| Cenário | Atributos | F1 phishing | Phishing perdido | Legítimo bloqueado |
|---|---:|---:|---:|---:|
| Todos os numéricos | 50 | 100,0000% | 0 | 0 |
| Top 5 | 5 | 99,9901% | 4 | 0 |
| Somente URLSimilarityIndex | 1 | 99,5647% | 175 | 0 |
| Top 5 sem URLSimilarityIndex | 4 | 99,2346% | 158 | 151 |

Na separação por domínio, sem URLs ou domínios compartilhados, o Random Forest
com os cinco atributos obteve F1 de 99,9874% e perdeu cinco ataques.

## Limitações

O desempenho elevado deve ser interpretado dentro do contexto do dataset.
`URLSimilarityIndex` possui valor 100 em todas as páginas legítimas da amostra,
criando um sinal estatístico muito forte. Isso não garante que o mesmo padrão
ocorra em páginas coletadas no futuro.

Uma avaliação mais próxima da implantação real ainda deve incluir dados externos,
separação temporal e repetição da ablação nesses novos conjuntos.

## Referências

- A. Prasad e S. Chandra. “PhiUSIIL: A diverse security profile empowered
  phishing URL detection framework based on similarity index and incremental
  learning”. *Computers & Security*, v. 136, 2024.
  [DOI](https://doi.org/10.1016/j.cose.2023.103545).
- [Documentação do dataset no UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
