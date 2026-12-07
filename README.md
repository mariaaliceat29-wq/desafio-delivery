# Análise exploratória de um delivery de comida

**Integrantes:** Maria Alice Aguiar Tamer

## Estrutura
- `dados/pedidos_delivery.csv` — base original (fictícia, 742 linhas), sem alterações
- `analise_delivery.ipynb` — notebook executado e comentado (rodado com "reiniciar e executar tudo", sem erros)
- `analise_delivery.py` — a mesma análise em script Python (`python analise_delivery.py`)

## Perguntas
1. Em quais dias da semana o delivery recebe mais pedidos? (dimensionar equipe e entregadores)
2. Qual o horário de maior movimento? (escalar turnos nos picos)
3. Clientes que usam cupom gastam mais por pedido? (**teste de hipótese**: o cupom compensa?)

## Principais conclusões
- **Dias:** sexta a domingo têm ~10,3 pedidos/dia contra ~6,2 de segunda a quinta (1,67x).
- **Horário:** picos às 12h e 20h (138 pedidos cada); o jantar (19h–21h) soma mais que o almoço. Sem pedidos de 15h às 17h.
- **Cupom:** média R$ 55,33 com cupom vs R$ 50,01 sem (diferença R$ 5,33; IC 95%: 3,19 a 7,47). H₀: médias iguais; teste t de Welch, valor-p = 1,4e-06 (Mann-Whitney: 8,3e-06) → rejeitamos H₀; a diferença não parece acaso. Efeito pequeno a moderado (d = 0,37), presente em todas as categorias.
- **Limitações:** base fictícia, só 3 meses, estudo observacional (não prova causa), não se sabe se o valor é antes ou depois do desconto.

## Tratamento dos dados
22 duplicatas removidas; `R$`/vírgula convertidos em número; `usou_cupom` padronizado; datas convertidas; bairro ausente → "Não informado"; 2 valores inválidos (negativo e R$ 980) removidos. Base final: 718 linhas.

## Como rodar
```
pip install pandas numpy scipy matplotlib seaborn jupyter
jupyter notebook analise_delivery.ipynb
```
