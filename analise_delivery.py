# Versão em script do notebook analise_delivery.ipynb (rode a partir da pasta do projeto: python analise_delivery.py)
import matplotlib; matplotlib.use("Agg")
#!/usr/bin/env python
# coding: utf-8

# # Análise exploratória: pedidos de um delivery (jan–mar/2026)
# 
# **Base:** `dados/pedidos_delivery.csv` — base **fictícia** de um delivery de comida no Recife, com 742 linhas (já com duplicatas) e 10 colunas, criada propositalmente com problemas reais de qualidade (valores com `R$`, texto inconsistente, ausentes, duplicatas e outliers). O arquivo original não foi alterado: todo o tratamento acontece neste notebook.
# 
# ## Perguntas e por que importam
# Quem decide aqui é o gerente de operações/marketing do delivery.
# 1. **Em quais dias da semana o delivery recebe mais pedidos?** → dimensionar entregadores e equipe de cozinha.
# 2. **Qual o horário de maior movimento?** → escalar turnos e evitar atrasos nos picos.
# 3. **Clientes que usam cupom gastam mais por pedido?** (*teste de hipótese*) → decidir se o cupom compensa ou só reduz margem.

# In[1]:


import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
sns.set_theme(style='whitegrid'); plt.rcParams['figure.dpi']=110
pd.set_option('display.float_format','{:.2f}'.format)


# ## 1. Carregar e limpar

# In[2]:


df_raw = pd.read_csv('dados/pedidos_delivery.csv')   # base original, nunca sobrescrita
df = df_raw.copy()
print('Linhas e colunas:', df.shape)
df.head()


# In[3]:


# Tipos de cada coluna e valores ausentes
print(df.dtypes, '\n')
print('Ausentes por coluna:'); print(df.isna().sum(), '\n')
print('Linhas duplicadas (inteiras):', df.duplicated().sum())
print('id_pedido repetidos:', df['id_pedido'].duplicated().sum())


# **O que encontramos:**
# - `valor_pedido` veio como texto (*object*) porque parte dos valores tem `R$` e vírgula decimal;
# - `usou_cupom` com grafias diferentes (`Sim`, `sim`, `SIM`, `Não`, `nao`, `NÃO`);
# - `data` e `hora` são texto;
# - ausentes em `avaliacao`, `tempo_entrega_min` e `bairro`;
# - pedidos duplicados e possíveis valores absurdos.

# In[4]:


# --- Tratamento ---
df = df.drop_duplicates()                                  # 1) duplicatas exatas
print('Após remover duplicatas:', df.shape[0], 'linhas')

# 2) valor_pedido: tirar 'R$', trocar vírgula por ponto, converter para número
df['valor_pedido'] = (df['valor_pedido'].astype(str)
    .str.replace('R$','',regex=False).str.replace(',','.',regex=False).str.strip())
df['valor_pedido'] = pd.to_numeric(df['valor_pedido'], errors='coerce')

# 3) usou_cupom: padronizar para Sim/Não (sem acento e caixa, depois mapear)
norm = df['usou_cupom'].str.lower().str.normalize('NFKD').str.encode('ascii','ignore').str.decode('ascii')
df['usou_cupom'] = norm.map({'sim':'Sim','nao':'Não'})

# 4) data e hora -> tipos adequados + colunas derivadas
df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
df['hora_cheia'] = df['hora'].str[:2].astype(int)
dias = {0:'Segunda',1:'Terça',2:'Quarta',3:'Quinta',4:'Sexta',5:'Sábado',6:'Domingo'}
df['dia_semana'] = df['data'].dt.dayofweek.map(dias)

# 5) bairro ausente -> 'Não informado' (não faz sentido descartar o pedido)
df['bairro'] = df['bairro'].fillna('Não informado')
df.info()


# In[5]:


# 6) valores inválidos/outliers em valor_pedido: olhar antes de decidir
print(df['valor_pedido'].describe())
print('\nValores suspeitos:'); print(df[(df['valor_pedido']<=0)|(df['valor_pedido']>300)][['id_pedido','categoria','valor_pedido']])


# Valor negativo é impossível e R$ 980 é ~20x a mediana (provável erro de digitação). Como são só 2 linhas e não dá para saber o valor correto, **removemos** ambas.
# Já `avaliacao` e `tempo_entrega_min` ausentes **não** são removidos: cada análise ignora só os ausentes da coluna que usa.

# In[6]:


df = df[(df['valor_pedido']>0) & (df['valor_pedido']<=300)].copy()
print('Linhas finais:', df.shape[0], '| removidas no total:', len(df_raw)-df.shape[0])
print('\nAusentes restantes:'); print(df.isna().sum()[lambda s:s>0])


# ## 2. Explorar — Pergunta 1: dias da semana

# In[7]:


ordem = ['Segunda','Terça','Quarta','Quinta','Sexta','Sábado','Domingo']
# Cada dia da semana aparece um número diferente de vezes no período; comparar a MÉDIA de pedidos por dia
# calendário é mais justo que comparar totais.
por_dia = df.groupby(['data','dia_semana']).size().rename('pedidos').reset_index()
tab_dia = (por_dia.groupby('dia_semana')['pedidos'].agg(total='sum', media_por_dia='mean', desvio='std')
           .reindex(ordem))
tab_dia['% do total'] = tab_dia['total']/tab_dia['total'].sum()*100
tab_dia


# In[8]:


fig,ax=plt.subplots(figsize=(8,4))
sns.barplot(x=tab_dia.index, y=tab_dia['media_por_dia'], color='#4C78A8', ax=ax)
ax.set(title='Média de pedidos por dia, segundo o dia da semana', xlabel='', ylabel='Pedidos/dia')
for i,v in enumerate(tab_dia['media_por_dia']): ax.text(i, v+.1, f'{v:.1f}', ha='center')
plt.tight_layout(); plt.show()


# **Leitura:** sexta, sábado e domingo concentram os pedidos; segunda a quarta são os dias mais fracos (a quarta é a menor, com 5,5 pedidos por dia). O desvio padrão mostra que há variação dentro de cada dia, mas a diferença entre fim de semana e início de semana é grande.

# In[9]:


fds = por_dia[por_dia['dia_semana'].isin(['Sexta','Sábado','Domingo'])]['pedidos']
sem = por_dia[~por_dia['dia_semana'].isin(['Sexta','Sábado','Domingo'])]['pedidos']
print(f'Média Sex-Dom: {fds.mean():.1f} pedidos/dia | Seg-Qui: {sem.mean():.1f} pedidos/dia | razão: {fds.mean()/sem.mean():.2f}x')


# ## 2. Explorar — Pergunta 2: horário de pico

# In[10]:


tab_h = df.groupby('hora_cheia').size().rename('pedidos').to_frame()
tab_h['%'] = tab_h['pedidos']/tab_h['pedidos'].sum()*100
tab_h['% acumulado'] = tab_h['%'].cumsum()
tab_h


# In[11]:


fig,ax=plt.subplots(figsize=(8,4))
cores=['#E45756' if p>=tab_h['pedidos'].nlargest(3).min() else '#9ecae9' for p in tab_h['pedidos']]
ax.bar(tab_h.index.astype(str)+'h', tab_h['pedidos'], color=cores)
ax.set(title='Pedidos por hora do dia (3 maiores horários em vermelho)', ylabel='Pedidos')
plt.tight_layout(); plt.show()


# In[12]:


# Mapa de calor: dia da semana x hora
pivot = df.pivot_table(index='dia_semana', columns='hora_cheia', values='id_pedido', aggfunc='count', fill_value=0).reindex(ordem)
plt.figure(figsize=(9,4)); sns.heatmap(pivot, cmap='YlOrRd', annot=True, fmt='d')
plt.title('Pedidos por dia da semana e hora'); plt.xlabel('Hora'); plt.ylabel(''); plt.tight_layout(); plt.show()


# **Leitura:** há dois picos bem definidos — **almoço (~12h–13h)** e **jantar (~19h–21h)**, com o jantar maior. Entre 15h e 17h não há pedidos. O mapa de calor mostra que o pico do jantar de sexta a domingo é a janela mais crítica.

# ## 3. Descrever — estatística descritiva

# In[13]:


# Medidas de tendência central e dispersão das variáveis numéricas
num = df[['valor_pedido','tempo_entrega_min','avaliacao']]
desc = num.describe().T
desc['mediana'] = num.median()
desc['CV (%)'] = num.std()/num.mean()*100       # coeficiente de variação
desc['moda'] = num.mode().iloc[0]
desc[['count','mean','mediana','moda','std','CV (%)','min','25%','75%','max']]


# In[14]:


# Tabelas de frequência das variáveis categóricas
for c in ['categoria','usou_cupom','chuva','bairro']:
    t = df[c].value_counts().to_frame('n'); t['%']=t['n']/t['n'].sum()*100
    print(f'--- {c} ---'); print(t, '\n')


# In[15]:


fig,axs=plt.subplots(1,3,figsize=(14,3.8))
sns.histplot(df['valor_pedido'],bins=25,kde=True,ax=axs[0],color='#4C78A8'); axs[0].set_title('Valor do pedido (R$)')
sns.histplot(df['tempo_entrega_min'].dropna(),bins=20,kde=True,ax=axs[1],color='#F58518'); axs[1].set_title('Tempo de entrega (min)')
sns.countplot(x=df['avaliacao'].dropna(),ax=axs[2],color='#54A24B'); axs[2].set_title('Avaliação')
plt.tight_layout(); plt.show()


# In[16]:


fig,ax=plt.subplots(figsize=(8,4))
ordem_cat = df.groupby('categoria')['valor_pedido'].median().sort_values().index
sns.boxplot(data=df,x='categoria',y='valor_pedido',order=ordem_cat,color='#9ecae9',ax=ax)
ax.set(title='Valor do pedido por categoria',xlabel='',ylabel='R$'); plt.tight_layout(); plt.show()


# **Leitura:** o valor do pedido tem distribuição aproximadamente simétrica (média ≈ mediana), com CV moderado. Japonesa tem o ticket mais alto e Sobremesa o mais baixo — e isso importa na Pergunta 3, pois a **categoria também afeta o valor**. O tempo de entrega está concentrado perto de 30–35 min, com cauda à direita (atrasos). As avaliações se concentram em 4 e 5.

# ## 4. Testar — Pergunta 3: cupom aumenta o valor do pedido?
# Comparamos dois grupos independentes: pedidos **com cupom** × **sem cupom**.
# 
# - **H₀:** a média do valor do pedido é igual nos dois grupos (μ_cupom = μ_sem).
# - **H₁:** as médias são diferentes (μ_cupom ≠ μ_sem). *(teste bilateral)*
# - **Nível de significância:** α = 5%.
# 
# Teste escolhido: **t de Welch** (não supõe variâncias iguais). Conferimos com **Mann-Whitney** (não supõe normalidade), pois é uma checagem barata.

# In[17]:


g = df.groupby('usou_cupom')['valor_pedido'].agg(['count','mean','median','std'])
print(g)
com = df.loc[df['usou_cupom']=='Sim','valor_pedido']
sem_c = df.loc[df['usou_cupom']=='Não','valor_pedido']

fig,ax=plt.subplots(1,2,figsize=(11,4))
sns.boxplot(data=df,x='usou_cupom',y='valor_pedido',hue='usou_cupom',palette=['#9ecae9','#F58518'],legend=False,ax=ax[0])
ax[0].set(title='Valor do pedido: com × sem cupom',xlabel='Usou cupom',ylabel='R$')
sns.histplot(data=df,x='valor_pedido',hue='usou_cupom',stat='density',common_norm=False,bins=25,element='step',ax=ax[1])
ax[1].set_title('Distribuições'); plt.tight_layout(); plt.show()


# In[18]:


t,p = stats.ttest_ind(com, sem_c, equal_var=False)
u,p_mw = stats.mannwhitneyu(com, sem_c, alternative='two-sided')

diff = com.mean()-sem_c.mean()
se = np.sqrt(com.var()/len(com)+sem_c.var()/len(sem_c))
ic = (diff-1.96*se, diff+1.96*se)
d = diff/np.sqrt(((len(com)-1)*com.var()+(len(sem_c)-1)*sem_c.var())/(len(com)+len(sem_c)-2))  # d de Cohen

print(f'Diferença de médias (cupom - sem cupom): R$ {diff:.2f}')
print(f'IC 95% da diferença: R$ {ic[0]:.2f} a R$ {ic[1]:.2f}')
print(f't de Welch: t = {t:.3f}, valor-p = {p:.2e}')
print(f'Mann-Whitney: valor-p = {p_mw:.2e}')
print(f"d de Cohen = {d:.2f}")


# In[19]:


# Cuidado com confundidores: a categoria muda o valor. O cupom é mais usado em categorias caras?
print((pd.crosstab(df['categoria'], df['usou_cupom'], normalize='index')*100).round(1))
print('\nDiferença cupom - sem cupom DENTRO de cada categoria (R$):')
print(df.pivot_table(index='categoria',columns='usou_cupom',values='valor_pedido',aggfunc='mean').assign(dif=lambda x:x['Sim']-x['Não']).round(2))


# **Interpretação do valor-p:** o valor-p é a probabilidade de observar uma diferença tão grande quanto a encontrada **se H₀ fosse verdadeira** (se o cupom não mudasse o gasto médio). Como o valor-p ficou **muito abaixo de 0,05**, rejeitamos H₀: a diferença **não parece ser obra do acaso**. O Mann-Whitney concorda, então a conclusão não depende da suposição de normalidade.
# 
# O IC 95% mostra a magnitude plausível (alguns reais a mais por pedido) e o d de Cohen indica um efeito pequeno a moderado. A checagem por categoria mostra que a diferença aparece **dentro** de cada categoria, e o cupom não se concentra nas categorias caras (a Japonesa, a mais cara, tem a menor proporção de cupons: 29%) — ou seja, a diferença **não é** só efeito de composição de categorias.

# ## 5. Comunicar — conclusões
# 1. **Dias:** sexta, sábado e domingo recebem bem mais pedidos por dia do que segunda a quinta → reforçar entregadores/cozinha de sexta a domingo.
# 2. **Horário:** picos às 12h–13h e 19h–21h (jantar é o maior); entre 15h e 17h não há movimento → escalar turnos em torno desses picos.
# 3. **Cupom:** clientes com cupom gastam, em média, mais por pedido, e a diferença é estatisticamente significativa (valor-p < 0,05). Isso sugere que o cupom pode estar levando o cliente a pedir mais, e não só a pagar menos.
# 
# **Algo inesperado:** esperávamos que o cupom reduzisse o gasto (clientes "caçando desconto"); o resultado foi o contrário.
# 
# **Limitações:**
# - a base é **fictícia** (gerada por simulação); os resultados mostram o método, não o mercado real;
# - só 3 meses: não captura sazonalidade (feriados, férias);
# - o valor registrado **não deixa claro se é antes ou depois do desconto**, o que muda a interpretação;
# - é um estudo **observacional**: sem experimento, não dá para afirmar que o cupom *causa* o maior gasto (clientes que já pedem mais podem usar mais cupom);
# - removemos 2 linhas com valores inválidos e ignoramos ausentes em avaliação/tempo de entrega.

# ## 6. Reflexão
# **O que ficou mais fácil em Python do que em planilha**
# - Limpeza reprodutível: duplicatas, `R$`, caixa/acentos tratados em poucas linhas, e rodando de novo com um clique;
# - `groupby`/`pivot_table` em vez de tabelas dinâmicas refeitas à mão;
# - Testes estatísticos (t, Mann-Whitney, IC) e gráficos como mapa de calor, sem complementos;
# - O notebook documenta o passo a passo junto com os resultados.
# 
# **Divisão do trabalho:** o trabalho foi feito integralmente por Maria Alice Aguiar Tamer: escolha e criação da base, limpeza, análises, teste de hipótese, conclusões e README.
