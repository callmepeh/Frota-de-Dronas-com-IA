# Artigo LaTeX — uso no Overleaf

## Arquivo principal
`artigo.tex`

## Como usar no Overleaf
1. Crie um projeto vazio no Overleaf.
2. Envie `artigo.tex`, a pasta `figuras/` (com as quatro imagens) e, se quiser, este LEIA-ME.
3. Em **Menu > Compiler**, selecione **pdfLaTeX**.
4. Compile. O documento usa apenas pacotes padrão do TeX Live (sem bibliografia externa).

Também é possível enviar o arquivo `artigo_overleaf.zip` diretamente em **New Project > Upload Project**.

## Estrutura
- `artigo.tex` — texto completo: introdução, fundamentação, metodologia, resultados, discussão, conclusão, reprodutibilidade e referências.
- `figuras/comparacao_politicas.png` — comparação entre políticas.
- `figuras/comparacao_dt.png` — Decision Transformer contra baselines.
- `figuras/preditor_picos.png` — preditor estatístico de picos.
- `figuras/qrdqn_preditor.png` — QR-DQN e sinal de picos.

## Observação
As figuras foram copiadas dos resultados do projeto. Se os resultados forem atualizados, substitua os PNGs mantendo os mesmos nomes para não alterar o `.tex`.
