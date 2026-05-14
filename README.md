# CUPCAM MVP

CUPCAM e uma ferramenta pedagogica de apoio visual baseada em visao computacional. Este MVP processa tudo localmente, usando a webcam do notebook, e salva apenas metricas agregadas da aula.

## O que este MVP faz

- Acessa a camera do notebook.
- Detecta pessoas com YOLOv8, com fallback OpenCV se necessario.
- Detecta rostos e sinais faciais aproximados com MediaPipe.
- Analisa postura corporal basica com MediaPipe Pose.
- Estima engajamento coletivo da turma.
- Emite alerta visual quando ha queda aproximada de 20 pontos no engajamento.
- Salva metricas e alertas em SQLite.
- Gera grafico de engajamento e insights simples ao final da aula.

## Privacidade

O MVP nao salva videos, imagens, rostos, nomes ou dados individuais. O banco contem somente dados agregados da turma, como porcentagem estimada de engajamento, contagens, movimento medio e alertas.

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Na primeira execucao, o Ultralytics pode baixar o peso `yolov8n.pt` caso ele ainda nao exista localmente.

## Execução

```bash
python -m cupcam.main
```

Controles:

- `q`: encerra a aula, fecha a camera, salva os dados finais e gera os artefatos.

## Saidas geradas

- Banco SQLite: `cupcam/database/cupcam.sqlite`
- Graficos: `cupcam/assets/session_<id>_engagement.png`

## Observacoes importantes

As inferencias sao estimativas coletivas. Elas nao devem ser interpretadas como avaliacao individual, vigilancia, fiscalizacao ou verdade absoluta sobre comportamento dos alunos.
"# cupcam" 
